// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Net.Http.Json;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Http.Features;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

internal sealed partial class DesktopMeshService
{
    // A local capability adapter, not a general HTTP proxy. The resident
    // service resolves the model and address; callers cannot supply either.
    static readonly HttpClient chatProvider=new(new HttpClientHandler{
        UseProxy=false,AllowAutoRedirect=false,UseCookies=false
    }){Timeout=Timeout.InfiniteTimeSpan};
    const int ChatBodyLimit=4*1024*1024;
    static readonly HashSet<string> ChatFields=new(StringComparer.Ordinal){
        "model","messages","temperature","stream","max_tokens","response_format",
        "reasoning","reasoning_budget","reasoning_format"
    };
    static IResult ChatError(int status,string code)=>Results.Json(new{error=code},statusCode:status);

    internal static JsonObject ValidateChatPayload(JsonNode? node)
    {
        if(node is not JsonObject payload||payload.Any(p=>!ChatFields.Contains(p.Key))||
            payload["messages"] is not JsonArray messages||messages.Count is <1 or >1024)
            throw new ArgumentException("Invalid Axon chat request.");
        foreach(var item in messages)
        {
            if(item is not JsonObject message||message.Count!=2||
                message["role"] is not JsonValue role||!role.TryGetValue<string>(out var name)||
                name is not ("system" or "user" or "assistant")||
                message["content"] is not JsonValue content||!content.TryGetValue<string>(out var text)||
                text==null||text.Contains('\0'))
                throw new ArgumentException("Invalid Axon chat message.");
        }
        if(payload.TryGetPropertyValue("stream",out var stream)&&
            (stream is not JsonValue value||!value.TryGetValue<bool>(out _)))
            throw new ArgumentException("Invalid chat stream flag.");
        // Preserve the caller's generation parameters, including omitted max_tokens.
        // The provider's context and the caller's cancellation/timeout are authoritative.
        return payload;
    }

    internal async Task<IResult> ResolveChatAxonAsync(HttpContext context)
    {
        var ct=context.RequestAborted;
        if(context.Request.ContentLength>ChatBodyLimit)return ChatError(413,"axon_chat_body_too_large");
        var size=context.Features.Get<IHttpMaxRequestBodySizeFeature>();
        if(size is {IsReadOnly:false})size.MaxRequestBodySize=ChatBodyLimit;
        JsonObject payload;
        try{payload=ValidateChatPayload(await JsonNode.ParseAsync(context.Request.Body,cancellationToken:ct));}
        catch(BadHttpRequestException e) when(e.StatusCode==413){return ChatError(413,"axon_chat_body_too_large");}
        catch(JsonException){return ChatError(400,"invalid_axon_chat");}
        catch(ArgumentException){return ChatError(400,"invalid_axon_chat");}

        // Local resolution is still an Axon desire. No prompt is retained in a
        // durable cognitive journal and there is no implicit remote disclosure.
        var desire=AxonDesire.To(AxonCapability.Intelligence,IntelligenceNeeds.Chat,_identity.Pin,DateTimeOffset.UtcNow.AddHours(24));
        desire.Validate(DateTimeOffset.UtcNow);
        AstroComputeRuntime? runtime;
        IDisposable? reservation;
        ResidentCognitiveBackend backend;
        lock(_gate)
        {
            // Older mapping files predate the chat need; preserve the resident
            // default for this new opt-in operation until explicitly configured.
            var mapping=ResolveIntelligenceNeed(desire.Operation)??new IntelligenceModelMapping(IntelligenceModelMapping.Resident);
            if(mapping.Backend!=IntelligenceModelMapping.Resident)return ChatError(503,"axon_chat_backend_unsupported");
            if(residentCognitive is not {} available)return ChatError(503,"axon_chat_provider_unavailable");
            backend=available;
            if(residentCognitiveRunning||poeticPreparing||poeticActive!=null)return ChatError(503,"axon_chat_busy");
            runtime=compute;
            reservation=runtime?.ReserveResident(true);
            if(runtime!=null&&reservation==null)return ChatError(503,"axon_chat_astro_busy");
            residentCognitiveRunning=true;
        }

        using var stop=CancellationTokenSource.CreateLinkedTokenSource(ct,_lifetime.Token);
        bool Authorized()=>ReferenceEquals(runtime,Volatile.Read(ref compute))&&
            (runtime==null||runtime.MayContinueResident(true));
        async Task Watch()
        {
            try{
                while(!stop.IsCancellationRequested){
                    if(!Authorized()){stop.Cancel();break;}
                    await Task.Delay(250,stop.Token);
                }
            }catch(OperationCanceledException) when(stop.IsCancellationRequested){}
        }
        var watch=Watch();
        try
        {
            var observed=await backend.ProbeAsync(stop.Token);
            if(observed.Model is not {} provider)return ChatError(503,"axon_chat_provider_unavailable");
            stop.Token.ThrowIfCancellationRequested();
            // Only the configured and verified resident provider can fulfill this
            // desire. Substitute its actual alias instead of trusting user input.
            payload["model"]=provider.Alias;
            using var request=new HttpRequestMessage(HttpMethod.Post,"http://127.0.0.1:8080/v1/chat/completions")
            {Content=JsonContent.Create(payload)};
            using var response=await chatProvider.SendAsync(request,HttpCompletionOption.ResponseHeadersRead,stop.Token);
            context.Response.StatusCode=(int)response.StatusCode;
            context.Response.ContentType=response.Content.Headers.ContentType?.ToString()??"application/json";
            context.Response.Headers["X-Roots-Axon"]=desire.Id.ToString("D");
            // Preserve JSON-schema errors and OpenAI SSE deltas, including
            // [DONE], without buffering the full model response or retrying it.
            await using var input=await response.Content.ReadAsStreamAsync(stop.Token);
            byte[] buffer=new byte[16384];
            while(true)
            {
                int count=await input.ReadAsync(buffer.AsMemory(),stop.Token);
                if(count==0)break;
                stop.Token.ThrowIfCancellationRequested();
                await context.Response.Body.WriteAsync(buffer.AsMemory(0,count),stop.Token);
                await context.Response.Body.FlushAsync(stop.Token);
            }
            return Results.Empty;
        }
        catch(Exception e) when(e is HttpRequestException or IOException or OperationCanceledException)
        {
            if(context.Response.HasStarted){context.Abort();return Results.Empty;}
            if(ct.IsCancellationRequested)throw;
            return ChatError(503,"axon_chat_provider_interrupted");
        }
        finally
        {
            try{stop.Cancel();await watch;}finally{
                reservation?.Dispose();
                lock(_gate)residentCognitiveRunning=false;
                KickCognitive();
            }
        }
    }
}
