// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Globalization;
using System.Net;
using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

// Explicit local bridge. All remote reads use the existing private Axon
// Cognitive capability and journal correlation; never accept peer-supplied
// endpoints, file paths, system instructions or a model bearer token.
internal sealed record LiveCognitiveKnowledge(string Request,string Address,int After=0);
internal sealed partial class DesktopMeshService
{
    static bool KnowledgeRequestId(string? value)=>value is {Length:32}&&
        value.All(c=>c is >= '0' and <= '9' or >= 'a' and <= 'f');
    internal static bool LiveKnowledgeAuthorized(HttpContext ctx)
    {
        if(Environment.GetEnvironmentVariable("ROOTS_RAX_LIVE_KNOWLEDGE")!="1"||
            ctx.Connection.RemoteIpAddress is not { } peer||!IPAddress.IsLoopback(peer)||
            ctx.Request.Headers.ContainsKey("Origin")||ctx.Request.Headers.ContainsKey("Referer"))return false;
        string? key=Environment.GetEnvironmentVariable("ROOTS_RESIDENT_API_KEY");
        if(string.IsNullOrEmpty(key))return false;
        byte[] expected=Encoding.UTF8.GetBytes("Bearer "+key);
        byte[] supplied=Encoding.UTF8.GetBytes(ctx.Request.Headers.Authorization.ToString());
        return CryptographicOperations.FixedTimeEquals(expected,supplied);
    }
    static IEnumerable<string> KnowledgeChunks(string text)
    {
        const int limit=16384;
        StringBuilder chunk=new();
        int bytes=0;
        foreach(var rune in text.EnumerateRunes()){
            if(bytes+rune.Utf8SequenceLength>limit){
                yield return chunk.ToString();chunk.Clear();bytes=0;
            }
            chunk.Append(rune.ToString());bytes+=rune.Utf8SequenceLength;
        }
        if(bytes>0)yield return chunk.ToString();
    }
    internal async Task<IResult> RelayCognitiveKnowledgeAsync(LiveCognitiveKnowledge request,HttpContext ctx)
    {
        if(!LiveKnowledgeAuthorized(ctx))return Results.StatusCode(403);
        if(!KnowledgeRequestId(request.Request)||request.After<0)return Results.BadRequest(new{error="knowledge_request"});
        try{
            var address=CognitiveLotusAddress.Parse(request.Address);
            string? key=Environment.GetEnvironmentVariable("ROOTS_RESIDENT_API_KEY");
            string portValue=Environment.GetEnvironmentVariable("ROOTS_RAX_PORT")??"18083";
            if(string.IsNullOrEmpty(key)||!int.TryParse(portValue,NumberStyles.None,CultureInfo.InvariantCulture,out int port)||
                port is <1024 or >65535)return Results.StatusCode(503);
            using var deadline=CancellationTokenSource.CreateLinkedTokenSource(ctx.RequestAborted,_lifetime.Token);
            deadline.CancelAfter(TimeSpan.FromSeconds(20));
            var ct=deadline.Token;
            // This is the existing local/remote journal read, including
            // TLS peer identity, capability and membership checks.
            var view=await OpenCognitiveAsync(new(request.Address,request.After),ct);
            using var http=new HttpClient(new HttpClientHandler{UseProxy=false,AllowAutoRedirect=false}){
                BaseAddress=new Uri($"http://127.0.0.1:{port}/"),Timeout=Timeout.InfiniteTimeSpan};
            http.DefaultRequestHeaders.Authorization=new AuthenticationHeaderValue("Bearer",key);
            int outputs=0,chunks=0,cursor=request.After;
            foreach(var item in view.Events){
                cursor=item.Sequence;
                if(item.Kind!="Output"||string.IsNullOrEmpty(item.Text))continue;
                int part=0;
                foreach(string text in KnowledgeChunks(item.Text)){
                    ct.ThrowIfCancellationRequested();
                    if(!LocalCognitiveLeader(address.Primary)&&!PrivateAllowed(address.Primary))
                        return Results.StatusCode(403);
                    string source=$"{request.Address}/event/{item.Sequence}/part/{++part}";
                    using var response=await http.PostAsJsonAsync("roots/live-knowledge/publish",
                        new{request=request.Request,source,content=text},ct);
                    if(!response.IsSuccessStatusCode)
                        return Results.Json(new{queued=false,outputs,chunks,next=cursor,error="native_knowledge_refused"},statusCode:409);
                    chunks++;
                }
                outputs++;
            }
            // Queued is not the same as applied. The native completion
            // returns authoritative publication receipts and token positions.
            return Results.Json(new{queued=true,outputs,chunks,next=cursor,remaining=cursor<view.Summary.EventCount});
        }catch(ArgumentException){return Results.BadRequest(new{error="knowledge_scope"});}
        catch(OperationCanceledException){return Results.StatusCode(408);}
        catch(Exception e) when(e is IOException or HttpRequestException or JsonException or InvalidOperationException){
            return Results.StatusCode(503);
        }
    }
}
