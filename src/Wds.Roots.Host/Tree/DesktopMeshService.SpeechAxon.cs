// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Http.Features;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

internal enum SpeechAxonOperation { Transcribe, Health, RegisterVoice, Synthesize }

internal sealed partial class DesktopMeshService
{
    const int SpeechAudioLimit=16*1024*1024;
    const int SpeechBodyLimit=24*1024*1024;
    // The models are already resident. Serialize requests to each native
    // speech engine independently, allowing ASR and TTS to overlap.
    static readonly SemaphoreSlim asrAxonGate=new(1,1),ttsAxonGate=new(1,1);
    static readonly HttpClient speechProvider=new(new HttpClientHandler{
        UseProxy=false,AllowAutoRedirect=false,UseCookies=false
    }){Timeout=Timeout.InfiniteTimeSpan};
    static IResult SpeechError(int status,string code)=>Results.Json(new{error=code},statusCode:status);
    static bool SpeechWav(ReadOnlySpan<byte> bytes)=>bytes.Length>=44&&bytes.Length<=SpeechAudioLimit&&
        bytes[..4].SequenceEqual("RIFF"u8)&&bytes.Slice(8,4).SequenceEqual("WAVE"u8);

    static string SpeechString(JsonObject obj,string key,int limit,bool required=true)
    {
        if(!obj.TryGetPropertyValue(key,out var value)&&!required)return "";
        if(value is not JsonValue v||!v.TryGetValue<string>(out var text)||text==null||
            text.Length>limit||text.Contains('\0')||required&&string.IsNullOrWhiteSpace(text))
            throw new ArgumentException("Invalid speech field.");
        return text;
    }
    static bool SpeechVoiceId(string text)=>text.Length is >0 and <=128&&
        text.All(c=>char.IsLetterOrDigit(c)||c is '-' or '_');

    internal static JsonObject ValidateSpeechPayload(JsonNode? node,SpeechAxonOperation operation)
    {
        if(node is not JsonObject obj)throw new ArgumentException("Invalid speech request.");
        if(operation==SpeechAxonOperation.RegisterVoice)
        {
            if(obj.Any(p=>p.Key is not ("name" or "wav_b64" or "ref_text"))||
                !SpeechVoiceId(SpeechString(obj,"name",128)))
                throw new ArgumentException("Invalid voice registration.");
            var audio=SpeechString(obj,"wav_b64",((SpeechAudioLimit+2)/3)*4);
            _=SpeechString(obj,"ref_text",16384,false);
            if(!SpeechWav(Convert.FromBase64String(audio)))throw new ArgumentException("Invalid voice WAV.");
        }
        else if(operation==SpeechAxonOperation.Synthesize)
        {
            if(obj.Any(p=>p.Key is not ("input" or "voice" or "response_format" or "language" or "speed"))||
                !SpeechVoiceId(SpeechString(obj,"voice",128))||
                SpeechString(obj,"response_format",8) is not ("pcm" or "wav"))
                throw new ArgumentException("Invalid Base TTS request.");
            _=SpeechString(obj,"input",65536);
            _=SpeechString(obj,"language",64,false);
            if(obj.TryGetPropertyValue("speed",out var speed)&&
                (speed is not JsonValue number||!number.TryGetValue<double>(out double value)||!double.IsFinite(value)||value<=0))
                throw new ArgumentException("Invalid speech speed.");
        }
        else throw new ArgumentException("Unexpected speech operation.");
        return obj;
    }

    static async Task<HttpContent> ReadTranscriptionAsync(HttpContext ctx,CancellationToken ct)
    {
        if(!ctx.Request.HasFormContentType||
            ctx.Request.ContentType?.StartsWith("multipart/form-data",StringComparison.OrdinalIgnoreCase)!=true)
            throw new ArgumentException("Expected multipart WAV.");
        // Keep authorized speech in bounded memory, not a temporary file.
        ctx.Features.Set<IFormFeature>(new FormFeature(ctx.Request,new FormOptions{
            MemoryBufferThreshold=SpeechAudioLimit,MultipartBodyLengthLimit=SpeechAudioLimit,
            ValueCountLimit=8,ValueLengthLimit=4096
        }));
        var form=await ctx.Request.ReadFormAsync(ct);
        if(form.Files.Count!=1||form.Files[0].Name!="file"||
            form.Files[0].Length is <44 or >SpeechAudioLimit||
            form.Any(p=>p.Key is not ("language" or "task" or "response_format")||p.Value.Count!=1))
            throw new ArgumentException("Invalid transcription form.");
        string language=form.TryGetValue("language",out var lang)?lang.ToString():"auto";
        if(language.Length is <1 or >32||!language.All(c=>char.IsAsciiLetter(c)||c=='-')||
            form.TryGetValue("task",out var task)&&task.ToString()!="transcribe"||
            form.TryGetValue("response_format",out var format)&&format.ToString()!="json")
            throw new ArgumentException("Invalid transcription parameters.");
        using var memory=new MemoryStream((int)form.Files[0].Length);
        await form.Files[0].CopyToAsync(memory,ct);
        byte[] wav=memory.ToArray();
        if(!SpeechWav(wav))throw new ArgumentException("Invalid transcription WAV.");
        var multipart=new MultipartFormDataContent();
        var audio=new ByteArrayContent(wav);
        audio.Headers.ContentType=new MediaTypeHeaderValue("audio/wav");
        multipart.Add(audio,"file","speech.wav");
        multipart.Add(new StringContent(language),"language");
        multipart.Add(new StringContent("transcribe"),"task");
        multipart.Add(new StringContent("json"),"response_format");
        return multipart;
    }

    internal async Task<IResult> ResolveSpeechAxonAsync(HttpContext context,SpeechAxonOperation operation)
    {
        var ct=context.RequestAborted;
        bool asr=operation==SpeechAxonOperation.Transcribe,health=operation==SpeechAxonOperation.Health;
        string need=operation switch{
            SpeechAxonOperation.Transcribe=>IntelligenceNeeds.Transcription,
            SpeechAxonOperation.RegisterVoice=>IntelligenceNeeds.VoiceClone,
            _=>IntelligenceNeeds.Speech
        };
        string backend=asr?IntelligenceModelMapping.ResidentWhisper:IntelligenceModelMapping.ResidentTts;
        // Provider addresses are local configuration/contract, never request fields.
        string uri=operation switch{
            SpeechAxonOperation.Transcribe=>"http://127.0.0.1:8000/inference",
            SpeechAxonOperation.Health=>"http://127.0.0.1:8101/health",
            SpeechAxonOperation.RegisterVoice=>"http://127.0.0.1:8101/v1/audio/voices",
            SpeechAxonOperation.Synthesize=>"http://127.0.0.1:8101/v1/audio/speech",
            _=>throw new ArgumentOutOfRangeException(nameof(operation))
        };
        var desire=AxonDesire.To(AxonCapability.Intelligence,need,_identity.Pin,DateTimeOffset.UtcNow.AddMinutes(10));
        desire.Validate(DateTimeOffset.UtcNow);
        // Older mapping files predate these capabilities. Use the explicit
        // resident defaults for newly introduced local operations.
        if((ResolveIntelligenceNeed(need)??new IntelligenceModelMapping(backend)).Backend!=backend)
            return SpeechError(503,"axon_speech_backend_unsupported");

        if(context.Request.ContentLength>SpeechBodyLimit)return SpeechError(413,"axon_speech_body_too_large");
        var size=context.Features.Get<IHttpMaxRequestBodySizeFeature>();
        if(size is {IsReadOnly:false})size.MaxRequestBodySize=SpeechBodyLimit;
        using var stop=CancellationTokenSource.CreateLinkedTokenSource(ct,_lifetime.Token);
        stop.CancelAfter(TimeSpan.FromMinutes(10));
        var token=stop.Token;
        using var request=new HttpRequestMessage(health?HttpMethod.Get:HttpMethod.Post,uri);
        try{
            if(!health)
                request.Content=asr?await ReadTranscriptionAsync(context,token):
                    JsonContent.Create(ValidateSpeechPayload(await JsonNode.ParseAsync(context.Request.Body,cancellationToken:token),operation));
        }
        catch(BadHttpRequestException e){return SpeechError(e.StatusCode==413?413:400,"invalid_axon_speech_body");}
        catch(Exception e) when(e is ArgumentException or FormatException or JsonException or InvalidDataException)
        {return SpeechError(400,"invalid_axon_speech_request");}

        var gate=asr?asrAxonGate:ttsAxonGate;
        bool entered=false;
        IDisposable? lease=null;
        var runtime=Volatile.Read(ref compute);
        Task watch=Task.CompletedTask;
        bool MayContinue()=>ReferenceEquals(runtime,Volatile.Read(ref compute))&&runtime?.MayContinueResident(true)==true;
        async Task Watch()
        {
            try{
                while(!token.IsCancellationRequested){
                    if(!MayContinue()){stop.Cancel();break;}
                    await Task.Delay(250,token);
                }
            }catch(OperationCanceledException) when(token.IsCancellationRequested){}
        }
        try{
            if(!health){
                if(runtime==null)return SpeechError(503,"axon_speech_astro_unavailable");
                await gate.WaitAsync(token);entered=true;
                // Queue rather than discard a voice response just because a
                // concurrent LLM/ASR turn holds the shared Astro budget.
                while(lease==null){
                    token.ThrowIfCancellationRequested();
                    if(!ReferenceEquals(runtime,Volatile.Read(ref compute)))
                        return SpeechError(503,"axon_speech_astro_changed");
                    lease=runtime.ReserveResident(true);
                    if(lease==null)await Task.Delay(25,token);
                }
                watch=Watch();
            }
            using var response=await speechProvider.SendAsync(request,HttpCompletionOption.ResponseHeadersRead,token);
            context.Response.StatusCode=(int)response.StatusCode;
            context.Response.ContentType=response.Content.Headers.ContentType?.ToString()??"application/octet-stream";
            context.Response.Headers["X-Roots-Axon"]=desire.Id.ToString("D");
            await using var input=await response.Content.ReadAsStreamAsync(token);
            byte[] buffer=new byte[8192];
            while(true){
                int count=await input.ReadAsync(buffer.AsMemory(),token);
                if(count==0)break;
                token.ThrowIfCancellationRequested();
                await context.Response.Body.WriteAsync(buffer.AsMemory(0,count),token);
                await context.Response.Body.FlushAsync(token);
            }
            return Results.Empty;
        }
        catch(Exception e) when(e is HttpRequestException or IOException or OperationCanceledException){
            if(context.Response.HasStarted){context.Abort();return Results.Empty;}
            if(ct.IsCancellationRequested)throw;
            return SpeechError(503,"axon_speech_provider_unavailable");
        }
        finally{
            try{stop.Cancel();await watch;}
            finally{lease?.Dispose();if(entered)gate.Release();}
        }
    }
}
