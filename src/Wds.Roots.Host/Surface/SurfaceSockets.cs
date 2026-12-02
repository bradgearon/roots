// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Net;
using System.Net.WebSockets;
using Microsoft.AspNetCore.Http;
using Wds.Roots.Api.LanguageDetection;
using Wds.Roots.Api.Surface;
using Wds.Roots.Api.Translation;

namespace Wds.Roots.Host;

internal sealed class SurfaceSockets
{
    private readonly object gate=new();
    private AudioPair? audioPair;
    private readonly SemaphoreSlim textSlots=new(2,2);

    private static bool Authorize(HttpContext context,string secret)
    {
        var ip=context.Connection.RemoteIpAddress;
        if(ip?.IsIPv4MappedToIPv6==true)ip=ip.MapToIPv4();
        if(!context.WebSockets.IsWebSocketRequest||
            !IPAddress.IsLoopback(ip??IPAddress.None)||
            !string.IsNullOrEmpty(context.Request.Headers["Origin"].ToString())||
            !LocalTranslationGateway.IsAuthorized(context.Request.Headers["X-SixStars-Token"].ToString(),secret)){
            context.Response.StatusCode=403;return false;
        }
        return true;
    }

    public async Task TextAsync(HttpContext context,string secret,ITranslationService translator,
        ILanguageDetectionService detector)
    {
        if(!Authorize(context,secret))return;
        if(!textSlots.Wait(0)){context.Response.StatusCode=503;return;}
        try{
            using var ws=await context.WebSockets.AcceptWebSocketAsync();
            var token=context.RequestAborted;
            // One request per element. No polling, no screen bitmap, no audio on this lane.
            // A bounded cache avoids rerunning PLaMo when a visible label moves or returns.
            var cache=new Dictionary<(string Text,string Language),(byte Kind,string Text)>();
            while(!token.IsCancellationRequested){
                using var bytes=await SurfaceWire.ReceiveOwnedAsync(ws,token);
                if(bytes==null)break;
                var p=SurfaceWire.DecodeText(bytes.Memory.Span);
                if(p.Kind!=SurfaceWire.Observe)throw new InvalidDataException();
                var key=(p.Text,p.Language);
                if(!cache.TryGetValue(key,out var result)){
                    try{
                        using var deadline=CancellationTokenSource.CreateLinkedTokenSource(token);
                        deadline.CancelAfter(TimeSpan.FromSeconds(20));
                        // FastText is the existing shared lid.176.ftz model.
                        // Unknown/short/low-margin labels must not be skipped or
                        // sent to PLaMo as a bogus source language ("und").
                        var detected=await detector.DetectAsync(p.Text,deadline.Token);
                        bool reliable=detected.Reliable&&detected.Language!="und"&&
                            SurfaceWire.LanguageValid(detected.Language);
                        // Kana is strong Japanese script evidence even for
                        // tiny UI labels (where FastText may be unreliable).
                        bool kana=p.Text.Any(c=>c is >= '\u3041' and <= '\u3096' or >= '\u30a1' and <= '\u30fa');
                        if(!p.Text.Any(char.IsLetter)||(kana&&p.Language=="ja")||(!kana&&reliable&&string.Equals(
                            detected.Language,p.Language,StringComparison.OrdinalIgnoreCase)))
                            result=(SurfaceWire.Original,"");
                        else{
                            string? source=kana?"ja":reliable?detected.Language:null; // PLaMo automatic source if uncertain
                            var response=await translator.TranslateAsync(new TranslationRequest {
                                Text=p.Text,SourceLang=source,TargetLang=p.Language,MaxTokens=512
                            },deadline.Token);
                            string value=response.Translation;
                            result=string.Equals(value,p.Text,StringComparison.Ordinal)?
                                (SurfaceWire.Original,""):(SurfaceWire.Translated,value);
                        }
                        // Validate even a bad/oversized model result before caching.
                        _=SurfaceWire.EncodeText(p with{Kind=result.Kind,Text=result.Text});
                        if(cache.Count>=512)cache.Clear();
                        cache[key]=result;
                    }catch(OperationCanceledException) when(token.IsCancellationRequested){throw;}
                     catch(Exception e){
                        // A single bad label or inference timeout must not
                        // disconnect the other visible elements.
                        Console.Error.WriteLine("Surface text element retry: "+e.GetType().Name);
                        result=(SurfaceWire.Retry,"");
                    }
                }
                await SurfaceWire.SendAsync(ws,SurfaceWire.EncodeText(p with {Kind=result.Kind,Text=result.Text}),token);
            }
        }catch(OperationCanceledException){}
         catch(Exception e){Console.Error.WriteLine("Surface text lane closed: "+e.GetType().Name);}
        finally{textSlots.Release();}
    }

    // The v2 receive loop never waits for inference. Each model task
    // replies independently, and a request ID can be cancelled separately.
    public async Task TextParallelAsync(HttpContext context,string secret,ITranslationService translator)
    {
        if(!Authorize(context,secret))return;
        if(!textSlots.Wait(0)){context.Response.StatusCode=503;return;}
        try{
            using var ws=await context.WebSockets.AcceptWebSocketAsync();
            using var stop=CancellationTokenSource.CreateLinkedTokenSource(context.RequestAborted);
            using var sendGate=new SemaphoreSlim(1,1);
            var active=new Dictionary<ulong,CancellationTokenSource>();
            object sync=new();
            var jobs=new List<Task>();
            async Task ReplyBytes(byte[] bytes){
                await sendGate.WaitAsync(stop.Token);
                try{await SurfaceWire.SendAsync(ws,bytes,stop.Token);}
                finally{sendGate.Release();}
            }
            Task Reply(SurfaceTextPacket p)=>ReplyBytes(SurfaceWire.EncodeText(p));
            async Task Run(SurfaceTextPacket p,string? source,CancellationTokenSource request){
                try{
                    using var deadline=CancellationTokenSource.CreateLinkedTokenSource(request.Token);
                    deadline.CancelAfter(TimeSpan.FromSeconds(40));
                    byte[] encoded;
                    try{
                        var value=await translator.TranslateAsync(new TranslationRequest {
                            Text=p.Text,SourceLang=source,TargetLang=p.Language,MaxTokens=512
                        },deadline.Token);
                        var reply=string.Equals(value.Translation,p.Text,StringComparison.Ordinal)
                            ?p with{Kind=SurfaceWire.Original,Text=""}:p with{Kind=SurfaceWire.Translated,Text=value.Translation};
                        encoded=SurfaceWire.EncodeText(reply);
                    }catch(OperationCanceledException) when(request.IsCancellationRequested){return;}
                    catch(Exception ex){
                        Console.Error.WriteLine("Surface: parallel translation request failed: "+ex.GetType().Name);
                        encoded=SurfaceWire.EncodeText(p with{Kind=SurfaceWire.Retry,Text=""});
                    }
                    if(!request.IsCancellationRequested)await ReplyBytes(encoded);
                }catch(OperationCanceledException){}
                catch(Exception ex){Console.Error.WriteLine("Surface parallel reply: "+ex.GetType().Name);stop.Cancel();ws.Abort();}
                finally{lock(sync){active.Remove(p.Element);request.Dispose();}}
            }
            try{
                while(!stop.IsCancellationRequested){
                    using var bytes=await SurfaceWire.ReceiveOwnedAsync(ws,stop.Token);
                    if(bytes==null)break;
                    if(SurfaceScoredWire.TryCancel(bytes.Memory.Span,out ulong cancel)){
                        lock(sync)if(active.TryGetValue(cancel,out var request))request.Cancel();
                        continue;
                    }
                    var (p,source)=SurfaceScoredWire.Decode(bytes.Memory.Span);
                    CancellationTokenSource? next=null;
                    lock(sync){
                        if(active.ContainsKey(p.Element))throw new InvalidDataException("Duplicate active request ID.");
                        if(active.Count<8){next=CancellationTokenSource.CreateLinkedTokenSource(stop.Token);active.Add(p.Element,next);}
                    }
                    if(next==null){await Reply(p with{Kind=SurfaceWire.Retry,Text=""});continue;}
                    jobs.RemoveAll(t=>t.IsCompleted);
                    jobs.Add(Run(p,source,next));
                }
            }finally{
                stop.Cancel();await Task.WhenAll(jobs);
            }
        }catch(OperationCanceledException){}
        catch(Exception ex){Console.Error.WriteLine("Surface parallel lane closed: "+ex.GetType().Name);}
        finally{textSlots.Release();}
    }

    // One explicit, authenticated local provider/renderer pair. This is a
    // bounded relay, not an invented Six Stars service or a virtual sound card.
    // No audio storage, broadcasting, or waiting for a slow peer indefinitely.
    public async Task AudioAsync(HttpContext context,string secret)
    {
        if(!Authorize(context,secret))return;
        string role=context.Request.Headers["X-Roots-Surface-Role"].ToString();
        if(role is not ("renderer" or "provider")){context.Response.StatusCode=400;return;}
        bool renderer=role=="renderer";
        using var ws=await context.WebSockets.AcceptWebSocketAsync();
        AudioPair pair;
        lock(gate){
            if(audioPair==null||audioPair.Stop.IsCancellationRequested)audioPair=new AudioPair();
            pair=audioPair;
            if(!(renderer?pair.Renderer:pair.Provider).TrySetResult(ws)){ws.Abort();return;}
        }
        using var lifetime=CancellationTokenSource.CreateLinkedTokenSource(context.RequestAborted,pair.Stop.Token);
        try{
            WebSocket peer;
            using(var deadline=CancellationTokenSource.CreateLinkedTokenSource(lifetime.Token)){
                deadline.CancelAfter(TimeSpan.FromSeconds(15));
                peer=await (renderer?pair.Provider.Task:pair.Renderer.Task).WaitAsync(deadline.Token);
            }
            while(!lifetime.IsCancellationRequested){
                using var bytes=await SurfaceWire.ReceiveOwnedAsync(ws,lifetime.Token);
                if(bytes==null)break;
                var packet=SurfaceWire.ReadAudioHeader(bytes.Memory.Span);
                if(renderer?packet.Kind is not (SurfaceWire.OriginalPcm or SurfaceWire.Reset):
                   packet.Kind is not (SurfaceWire.Pcm or SurfaceWire.Silence or SurfaceWire.End or SurfaceWire.BackgroundPcm or SurfaceWire.Reset))
                    throw new InvalidDataException("Wrong audio direction.");
                lock(pair){
                    if(renderer&&packet.Kind==SurfaceWire.Reset)pair.Epoch=packet.Epoch;
                    else if(pair.Epoch!=packet.Epoch)continue; // old capture epoch
                }
                using var send=CancellationTokenSource.CreateLinkedTokenSource(lifetime.Token);
                send.CancelAfter(TimeSpan.FromSeconds(2));
                await SurfaceWire.SendAsync(peer,bytes.Memory,send.Token);
            }
        }catch(OperationCanceledException){}
         catch(Exception e){Console.Error.WriteLine("Surface audio lane closed: "+e.GetType().Name);}
        finally{
            pair.Stop.Cancel();ws.Abort();
            lock(gate){if(ReferenceEquals(audioPair,pair))audioPair=null;}
        }
    }

    private sealed class AudioPair
    {
        public readonly TaskCompletionSource<WebSocket> Renderer=new(TaskCreationOptions.RunContinuationsAsynchronously);
        public readonly TaskCompletionSource<WebSocket> Provider=new(TaskCreationOptions.RunContinuationsAsynchronously);
        public readonly CancellationTokenSource Stop=new();
        public ulong Epoch;
    }
}
