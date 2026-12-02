// Production Surface WebSocket client -> real host routes -> actual private
// TLS stream -> shared provider; only model inference/hardware are substitutes.
using System.Collections.Concurrent;
using System.Net;
using System.Net.WebSockets;
using System.Text.Json;
using System.Security.Cryptography;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Wds.Roots.Api.Lotus;
using Wds.Roots.Api.Surface;
using Wds.Roots.Api.Translation;
using Wds.Roots.Host;

internal static class LiveLotusChecks
{
    static void Check(bool ok,string why){if(!ok)throw new Exception(why);}
    static async Task Until(Func<bool> ok,CancellationToken ct){while(!ok())await Task.Delay(20,ct);}
    static long Now()=>DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
    sealed class Provider(string name):ITranslationService
    {
        internal ConcurrentDictionary<string,TaskCompletionSource> Held {get;}=new();
        internal ConcurrentDictionary<string,bool> Cancelled {get;}=new();
        internal ConcurrentDictionary<string,int> Calls {get;}=new();
        public async Task<TranslationResponse> TranslateAsync(TranslationRequest request,CancellationToken ct)
        {
            Calls.AddOrUpdate(request.Text,1,(_,n)=>n+1);
            try{
                if(request.Text.StartsWith("hold",StringComparison.Ordinal)&&(name=="remote"||request.Text.StartsWith("hold local",StringComparison.Ordinal))){
                    var release=new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
                    Held[request.Text]=release;await release.Task.WaitAsync(ct);
                }
                if(name=="remote"&&request.Text=="fail")throw new IOException("Controlled remote failure.");
                return new(){Translation=name+":"+request.Text};
            }catch(OperationCanceledException){Cancelled[request.Text]=true;throw;}
        }
    }
    static async Task Send(ClientWebSocket ws,object data,CancellationToken ct)
    {
        await ws.SendAsync(JsonSerializer.SerializeToUtf8Bytes(data).AsMemory(),WebSocketMessageType.Text,true,ct);
    }
    static async Task<JsonDocument> Read(ClientWebSocket ws,CancellationToken ct)
    {
        using var stream=new MemoryStream();byte[] buffer=new byte[4096];
        while(true){
            var part=await ws.ReceiveAsync(buffer.AsMemory(),ct);
            Check(part.MessageType==WebSocketMessageType.Text,"Expected compatibility socket message.");
            stream.Write(buffer,0,part.Count);Check(stream.Length<=65536,"Compatibility response bounds.");
            if(part.EndOfMessage)return JsonDocument.Parse(stream.ToArray());
        }
    }
    static async Task<ClientWebSocket> Open(Uri endpoint,string token,bool mobile,byte[] pin,CancellationToken ct)
    {
        var ws=new ClientWebSocket();ws.Options.Proxy=null;
        if(mobile){
            ws.Options.SetRequestHeader("X-SixStars-Token",token);
            ws.Options.RemoteCertificateValidationCallback=(_,certificate,_,_)=>
                certificate!=null&&CryptographicOperations.FixedTimeEquals(SHA256.HashData(certificate.GetRawCertData()),pin);
        }else ws.Options.SetRequestHeader("Origin","chrome-extension://"+new string('a',32));
        try{
            await ws.ConnectAsync(endpoint,ct);
            if(!mobile)await Send(ws,new{type="auth",token},ct);
            using var ready=await Read(ws,ct);
            Check(ready.RootElement.GetProperty("ok").GetBoolean(),"Authenticated production frontend socket.");
            Check(mobile?ready.RootElement.GetProperty("binding").GetProperty("granted").GetBoolean():ready.RootElement.GetProperty("binding").ValueKind==JsonValueKind.Null,"Binding metadata only on authenticated mobile ingress.");
            return ws;
        }catch{ws.Dispose();throw;}
    }
    static async Task<string> Translate(ClientWebSocket ws,string id,string value,CancellationToken ct)
    {
        // Deliberately include untrusted priority metadata. The authenticated
        // transport, not the JSON fields, determines the frontend.
        await Send(ws,new{type="invoke",id,capability="language.translate",input=new{text=value,sourceLang="ja",targetLang="en",maxTokens=64},frontend="live",priority=65535},ct);
        using var result=await Read(ws,ct);
        Check(result.RootElement.GetProperty("id").GetString()==id&&result.RootElement.GetProperty("ok").GetBoolean(),"Correlated frontend result.");
        return result.RootElement.GetProperty("output").GetProperty("translation").GetString()!;
    }
    internal static async Task RunAsync()
    {
        using var deadline=new CancellationTokenSource(TimeSpan.FromSeconds(60));var ct=deadline.Token;
        string root=Path.Combine(Path.GetTempPath(),"roots-live-"+Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        var ports=new ConcurrentDictionary<string,int>();
        var network=new MeshNetworkProfile(IPAddress.Loopback,0,p=>new IPEndPoint(IPAddress.Loopback,ports[p.Pin]),
            (ip,local)=>IPAddress.IsLoopback(ip)&&(local==null||IPAddress.IsLoopback(local)));
        byte[] profile=RandomNumberGenerator.GetBytes(32);
        var local=new Provider("local");var remote=new Provider("remote");
        AstroComputeRuntime Runtime(Provider p){
            var perf=new AstroPerformanceIndex();perf.Observe(new AstroTiming(1000,100,1000,1000),Now());
            return new(new LocalTranslationLotus(p,16,perf),profile,()=>new AstroResourceObservation(Now(),8192,10,false,null,null,AstroForeground.Clear),perf,ct);
        }
        var ar=Runtime(local);var br=Runtime(remote);
        string ap=Path.Combine(root,"a"),bp=Path.Combine(root,"b");
        string pin="";
        try{
            await using(var a=new DesktopMeshService(null!,ap,true,networkProfile:network))
            await using(var b=new DesktopMeshService(null!,bp,true,networkProfile:network)){
                a.AttachCompute(ar);b.AttachCompute(br);a.Enable(true);b.Enable(true);
                var ai=MeshInvitation.Parse(a.Invitations().Single());var bi=MeshInvitation.Parse(b.Invitations().Single());pin=bi.Pin;
                ports[ai.Pin]=a.ListenerPort;ports[bi.Pin]=b.ListenerPort;a.Bind(bi.Uri);b.Bind(ai.Uri);
                await Until(()=>a.FreshPresence(bi.Pin)!=null&&b.FreshPresence(ai.Pin)!=null,ct);
                b.SetComputePolicy(new AstroSharePolicy(Enabled:true));b.SetComputeGrant(ai.Pin,true);
                var live=a.LiveTranslation(ar);
                string secret=Convert.ToHexString(RandomNumberGenerator.GetBytes(32)).ToLowerInvariant(),tokenPath=Path.Combine(root,"token.txt");
                File.WriteAllText(tokenPath,secret);
                using var tls=DesktopTlsIdentity.Load(Path.Combine(root,"compute-tls"));
                byte[] tlsPin=SHA256.HashData(tls.RawData);
                var builder=WebApplication.CreateBuilder(new WebApplicationOptions{Args=[]});
                builder.Logging.ClearProviders();builder.WebHost.ConfigureKestrel(k=>{
                    k.Listen(IPAddress.Loopback,0);k.Listen(IPAddress.Loopback,0,listener=>listener.UseHttps(tls));
                });
                await using var app=builder.Build();app.UseWebSockets();
                var detector=new ControlledDetector();
                SurfaceRoutes.Map(app,secret,live,live,detector);
                LocalTranslationSocket.Map(app,a.LiveTranslation(ar,TranslationFrontend.Browser),
                    a.LiveTranslation(ar,TranslationFrontend.Android),secret,detector,true,ct,_=>new{granted=true,route="controlled-binding"});
                await app.StartAsync(ct);
                var addresses=app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses;
                string address=addresses.Single(x=>x.StartsWith("http://",StringComparison.Ordinal));
                string secure=addresses.Single(x=>x.StartsWith("https://",StringComparison.Ordinal));
                var browserEndpoint=new Uri(address.Replace("http://","ws://")+"/api/axon/v1/socket");
                var mobileEndpoint=new Uri(secure.Replace("https://","wss://")+"/api/axon/v1/socket");
                using(var rejected=new ClientWebSocket()){
                    rejected.Options.Proxy=null;rejected.Options.CollectHttpResponseDetails=true;
                    rejected.Options.RemoteCertificateValidationCallback=(_,certificate,_,_)=>
                        certificate!=null&&CryptographicOperations.FixedTimeEquals(SHA256.HashData(certificate.GetRawCertData()),tlsPin);
                    rejected.Options.SetRequestHeader("X-SixStars-Token",new string('0',64));
                    try{await rejected.ConnectAsync(mobileEndpoint,ct);throw new Exception("Unpaired Android accepted.");}
                    catch(WebSocketException){Check((int)rejected.HttpStatusCode==401,"Unpaired TLS mobile upgrade denied.");}
                }
                using var browser=await Open(browserEndpoint,secret,false,tlsPin,ct);
                using var mobile=await Open(mobileEndpoint,secret,true,tlsPin,ct);
                await using(var socket=new SurfaceTranslationSocket(tokenPath,ct,new Uri(address.Replace("http://","ws://")+"/api/axon/v1/surface/text"))){
                    Task<SurfaceTextPacket> Request(string s,CancellationToken token)=>socket.RequestAsync(new SurfaceTextPacket(SurfaceWire.Observe,1,0,0,120,26,320,0,0,"en",s),"ja",token);
                    Check((await Request("disabled",ct)).Text=="local:disabled"&&remote.Calls.IsEmpty,"No implicit live disclosure.");
                    // All frontends enter the Lotus, but none may send private
                    // text until their own source is enabled.
                    Check(await Translate(browser,"b-off","browser off",ct)=="local:browser off"&&
                        await Translate(mobile,"m-off","mobile off",ct)=="local:mobile off"&&remote.Calls.IsEmpty,"Remote defaults off for both frontends.");
                    a.SetLivePolicy(new LiveLotusPolicy(false,[bi.Pin],8000,true,BrowserEnabled:true));
                    Check(await Translate(browser,"b-first","browser first",ct)=="local:browser first","Cold browser request remains local.");
                    await Until(()=>a.WarmRouteCount==1,ct);
                    long browserConnections=a.LiveConnections;
                    Check(await Translate(browser,"b-next","browser next",ct)=="remote:browser next","Chrome activates and uses continuous Lotus without Surface.");
                    await Until(()=>a.LiveRemoteActive==0,ct);
                    Check(await Translate(mobile,"m-denied","mobile denied",ct)=="local:mobile denied"&&
                        !remote.Calls.ContainsKey("mobile denied"),"Browser consent does not authorize Android.");
                    Check((await Request("live denied",ct)).Text=="local:live denied"&&!remote.Calls.ContainsKey("live denied"),"Browser consent does not authorize Surface.");
                    a.SetLivePolicy(new LiveLotusPolicy(false,[bi.Pin],8000,true,AndroidEnabled:true));
                    await Translate(mobile,"m-first","mobile first",ct);
                    await Until(()=>a.WarmRouteCount==1&&a.LiveConnections>browserConnections,ct);
                    Check(await Translate(mobile,"m-next","mobile next",ct)=="remote:mobile next","Paired Android activates and uses the persistent Lotus.");
                    await Until(()=>a.LiveRemoteActive==0,ct);
                    Check(await Translate(browser,"b-denied","browser denied",ct)=="local:browser denied"&&
                        !remote.Calls.ContainsKey("browser denied"),"Android consent does not authorize browser.");
                    long beforeCombined=a.LiveConnections;
                    a.SetLivePolicy(new LiveLotusPolicy(true,[bi.Pin],8000,true,BrowserEnabled:true,AndroidEnabled:true));
                    await Request("first",ct);
                    await Until(()=>a.WarmRouteCount==1&&a.LiveConnections>beforeCombined,ct);
                    long connections=a.LiveConnections;Guid instance=a.LiveInstance;
                    var browserHeld=Translate(browser,"b-held","hold browser",ct);
                    await Until(()=>remote.Held.ContainsKey("hold browser"),ct);
                    // Android must fall back to the ordinary local lane even
                    // if its client claims a live priority. The other remote
                    // lane remains available to a real Surface/speech need.
                    var mobileLocal=Translate(mobile,"m-held","hold local mobile",ct);
                    await Until(()=>local.Held.ContainsKey("hold local mobile"),ct);
                    Check(ar.Local.Capacity.StandardActive==1&&ar.Local.Capacity.RealtimeActive==0&&
                        !remote.Calls.ContainsKey("hold local mobile"),"Mobile fallback keeps ordinary priority and cannot occupy the reserved remote lane.");
                    var liveHeld=Request("hold protected live",ct);
                    await Until(()=>remote.Held.ContainsKey("hold protected live"),ct);
                    Check(br.Local.Capacity.RemoteActive==2,"Live translation retains peer capacity under browser/mobile load.");
                    remote.Held["hold protected live"].TrySetResult();
                    Check((await liveHeld).Text=="remote:hold protected live"&&!browserHeld.IsCompleted,"Live reply independently delivered.");
                    local.Held["hold local mobile"].TrySetResult();
                    Check(await mobileLocal=="local:hold local mobile","Ordinary local fallback completes.");
                    remote.Held["hold browser"].TrySetResult();
                    Check(await browserHeld=="remote:hold browser","Browser work completes independently.");
                    await Until(()=>a.LiveRemoteActive==0,ct);
                    Check(await Translate(mobile,"m-reused","mobile reuse",ct)=="remote:mobile reuse"&&a.LiveConnections==connections,
                        "Android reuses the exact warmed connection shared with Chrome and Surface.");
                    await Until(()=>a.LiveRemoteActive==0,ct);
                    var one=Request("hold one",ct);var two=Request("hold two",ct);
                    await Until(()=>remote.Held.ContainsKey("hold one")&&remote.Held.ContainsKey("hold two"),ct);
                    Check(br.Local.Capacity.RemoteActive==2,"Two simultaneous requests on one warm stream.");
                    remote.Held["hold two"].TrySetResult();
                    Check((await two).Text=="remote:hold two"&&!one.IsCompleted,"Out-of-order live frontend replies.");
                    remote.Held["hold one"].TrySetResult();Check((await one).Text=="remote:hold one","First correlated reply.");
                    await Until(()=>a.LiveRemoteActive==0,ct);
                    Check((await Request("next",ct)).Text=="remote:next"&&a.LiveConnections==connections,"Successive element reuses established peer stream.");
                    await Until(()=>a.LiveRemoteActive==0,ct);
                    using var cancelled=CancellationTokenSource.CreateLinkedTokenSource(ct);
                    var pending=Request("hold cancel",cancelled.Token);var other=Request("hold other",ct);
                    await Until(()=>remote.Held.ContainsKey("hold cancel")&&remote.Held.ContainsKey("hold other"),ct);
                    cancelled.Cancel();try{await pending;throw new Exception("Cancellation lost.");}catch(OperationCanceledException){}
                    remote.Held["hold other"].TrySetResult();Check((await other).Text=="remote:hold other","Cancellation is lane scoped.");
                    await Until(()=>remote.Cancelled.ContainsKey("hold cancel")&&a.LiveRemoteActive==0,ct);
                    Check((await Request("after cancel",ct)).Text=="remote:after cancel"&&a.LiveConnections==connections,
                        "Cancelling one request leaves the warmed connection usable.");
                    await Until(()=>a.LiveRemoteActive==0,ct);
                    Check((await Request("fail",ct)).Text=="local:fail","Provider failure falls back.");
                    await Until(()=>a.LiveRemoteActive==0,ct);
                    a.NetworkMoved();
                    await Until(()=>a.LiveConnections>connections&&a.WarmRouteCount==1,ct);
                    Check(a.LiveInstance==instance&&(await Request("after movement",ct)).Text=="remote:after movement",
                        "Route change replaces transport, not the persistent Lotus identity.");
                    await Until(()=>a.LiveRemoteActive==0,ct);
                    a.SetLivePolicy(new LiveLotusPolicy(false,[]));
                    Check((await Request("off",ct)).Text=="local:off"&&!remote.Calls.ContainsKey("off"),"Revocation stops new disclosures.");
                    Check(await Translate(browser,"b-revoked","browser revoked",ct)=="local:browser revoked"&&
                        await Translate(mobile,"m-revoked","mobile revoked",ct)=="local:mobile revoked"&&
                        !remote.Calls.ContainsKey("browser revoked")&&!remote.Calls.ContainsKey("mobile revoked"),"Revocation applies to both ordinary frontends.");
                    browser.Abort();mobile.Abort();
                }
                await app.StopAsync(ct);
            }
            var retained=new AstroRouteHistory(Path.Combine(ap,"astro-routes.rbin")).Get(pin,profile);
            Check(retained is {Accepted:>=6,Failed:>=1},"Node/profile observations survive restart.");
            Console.WriteLine("Continuous Lotus actual Surface, Chrome and paired Android TLS sockets: consent, shared warm multiplex, protected capacity, cancellation, fallback and retained route history passed.");
        }finally{Directory.Delete(root,true);}
    }
}
