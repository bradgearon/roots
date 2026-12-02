// Production Surface WebSocket client -> real host routes -> actual private
// TLS stream -> shared provider; only model inference/hardware are substitutes.
using System.Collections.Concurrent;
using System.Net;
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
                if(name=="remote"&&request.Text.StartsWith("hold",StringComparison.Ordinal)){
                    var release=new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
                    Held[request.Text]=release;await release.Task.WaitAsync(ct);
                }
                if(name=="remote"&&request.Text=="fail")throw new IOException("Controlled remote failure.");
                return new(){Translation=name+":"+request.Text};
            }catch(OperationCanceledException){Cancelled[request.Text]=true;throw;}
        }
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
                var builder=WebApplication.CreateBuilder(new WebApplicationOptions{Args=[]});
                builder.Logging.ClearProviders();builder.WebHost.ConfigureKestrel(k=>k.Listen(IPAddress.Loopback,0));
                await using var app=builder.Build();app.UseWebSockets();
                SurfaceRoutes.Map(app,secret,live,live,new ControlledDetector());
                await app.StartAsync(ct);
                string address=app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.Single();
                await using(var socket=new SurfaceTranslationSocket(tokenPath,ct,new Uri(address.Replace("http://","ws://")+"/api/surface/v2/text"))){
                    Task<SurfaceTextPacket> Request(string s,CancellationToken token)=>socket.RequestAsync(new SurfaceTextPacket(SurfaceWire.Observe,1,0,0,120,26,320,0,0,"en",s),"ja",token);
                    Check((await Request("disabled",ct)).Text=="local:disabled"&&remote.Calls.IsEmpty,"No implicit live disclosure.");
                    a.SetLivePolicy(new LiveLotusPolicy(true,[bi.Pin],8000,true));
                    await Request("first",ct);
                    await Until(()=>a.WarmRouteCount==1,ct);
                    long connections=a.LiveConnections;Guid instance=a.LiveInstance;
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
                }
                await app.StopAsync(ct);
            }
            var retained=new AstroRouteHistory(Path.Combine(ap,"astro-routes.rbin")).Get(pin,profile);
            Check(retained is {Accepted:>=6,Failed:>=1},"Node/profile observations survive restart.");
            Console.WriteLine("Continuous Lotus actual Surface socket: first need, warm multiplex, out-of-order delivery, cancellation, fallback and retained route history passed.");
        }finally{Directory.Delete(root,true);}
    }
}
