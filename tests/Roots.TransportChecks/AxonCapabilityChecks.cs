// The production Axon socket, TLS identity, real capability registry and
// actual Qwen adapter; only model HTTP inference and device binding fixture
// are controlled. The same persistent mobile socket handles both requests.
using System.Net;
using System.Net.Http.Json;
using System.Net.WebSockets;
using System.Security.Cryptography;
using System.Text.Json;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Wds.Roots.Api.Lotus;
using Wds.Roots.Api.Translation;
using Wds.Roots.Host;

internal static class AxonCapabilityChecks
{
    static void Check(bool ok,string reason){if(!ok)throw new Exception(reason);}
    sealed class Translation:ITranslationService
    {
        public Task<TranslationResponse> TranslateAsync(TranslationRequest request,CancellationToken ct)=>
            Task.FromResult(new TranslationResponse{Translation="translated:"+request.Text});
    }
    sealed class Backend:HttpMessageHandler
    {
        internal readonly TaskCompletionSource Entered=new(TaskCreationOptions.RunContinuationsAsynchronously);
        internal readonly TaskCompletionSource Cancelled=new(TaskCreationOptions.RunContinuationsAsynchronously);
        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request,CancellationToken ct)
        {
            object result;
            switch(request.RequestUri!.AbsolutePath){
                case "/health":result=new{status="ok"};break;
                case "/v1/models":result=new{data=new[]{new{id=IntelligenceProtocol.ModelAlias}}};break;
                case "/v1/chat/completions":
                    Entered.TrySetResult();
                    try{await Task.Delay(Timeout.Infinite,ct);}catch(OperationCanceledException){Cancelled.TrySetResult();throw;}
                    result=new{model=IntelligenceProtocol.ModelAlias,choices=new[]{new{message=new{content="answer"}}}};break;
                default:return new(HttpStatusCode.NotFound);
            }
            return new(HttpStatusCode.OK){Content=JsonContent.Create(result)};
        }
    }
    static Task Send(ClientWebSocket s,object frame,CancellationToken ct)=>
        s.SendAsync(new ArraySegment<byte>(JsonSerializer.SerializeToUtf8Bytes(frame)),WebSocketMessageType.Text,true,ct);
    static async Task<JsonDocument> Read(ClientWebSocket s,CancellationToken ct)
    {
        using var stream=new MemoryStream();byte[] b=new byte[8192];
        while(true){
            var r=await s.ReceiveAsync(b.AsMemory(),ct);
            Check(r.MessageType==WebSocketMessageType.Text,"Expected Axon result.");
            stream.Write(b,0,r.Count);Check(stream.Length<=65536,"Axon result bounds.");
            if(r.EndOfMessage)return JsonDocument.Parse(stream.ToArray());
        }
    }
    internal static async Task RunAsync()
    {
        using var deadline=new CancellationTokenSource(TimeSpan.FromSeconds(20));var ct=deadline.Token;
        string directory=Path.Combine(Path.GetTempPath(),"roots-axon-capability-"+Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try{
            using var certificate=DesktopTlsIdentity.Load(directory);
            string pin=Convert.ToHexString(SHA256.HashData(certificate.RawData)).ToLowerInvariant(),secret=new('a',64),device=new('b',64);
            // Retain handler for cancellation observations.
            using var fake=new Backend();
            using var backendHttp=new HttpClient(fake);
            using var backend=new IntelligenceBackend(backendHttp);
            var lotus=new LocalTranslationLotus(new Translation(),16);
            var detector=new ControlledDetector();
            bool granted=true;
            var runtime=new AxonCapabilityRuntime(lotus.Standard,lotus.Standard,lotus,detector,backend,
                ctx=>granted&&ctx.Request.Headers["X-Roots-Translation-Device"].ToString()==device,pin,lotus);
            var builder=WebApplication.CreateBuilder(new WebApplicationOptions{Args=[]});
            builder.Logging.ClearProviders();
            builder.WebHost.ConfigureKestrel(k=>{k.Listen(IPAddress.Loopback,0);k.Listen(IPAddress.Loopback,0,l=>l.UseHttps(certificate));});
            await using var app=builder.Build();app.UseWebSockets();
            LocalTranslationSocket.Map(app,lotus.Standard,lotus.Standard,secret,detector,true,ct,
                _=>new{granted=true},runtime);
            await app.StartAsync(ct);
            var addresses=app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses;
            Uri mobile=new(addresses.Single(a=>a.StartsWith("https://")).Replace("https://","wss://")+AxonCapabilityRuntime.SocketPath);
            Uri browser=new(addresses.Single(a=>a.StartsWith("http://")).Replace("http://","ws://")+AxonCapabilityRuntime.SocketPath);
            using var m=new ClientWebSocket();
            m.Options.Proxy=null;m.Options.RemoteCertificateValidationCallback=(_,cert,_,_)=>
                cert!=null&&Convert.ToHexString(SHA256.HashData(cert.GetRawCertData())).Equals(pin,StringComparison.OrdinalIgnoreCase);
            m.Options.SetRequestHeader("X-SixStars-Token",secret);m.Options.SetRequestHeader("X-Roots-Translation-Device",device);
            await m.ConnectAsync(mobile,ct);
            using(var ready=await Read(m,ct)){
                Check(ready.RootElement.GetProperty("ok").GetBoolean(),"Pair accepted");
                Check(ready.RootElement.GetProperty("axon").GetString()!.StartsWith("root://id/"+pin+"/axon/"),"Stable identity-qualified Axon address.");
                Check(ready.RootElement.GetProperty("capabilities").EnumerateArray().Any(x=>x.GetString()=="intelligence.generate"),"Same pairing advertises intelligence.");
            }
            using var b=new ClientWebSocket();b.Options.Proxy=null;b.Options.SetRequestHeader("Origin","chrome-extension://"+new string('a',32));
            await b.ConnectAsync(browser,ct);await Send(b,new{type="auth",token=secret},ct);
            using(var ready=await Read(b,ct))Check(ready.RootElement.GetProperty("ok").GetBoolean(),"Browser authorized.");
            await Send(b,new{type="invoke",id="denied",capability="intelligence.health",input=new{}},ct);
            using(var denied=await Read(b,ct))Check(denied.RootElement.GetProperty("error").GetString()=="capability_denied","Browser cannot acquire paired intelligence.");
            await Send(m,new{type="invoke",id="health",capability="intelligence.health",input=new{}},ct);
            using(var health=await Read(m,ct))Check(health.RootElement.GetProperty("output").GetProperty("modelSha").GetString()==IntelligenceProtocol.ModelSha,"Pinned general provider health.");
            await Send(m,new{type="invoke",id="generation",capability="intelligence.generate",input=new{version=1,model=IntelligenceProtocol.Model,modelSha=IntelligenceProtocol.ModelSha,prompt="Test",maxTokens=64}},ct);
            await fake.Entered.Task.WaitAsync(ct);
            Check(lotus.Capacity.StandardActive==1&&lotus.Capacity.RealtimeActive==0,"General intelligence uses ordinary Astro admission.");
            await Send(m,new{type="invoke",id="translation",capability="language.translate",input=new{text="bonjour",targetLang="en"}},ct);
            using(var translated=await Read(m,ct))Check(translated.RootElement.GetProperty("id").GetString()=="translation"&&translated.RootElement.GetProperty("output").GetProperty("translation").GetString()=="translated:bonjour","Independent translation on same socket during generation.");
            await Send(m,new{type="cancel",id="generation"},ct);
            await fake.Cancelled.Task.WaitAsync(ct);
            while(lotus.Capacity.Active!=0)await Task.Delay(10,ct);
            granted=false;
            await Send(m,new{type="invoke",id="revoked",capability="intelligence.health",input=new{}},ct);
            using(var denied=await Read(m,ct))Check(denied.RootElement.GetProperty("error").GetString()=="capability_denied","Capability binding rechecked.");
            m.Abort();b.Abort();await app.StopAsync(ct);
            Console.WriteLine("Shared authenticated Axon: generic capabilities, ordinary admission, correlated mixed work, cancellation and denial passed.");
        }finally{Directory.Delete(directory,true);}
    }
}
