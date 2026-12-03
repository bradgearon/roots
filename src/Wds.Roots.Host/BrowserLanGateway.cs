using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Net;
using System.Net.Quic;
using System.Net.Sockets;
using System.Net.WebSockets;
using System.Security.Cryptography;
using System.Security.Cryptography.X509Certificates;
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Connections.Features;
using Microsoft.AspNetCore.Http.Features;
using Microsoft.AspNetCore.Server.Kestrel.Core;

namespace Wds.Roots.Host;

// Browser-only LAN gateway. The HTTP bootstrap contains no secret or content;
// the existing local socket and Tree API remain loopback-only. Browser frames
// travel over browser-verified WebTransport (QUIC/TLS 1.3).
internal sealed class BrowserLanGateway : IAsyncDisposable
{
    const int InLimit=256*1024, OutLimit=900*1024;
    static readonly JsonSerializerOptions Json=new(JsonSerializerDefaults.Web);
    readonly string _secret, _name, _stablePin;
    readonly X509Certificate2 _stable;
    readonly int _localPort;
    readonly bool _tree;
    readonly CancellationTokenSource _stop=new();
    readonly SemaphoreSlim _sessions=new(16);
    readonly HttpClient _local=new(new HttpClientHandler{AllowAutoRedirect=false,UseProxy=false})
        {Timeout=Timeout.InfiniteTimeSpan,MaxResponseContentBufferSize=OutLimit};
    BrowserMdns? _mdns;
    WebApplication? _app;
    X509Certificate2? _tls;
    Task? _rotation;
    public BrowserLanGateway(string secret,X509Certificate2 stable,int localPort,bool tree)
    {
        _secret=secret;_stable=stable;_localPort=localPort;_tree=tree;
        _name=BrowserLanProtocol.HostName(secret);_stablePin=BrowserLanProtocol.Pin(stable);
    }
    static bool ExtensionOrigin(string origin)
    {
        const string prefix="chrome-extension://";
        return origin.StartsWith(prefix,StringComparison.Ordinal)&&origin.Length==prefix.Length+32&&
            origin[prefix.Length..].All(c=>c is >= 'a' and <= 'p');
    }
    static bool Peer(HttpContext ctx)=>ctx.Connection.RemoteIpAddress is {} remote&&
        ctx.Connection.LocalIpAddress is {} local&&BrowserLanProtocol.OnLink(remote,local);
    public async Task StartAsync(CancellationToken ct)
    {
        AppContext.SetSwitch("Microsoft.AspNetCore.Server.Kestrel.Experimental.WebTransportAndH3Datagrams",true);
        bool transport=await StartAvailableListeners(ct);
        // A multicast bind failure must not tear down working direct TLS.
        try{_mdns=new BrowserMdns(_name);}
        catch(SocketException e){Console.Error.WriteLine("Roots browser mDNS unavailable: "+e.SocketErrorCode+"; direct signed routes remain available.");}
        _rotation=Rotate(transport);
        Console.WriteLine(transport?"ROOTS BROWSER LAN: key-based discovery active; no Surface companion required.":
            "ROOTS BROWSER LAN: discovery active, secure QUIC transport unavailable; check Windows QUIC support and UDP 8226.");
    }
    async Task<bool> StartAvailableListeners(CancellationToken ct)
    {
        if(QuicConnection.IsSupported){
            try{await StartListeners(ct,true);return true;}
            catch(Exception e) when(!ct.IsCancellationRequested){
                Console.Error.WriteLine("Roots browser QUIC startup: "+e.GetType().Name);
                await StopListeners();
            }
        }
        await StartListeners(ct,false);return false;
    }
    X509Certificate2 Certificate()
    {
        using var ec=ECDsa.Create(ECCurve.NamedCurves.nistP256);
        var req=new CertificateRequest("CN="+_name,ec,HashAlgorithmName.SHA256);
        req.CertificateExtensions.Add(new X509BasicConstraintsExtension(false,false,0,true));
        req.CertificateExtensions.Add(new X509KeyUsageExtension(X509KeyUsageFlags.DigitalSignature,true));
        req.CertificateExtensions.Add(new X509EnhancedKeyUsageExtension(new OidCollection{new Oid("1.3.6.1.5.5.7.3.1")},false));
        var san=new SubjectAlternativeNameBuilder();san.AddDnsName(_name);
        foreach(var ip in BrowserLanProtocol.Interfaces().Select(a=>a.Ip).Distinct())san.AddIpAddress(ip);
        req.CertificateExtensions.Add(san.Build());
        using var cert=req.CreateSelfSigned(DateTimeOffset.UtcNow.AddHours(-1),DateTimeOffset.UtcNow.AddDays(12));
        return X509CertificateLoader.LoadPkcs12(cert.Export(X509ContentType.Pfx),null,
            OperatingSystem.IsWindows()?X509KeyStorageFlags.UserKeySet:X509KeyStorageFlags.EphemeralKeySet);
    }
    async Task StartListeners(CancellationToken ct,bool transport)
    {
        _tls=transport?Certificate():null;
        var builder=WebApplication.CreateBuilder(new WebApplicationOptions{Args=[]});
        builder.Logging.SetMinimumLevel(LogLevel.Warning);
        builder.Services.Configure<Microsoft.Extensions.Hosting.HostOptions>(o=>o.ShutdownTimeout=TimeSpan.FromSeconds(2));
        builder.WebHost.ConfigureKestrel(o=>{
            o.AddServerHeader=false;
            o.Limits.MaxRequestBodySize=4096;
            o.ListenAnyIP(BrowserLanProtocol.DiscoveryPort,l=>l.Protocols=HttpProtocols.Http1);
            if(transport)o.ListenAnyIP(BrowserLanProtocol.TransportPort,l=>{l.Protocols=HttpProtocols.Http3;l.UseHttps(_tls!);});
        });
        _app=builder.Build();
        string tlsPin=_tls==null?"":BrowserLanProtocol.Pin(_tls);
        _app.Run(async ctx=>{
            if(!Peer(ctx)){ctx.Response.StatusCode=404;return;}
            string origin=ctx.Request.Headers.Origin.ToString();
            if(ctx.Connection.LocalPort==BrowserLanProtocol.DiscoveryPort&&ctx.Request.Path=="/roots/browser/v2/discover")
            {
                if(origin.Length!=0&&!ExtensionOrigin(origin)){ctx.Response.StatusCode=403;return;}
                if(ExtensionOrigin(origin))ctx.Response.Headers.AccessControlAllowOrigin=origin;
                // Older Chromium private-network preflight. This grants no
                // application data or bearer credentials to the caller.
                if(ctx.Request.Method=="OPTIONS"&&ExtensionOrigin(origin)){
                    ctx.Response.Headers.AccessControlAllowMethods="GET, OPTIONS";
                    ctx.Response.Headers["Access-Control-Allow-Private-Network"]="true";
                    ctx.Response.StatusCode=204;return;
                }
                if(ctx.Request.Method!="GET"){ctx.Response.StatusCode=405;return;}
                string nonce=ctx.Request.Query["nonce"].ToString(),proof=ctx.Request.Query["proof"].ToString();
                if(!BrowserLanProtocol.Hex(nonce)||!BrowserLanProtocol.Equal(proof,BrowserLanProtocol.QueryProof(_secret,nonce)))
                {ctx.Response.StatusCode=401;return;}
                if(!transport){ctx.Response.StatusCode=503;return;}
                string address=BrowserLanProtocol.Normalize(ctx.Connection.LocalIpAddress!).ToString();
                string name=Environment.MachineName;
                string transcript=BrowserLanProtocol.Transcript(nonce,_stablePin,tlsPin,name,_tree,address);
                using var rsa=_stable.GetRSAPrivateKey()??throw new CryptographicException("Missing Roots identity");
                string signature=Convert.ToBase64String(rsa.SignData(Encoding.UTF8.GetBytes(transcript),HashAlgorithmName.SHA256,RSASignaturePadding.Pkcs1));
                ctx.Response.Headers.CacheControl="no-store";
                if(ExtensionOrigin(origin))ctx.Response.Headers.AccessControlAllowOrigin=origin;
                await ctx.Response.WriteAsJsonAsync(new {name,address,pin=_stablePin,tls=tlsPin,treeAvailable=_tree,
                    certificate=Convert.ToBase64String(_stable.RawData),signature,proof=BrowserLanProtocol.HostProof(_secret,transcript)},ctx.RequestAborted);
                return;
            }
            // Deliberate, isolated opt-in to Kestrel's experimental WebTransport API.
            // Keep the rest of Roots under the normal preview-feature analyzer.
#pragma warning disable CA2252
            var feature=ctx.Features.Get<IHttpWebTransportFeature>();
            if(ctx.Connection.LocalPort!=BrowserLanProtocol.TransportPort||ctx.Request.Path!="/roots/browser/v2/socket"||
                !ExtensionOrigin(origin)||feature?.IsWebTransportRequest!=true)
            {ctx.Response.StatusCode=404;return;}
            if(!_sessions.Wait(0)){ctx.Response.StatusCode=429;return;}
            try
            {
                using var lifetime=CancellationTokenSource.CreateLinkedTokenSource(ctx.RequestAborted,_stop.Token);
                using var authDeadline=CancellationTokenSource.CreateLinkedTokenSource(lifetime.Token);
                authDeadline.CancelAfter(8_000);
                var session=await feature.AcceptAsync(authDeadline.Token);
                try
                {
                    var stream=await session.AcceptStreamAsync(authDeadline.Token);
                    if(stream==null)return;
                    await using(stream)
                    {
                        var direction=stream.Features.Get<IStreamDirectionFeature>();
                        if(direction?.CanRead!=true||direction.CanWrite!=true)return;
                        await using var input=stream.Transport.Input.AsStream(leaveOpen:true);
                        await using var output=stream.Transport.Output.AsStream(leaveOpen:true);
                        await Handle(input,output,origin,lifetime,authDeadline.Token);
                    }
                }
                finally{try{session.Abort(0);}catch{}}
            }
            catch(Exception e) when(e is OperationCanceledException or IOException or WebSocketException or JsonException or InvalidDataException or InvalidOperationException){}
            finally{_sessions.Release();}
#pragma warning restore CA2252
        });
        await _app.StartAsync(ct);
    }
    async Task StopListeners()
    {
        if(_app!=null)
        {
            using var timeout=new CancellationTokenSource(TimeSpan.FromSeconds(3));
            try{await _app.StopAsync(timeout.Token);}catch(OperationCanceledException){}
            await _app.DisposeAsync();_app=null;
        }
        _tls?.Dispose();_tls=null;
    }
    async Task Rotate(bool transport)
    {
        var delay=transport?TimeSpan.FromDays(7):TimeSpan.FromMinutes(1);
        while(!_stop.IsCancellationRequested)
        {
            try
            {
                await Task.Delay(delay,_stop.Token);
                await StopListeners();
                transport=await StartAvailableListeners(_stop.Token);
                delay=transport?TimeSpan.FromDays(7):TimeSpan.FromMinutes(1);
            }
            catch(OperationCanceledException) when(_stop.IsCancellationRequested){break;}
            catch(Exception e)
            {
                Console.Error.WriteLine("Roots browser TLS rotation: "+e.GetType().Name);
                delay=TimeSpan.FromMinutes(1);
            }
        }
    }
    static string? Str(JsonElement e,string name)=>e.ValueKind==JsonValueKind.Object&&e.TryGetProperty(name,out var v)&&v.ValueKind==JsonValueKind.String?v.GetString():null;
    static async Task<JsonDocument?> Read(Stream input,CancellationToken ct)
    {
        byte[] header=new byte[4];
        if(await input.ReadAsync(header.AsMemory(0,1),ct)==0)return null;
        await input.ReadExactlyAsync(header.AsMemory(1),ct);
        int n=BinaryPrimitives.ReadInt32LittleEndian(header);
        if(n<=0||n>InLimit)throw new InvalidDataException("frame_size");
        byte[] bytes=new byte[n];await input.ReadExactlyAsync(bytes,ct);return JsonDocument.Parse(bytes);
    }
    static async Task Write(Stream output,SemaphoreSlim gate,object message,CancellationToken ct)
    {
        byte[] data=JsonSerializer.SerializeToUtf8Bytes(message,Json);
        if(data.Length>OutLimit)throw new InvalidDataException("response_size");
        byte[] frame=new byte[data.Length+4];BinaryPrimitives.WriteInt32LittleEndian(frame,data.Length);data.CopyTo(frame,4);
        await gate.WaitAsync(ct);
        try{await output.WriteAsync(frame,ct);await output.FlushAsync(ct);}finally{gate.Release();}
    }
    static async Task<JsonDocument?> Receive(ClientWebSocket socket,CancellationToken ct)
    {
        using var bytes=new MemoryStream();byte[] part=new byte[8192];
        while(true)
        {
            var r=await socket.ReceiveAsync(new ArraySegment<byte>(part),ct);
            if(r.MessageType==WebSocketMessageType.Close)return null;
            if(r.MessageType!=WebSocketMessageType.Text||bytes.Length+r.Count>64*1024)throw new InvalidDataException("socket_frame");
            bytes.Write(part,0,r.Count);if(r.EndOfMessage)return JsonDocument.Parse(bytes.ToArray());
        }
    }
    static Task Send(ClientWebSocket socket,byte[] data,CancellationToken ct)=>
        socket.SendAsync(new ArraySegment<byte>(data),WebSocketMessageType.Text,true,ct);
    async Task Handle(Stream input,Stream output,string origin,CancellationTokenSource life,CancellationToken authCt)
    {
        using var gate=new SemaphoreSlim(1);
        using var first=await Read(input,authCt);
        if(first==null||Str(first.RootElement,"type")!="auth"||
            !LocalTranslationGateway.IsAuthorized(Str(first.RootElement,"token")??"",_secret))
        {await Write(output,gate,new{type="auth",ok=false,error="roots_auth_rejected"},authCt);return;}
        using var socket=new ClientWebSocket();
        socket.Options.Proxy=null;socket.Options.SetRequestHeader("Origin",origin);
        await socket.ConnectAsync(new Uri($"ws://127.0.0.1:{_localPort}/api/translation/v1/socket"),authCt);
        await Send(socket,JsonSerializer.SerializeToUtf8Bytes(new{type="auth",token=_secret},Json),authCt);
        using var ready=await Receive(socket,authCt);
        if(ready==null||Str(ready.RootElement,"type")!="auth"||!ready.RootElement.TryGetProperty("ok",out var ok)||ok.ValueKind!=JsonValueKind.True)
            throw new InvalidDataException("local_auth");
        await Write(output,gate,new{type="auth",ok=true,transport="lan-webtransport",host=Environment.MachineName,pin=_stablePin,treeAvailable=_tree},authCt);
        using var slots=new SemaphoreSlim(8);
        var treeTasks=new List<Task>();
        var treeRequests=new ConcurrentDictionary<string,CancellationTokenSource>(StringComparer.Ordinal);
        async Task FromBrowser()
        {
            while(!life.IsCancellationRequested)
            {
                using var doc=await Read(input,life.Token);
                if(doc==null)return;
                var frame=doc.RootElement;string? type=Str(frame,"type");
                if(type=="tree")
                {
                    treeTasks.RemoveAll(t=>t.IsCompleted);
                    string id=Str(frame,"id")??"";
                    if(id.Length is 0 or >80||treeRequests.ContainsKey(id))throw new InvalidDataException("duplicate_tree_id");
                    if(!slots.Wait(0))
                    {await Write(output,gate,new{type="treeResult",id,result=new{ok=false,error="tree_busy"}},life.Token);continue;}
                    var requestStop=CancellationTokenSource.CreateLinkedTokenSource(life.Token);
                    if(!treeRequests.TryAdd(id,requestStop)){requestStop.Dispose();slots.Release();throw new InvalidDataException("duplicate_tree_id");}
                    var clone=frame.Clone();
                    treeTasks.Add(Task.Run(async()=>{
                        try{await Tree(output,gate,clone,requestStop.Token);}
                        catch(OperationCanceledException) when(requestStop.IsCancellationRequested){}
                        finally{treeRequests.TryRemove(id,out _);requestStop.Dispose();slots.Release();}
                    }));
                }
                else if(type=="treeCancel")
                {
                    string id=Str(frame,"id")??"";
                    if(treeRequests.TryGetValue(id,out var requestStop))
                        try{requestStop.Cancel();}catch(ObjectDisposedException){}
                }
                else if(type is "translate" or "detect" or "cancel" or "ping")
                {
                    byte[] data=Encoding.UTF8.GetBytes(frame.GetRawText());
                    if(data.Length<=64*1024)await Send(socket,data,life.Token);
                }
            }
        }
        async Task ToBrowser()
        {
            while(!life.IsCancellationRequested)
            {
                using var doc=await Receive(socket,life.Token);
                if(doc==null)return;
                await Write(output,gate,doc.RootElement,life.Token);
            }
        }
        Task a=FromBrowser(),b=ToBrowser();
        await Task.WhenAny(a,b);await life.CancelAsync();socket.Abort();
        try{await Task.WhenAll(a,b).WaitAsync(TimeSpan.FromSeconds(2));}catch{}
        try{await Task.WhenAll(treeTasks).WaitAsync(TimeSpan.FromSeconds(2));}catch{}
    }
    async Task Tree(Stream output,SemaphoreSlim gate,JsonElement request,CancellationToken ct)
    {
        string id=Str(request,"id")??"";
        if(id.Length is 0 or >80)return;
        try
        {
            string path=Str(request,"path")??"",method=Str(request,"method")??"";
            if(!_tree){await Write(output,gate,new{type="treeResult",id,result=new{ok=false,error="tree_unavailable"}},ct);return;}
            if(path.Length is 0 or >8192||!path.StartsWith('/')||path.StartsWith("//")||
                path.Contains('\\')||path.Contains('#')||method is not ("GET" or "POST"))throw new InvalidDataException("invalid_tree_route");
            var uri=new Uri($"http://127.0.0.1:{_localPort}/api/tree/v1"+path);
            if(uri.Host!="127.0.0.1"||uri.Port!=_localPort||!uri.AbsolutePath.StartsWith("/api/tree/v1/",StringComparison.Ordinal)||
                Uri.UnescapeDataString(uri.AbsolutePath).StartsWith("/api/tree/v1/lotus/poetic",StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException("invalid_tree_route");
            using var timeout=CancellationTokenSource.CreateLinkedTokenSource(ct);
            int ms=request.TryGetProperty("timeout",out var t)&&t.TryGetInt32(out int n)?Math.Clamp(n,1000,120000):10000;
            timeout.CancelAfter(ms);
            using var msg=new HttpRequestMessage(new HttpMethod(method),uri);
            msg.Headers.Add("X-SixStars-Token",_secret);
            if(method=="POST"&&request.TryGetProperty("body",out var body))
                msg.Content=new StringContent(body.GetRawText(),Encoding.UTF8,"application/json");
            using var response=await _local.SendAsync(msg,timeout.Token);
            using var doc=JsonDocument.Parse(await response.Content.ReadAsByteArrayAsync(timeout.Token));
            await Write(output,gate,new{type="treeResult",id,httpOk=response.IsSuccessStatusCode,result=doc.RootElement},ct);
        }
        catch(Exception) when(!ct.IsCancellationRequested)
        {await Write(output,gate,new{type="treeResult",id,result=new{ok=false,error="tree_service_unavailable"}},ct);}
    }
    public async ValueTask DisposeAsync()
    {
        await _stop.CancelAsync();
        if(_rotation!=null)try{await _rotation;}catch(OperationCanceledException){}
        if(_mdns!=null)await _mdns.DisposeAsync();
        await StopListeners();
        _local.Dispose();_sessions.Dispose();_stop.Dispose();
    }
}
