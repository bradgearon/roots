// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Net.WebSockets;
using System.Net.Http.Json;
using Wds.Roots.Api.Translation;
using Wds.Roots.Api.Surface;

// One reader resolves request promises. Serialize only the transmission of
// frames, not the time between request and reply.
internal sealed class SurfaceTranslationSocket(string tokenPath,CancellationToken stopping) : IAsyncDisposable
{
    private readonly SemaphoreSlim connectGate=new(1,1);
    private Connection? current;
    private long nextId,socketRetryAt,lastHttpError;
    private readonly HttpClient fallback=new(new SocketsHttpHandler{
        UseProxy=false,AllowAutoRedirect=false,MaxConnectionsPerServer=4,ConnectTimeout=TimeSpan.FromSeconds(3)
    }){BaseAddress=new Uri("http://127.0.0.1:8224/"),Timeout=Timeout.InfiniteTimeSpan};
    private static string FailureKind(Exception ex)=>ex switch{
        WebSocketException ws=>$"{ws.GetType().Name}/{ws.WebSocketErrorCode}",
        HttpRequestException http=>$"{http.GetType().Name}/{(int?)http.StatusCode}",
        _=>ex.GetType().Name
    };
    private void UseFallback(Exception ex,string stage){
        long now=Environment.TickCount64;
        long prior=Interlocked.Exchange(ref socketRetryAt,now+30000);
        if(prior<=now)
            Console.Error.WriteLine($"Surface: translation socket {stage} failed ({FailureKind(ex)}); using parallel HTTP compatibility path for 30 seconds.");
    }
    private async Task<string> ReadToken(CancellationToken ct){
        string secret=(await File.ReadAllTextAsync(tokenPath,ct)).Trim();
        if(secret.Length!=64||!secret.All(Uri.IsHexDigit))throw new InvalidDataException("Invalid local token.");
        return secret;
    }
    private sealed class Connection : IAsyncDisposable
    {
        private readonly ClientWebSocket socket;
        private readonly CancellationTokenSource stop;
        private readonly CancellationToken token;
        private readonly SemaphoreSlim sendGate=new(1,1);
        private readonly SurfaceReplyPromises promises=new();
        private readonly Task reader;
        public bool Ready=>!token.IsCancellationRequested&&socket.State==WebSocketState.Open;
        public Connection(ClientWebSocket socket,CancellationToken stopping)
        {
            this.socket=socket;stop=CancellationTokenSource.CreateLinkedTokenSource(stopping);token=stop.Token;
            reader=ReadAsync();
        }
        private void Fail(Exception error)
        {
            try{stop.Cancel();socket.Abort();}catch(ObjectDisposedException){}
            promises.FailAll(error);
        }
        private async Task ReadAsync()
        {
            try{
                while(!token.IsCancellationRequested){
                    var bytes=await SurfaceWire.ReceiveAsync(socket,token);
                    if(bytes==null)break;
                    var p=SurfaceWire.DecodeText(bytes);
                    if(p.Kind is not (SurfaceWire.Translated or SurfaceWire.Original or SurfaceWire.Retry))
                        throw new InvalidDataException("Unexpected translation reply.");
                    promises.Complete(p);
                }
                Fail(new IOException("Surface translation socket closed."));
            }catch(Exception ex){Fail(ex);}
        }
        private async Task SendAsync(byte[] bytes,CancellationToken ct)
        {
            await sendGate.WaitAsync(ct);
            try{
                // Once framing begins, interrupt only by closing the
                // connection. Request cancellation has a separate message.
                using var limit=CancellationTokenSource.CreateLinkedTokenSource(token);
                limit.CancelAfter(TimeSpan.FromSeconds(3));
                await SurfaceWire.SendAsync(socket,bytes,limit.Token);
            }catch(Exception ex){Fail(ex);throw;}
            finally{sendGate.Release();}
        }
        public async Task<SurfaceTextPacket> RequestAsync(SurfaceTextPacket p,string? source,CancellationToken ct)
        {
            var bytes=SurfaceScoredWire.Encode(p,source);
            var task=promises.Register(p.Element);
            if(!Ready)Fail(new IOException("Surface translation socket unavailable."));
            bool sent=false;
            try{
                await SendAsync(bytes,ct);sent=true;
                var result=await task.WaitAsync(ct);
                if((result with{Kind=p.Kind,Text=p.Text})!=p)throw new InvalidDataException("Mismatched translation response.");
                return result;
            }finally{
                promises.Remove(p.Element);
                if(task.IsFaulted)_=task.Exception;
                if(sent&&ct.IsCancellationRequested&&Ready){
                    try{using var timeout=new CancellationTokenSource(TimeSpan.FromSeconds(1));await SendAsync(SurfaceScoredWire.Cancel(p.Element),timeout.Token);}catch{}
                }
            }
        }
        public async ValueTask DisposeAsync()
        {
            Fail(new IOException("Surface translation connection retired."));
            try{await reader;}catch{}
            socket.Dispose();stop.Dispose();
            // Old session callers can still unwind through sendGate.
        }
    }
    private async Task<Connection?> ConnectAsync(CancellationToken ct)
    {
        await connectGate.WaitAsync(ct);
        try{
            if(Environment.TickCount64<Interlocked.Read(ref socketRetryAt))return null;
            if(current?.Ready==true)return current;
            if(current!=null){await current.DisposeAsync();current=null;}
            var socket=new ClientWebSocket();
            try{
                using var limit=CancellationTokenSource.CreateLinkedTokenSource(ct);
                limit.CancelAfter(TimeSpan.FromSeconds(3));
                string secret=await ReadToken(limit.Token);
                socket.Options.Proxy=null;socket.Options.SetRequestHeader("X-SixStars-Token",secret);
                socket.Options.CollectHttpResponseDetails=true;
                await socket.ConnectAsync(new Uri("ws://127.0.0.1:8224/api/surface/v2/text"),limit.Token);
                Console.Error.WriteLine("Surface: translation socket v2 connected; correlated parallel requests enabled.");
                return current=new Connection(socket,stopping);
            }catch(Exception ex) when(!ct.IsCancellationRequested){
                // An older running host can return 404, or a busy/new host
                // can refuse the upgrade. Do not fail all visible labels.
                var status=(int)socket.HttpStatusCode;
                socket.Dispose();
                if(status!=0)Console.Error.WriteLine($"Surface: translation socket upgrade HTTP {status}.");
                UseFallback(ex,"upgrade");
                return null;
            }catch{socket.Dispose();throw;}
        }finally{connectGate.Release();}
    }
    public async Task<SurfaceTextPacket> RequestAsync(SurfaceTextPacket element,string? source,CancellationToken ct)
    {
        var request=element with{Element=checked((ulong)Interlocked.Increment(ref nextId))};
        var connection=await ConnectAsync(ct);
        if(connection!=null){
            try{
                var result=await connection.RequestAsync(request,source,ct);
                if(result.Kind!=SurfaceWire.Retry)return result;
                // A valid retry reply means the host received the request;
                // retain the socket for other work and try the known-good
                // HTTP route once. Never loop between transports.
                Console.Error.WriteLine("Surface: translation socket returned retry; trying HTTP.");
            }catch(Exception ex) when(!ct.IsCancellationRequested){
                UseFallback(ex,"request");
            }
        }
        ct.ThrowIfCancellationRequested();
        try{
            string secret=await ReadToken(ct);
            using var message=new HttpRequestMessage(HttpMethod.Post,"api/translation/v1/translate"){
                Content=JsonContent.Create(new TranslationRequest{
                    Text=request.Text,SourceLang=source,TargetLang=request.Language,MaxTokens=512
                })
            };
            message.Headers.Add("X-SixStars-Token",secret);
            using var response=await fallback.SendAsync(message,HttpCompletionOption.ResponseHeadersRead,ct);
            response.EnsureSuccessStatusCode();
            var value=await response.Content.ReadFromJsonAsync<TranslationResponse>(cancellationToken:ct);
            if(value==null||string.IsNullOrWhiteSpace(value.Translation))throw new InvalidDataException("Empty translation.");
            string translated=value.Translation.Trim();
            var result=string.Equals(translated,request.Text,StringComparison.Ordinal)
                ?request with{Kind=SurfaceWire.Original,Text=""}:request with{Kind=SurfaceWire.Translated,Text=translated};
            _=SurfaceWire.EncodeText(result);
            return result;
        }catch(Exception ex) when(!ct.IsCancellationRequested){
            long now=Environment.TickCount64, prior=Interlocked.Read(ref lastHttpError);
            if((prior==0||now-prior>=5000)&&Interlocked.CompareExchange(ref lastHttpError,now,prior)==prior)
                Console.Error.WriteLine($"Surface: translation HTTP fallback failed ({FailureKind(ex)}). Check local host and PLaMo readiness.");
            throw;
        }
    }
    public async ValueTask DisposeAsync()
    {
        if(current!=null)await current.DisposeAsync();
        fallback.Dispose();connectGate.Dispose();
    }
}
