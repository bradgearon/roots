// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Net.WebSockets;
using Wds.Roots.Api.Surface;

// One reader resolves request promises. Serialize only the transmission of
// frames, not the time between request and reply.
internal sealed class SurfaceTranslationSocket(string tokenPath,CancellationToken stopping) : IAsyncDisposable
{
    private readonly SemaphoreSlim connectGate=new(1,1);
    private Connection? current;
    private long nextId;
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
    private async Task<Connection> ConnectAsync(CancellationToken ct)
    {
        await connectGate.WaitAsync(ct);
        try{
            if(current?.Ready==true)return current;
            if(current!=null){await current.DisposeAsync();current=null;}
            var socket=new ClientWebSocket();
            try{
                string secret=(await File.ReadAllTextAsync(tokenPath,ct)).Trim();
                if(secret.Length!=64||!secret.All(Uri.IsHexDigit))throw new InvalidDataException("Invalid local token.");
                socket.Options.Proxy=null;socket.Options.SetRequestHeader("X-SixStars-Token",secret);
                await socket.ConnectAsync(new Uri("ws://127.0.0.1:8224/api/surface/v2/text"),ct);
                return current=new Connection(socket,stopping);
            }catch{socket.Dispose();throw;}
        }finally{connectGate.Release();}
    }
    public async Task<SurfaceTextPacket> RequestAsync(SurfaceTextPacket element,string? source,CancellationToken ct)
    {
        var connection=await ConnectAsync(ct);
        var request=element with{Element=checked((ulong)Interlocked.Increment(ref nextId))};
        return await connection.RequestAsync(request,source,ct);
    }
    public async ValueTask DisposeAsync()
    {
        if(current!=null)await current.DisposeAsync();
        connectGate.Dispose();
    }
}
