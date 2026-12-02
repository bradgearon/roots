// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Collections.Concurrent;
using System.Net.WebSockets;

namespace Wds.Roots.Api.Surface;

// Persistent, independent loopback lane with correlated asynchronous promises.
public sealed class SurfaceVoiceReadingSocket(string secret,CancellationToken stopping) : IAsyncDisposable
{
    private readonly SemaphoreSlim connectGate=new(1,1);
    private Connection? current;
    private long nextId,retryAfter;
    private int disposed;
    private sealed class Connection : IAsyncDisposable
    {
        private readonly ClientWebSocket socket;
        private readonly CancellationTokenSource stop;
        private readonly CancellationToken token;
        private readonly SemaphoreSlim sendGate=new(1,1);
        private readonly ConcurrentDictionary<ulong,TaskCompletionSource<VoiceReading>> pending=new();
        private readonly Task reader;
        public bool Ready=>!token.IsCancellationRequested&&socket.State==WebSocketState.Open;
        public Connection(ClientWebSocket socket,CancellationToken stopping){
            this.socket=socket;stop=CancellationTokenSource.CreateLinkedTokenSource(stopping);
            token=stop.Token;reader=ReadAsync();
        }
        private void Fail(Exception error){
            try{stop.Cancel();socket.Abort();}catch(ObjectDisposedException){}
            foreach(var p in pending)if(pending.TryRemove(p.Key,out var source))source.TrySetException(error);
        }
        private async Task ReadAsync(){
            try{
                while(!token.IsCancellationRequested){
                    var frame=await SurfaceWire.ReceiveAsync(socket,token);
                    if(frame==null)break;
                    var (id,result)=SurfaceVoiceReadingWire.ReadReply(frame);
                    if(pending.TryRemove(id,out var source))source.TrySetResult(result);
                }
                Fail(new IOException("Neural reading socket closed."));
            }catch(Exception ex){Fail(ex);}
        }
        public async Task<VoiceReading> RequestAsync(ulong id,byte[] pcm,CancellationToken ct){
            var frame=SurfaceVoiceReadingWire.Request(id,pcm);
            var promise=new TaskCompletionSource<VoiceReading>(TaskCreationOptions.RunContinuationsAsynchronously);
            if(!pending.TryAdd(id,promise))throw new InvalidOperationException("Duplicate neural reading request.");
            try{
                if(!Ready)throw new IOException("Neural reading socket unavailable.");
                await sendGate.WaitAsync(ct);
                try{
                    using var limit=CancellationTokenSource.CreateLinkedTokenSource(token);
                    limit.CancelAfter(TimeSpan.FromSeconds(3));
                    await SurfaceWire.SendAsync(socket,frame,limit.Token);
                }catch(Exception ex){Fail(ex);throw;}
                finally{sendGate.Release();}
                return await promise.Task.WaitAsync(ct);
            }finally{
                Array.Clear(frame);pending.TryRemove(id,out _);
                if(promise.Task.IsFaulted)_=promise.Task.Exception;
            }
        }
        public async ValueTask DisposeAsync(){
            Fail(new IOException("Neural reading connection retired."));
            try{await reader;}catch{}
            socket.Dispose();stop.Dispose();
        }
    }
    private async Task<Connection> ConnectAsync(CancellationToken ct){
        await connectGate.WaitAsync(ct);
        try{
            ObjectDisposedException.ThrowIf(Volatile.Read(ref disposed)!=0,this);
            if(current?.Ready==true)return current;
            if(current!=null){await current.DisposeAsync();current=null;retryAfter=Math.Max(retryAfter,Environment.TickCount64+1000);}
            if(Environment.TickCount64<retryAfter)throw new IOException("Neural reading reconnect cooldown.");
            var socket=new ClientWebSocket();
            try{
                using var limit=CancellationTokenSource.CreateLinkedTokenSource(ct,stopping);
                limit.CancelAfter(TimeSpan.FromSeconds(3));
                socket.Options.Proxy=null;socket.Options.SetRequestHeader("X-SixStars-Token",secret);
                await socket.ConnectAsync(new Uri("ws://127.0.0.1:8224/api/surface/v1/neural"),limit.Token);
                retryAfter=0;return current=new Connection(socket,stopping);
            }catch{socket.Dispose();retryAfter=Environment.TickCount64+3000;throw;}
        }finally{connectGate.Release();}
    }
    public async Task WarmAsync(CancellationToken ct){
        try{await ConnectAsync(ct);}
        catch(Exception ex) when(!ct.IsCancellationRequested){
            Console.Error.WriteLine("Voice neural reading socket unavailable ("+ex.GetType().Name+"); normal interpretation continues.");
        }
    }
    public async Task<VoiceReading> RequestAsync(byte[] pcm,CancellationToken ct){
        var connection=await ConnectAsync(ct);
        return await connection.RequestAsync(checked((ulong)Interlocked.Increment(ref nextId)),pcm,ct);
    }
    public async ValueTask DisposeAsync(){
        if(Interlocked.Exchange(ref disposed,1)!=0)return;
        await connectGate.WaitAsync();
        try{if(current!=null)await current.DisposeAsync();current=null;}
        finally{connectGate.Release();}
    }
}
