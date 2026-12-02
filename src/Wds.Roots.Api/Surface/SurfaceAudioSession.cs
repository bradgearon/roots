// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Net.WebSockets;
using System.Threading.Channels;

namespace Wds.Roots.Api.Surface;

// Renderer-side connection for an explicit routed audio source. Capture and
// output callbacks never await sockets. A route owner must restore original
// routing when Failed becomes true; this class never mutes an application.
public sealed class SurfaceAudioSession : IAsyncDisposable
{
    private readonly ClientWebSocket socket;
    private readonly CancellationTokenSource stop;
    private readonly Channel<SurfaceAudioPacket> outgoing=Channel.CreateBounded<SurfaceAudioPacket>(
        new BoundedChannelOptions(32){SingleReader=true,SingleWriter=false,FullMode=BoundedChannelFullMode.Wait});
    private readonly Task lifetime;
    private readonly object captureGate=new();
    private uint sourceOffset;
    private int failed;
    public SmartSurfaceAudioReader Reader {get;}
    public ulong Epoch {get;}
    public bool Failed=>Volatile.Read(ref failed)!=0;

    private SurfaceAudioSession(ClientWebSocket socket,ulong epoch,int leadMs,CancellationToken ct)
    {
        this.socket=socket;Epoch=epoch;Reader=new SmartSurfaceAudioReader(leadMs);Reader.Begin(epoch);
        stop=CancellationTokenSource.CreateLinkedTokenSource(ct);
        if(!outgoing.Writer.TryWrite(new(SurfaceWire.Reset,epoch,0,0,0,0,0,[])))throw new InvalidOperationException();
        lifetime=Task.Run(RunAsync);
    }
    public static async Task<SurfaceAudioSession> ConnectAsync(string token,ulong epoch,
        int leadMs=160,CancellationToken ct=default,Uri? endpoint=null)
    {
        if(token.Length!=64||!token.All(Uri.IsHexDigit)||epoch==0||leadMs is <0 or >1000)
            throw new ArgumentException("Invalid local audio session.");
        if(endpoint!=null&&(endpoint.Scheme!="ws"||!endpoint.IsLoopback||endpoint.AbsolutePath!="/api/surface/v1/audio"))throw new ArgumentException("Audio endpoint must be the local renderer route.");
        var socket=new ClientWebSocket();
        try{
            socket.Options.Proxy=null;
            socket.Options.SetRequestHeader("X-SixStars-Token",token);
            socket.Options.SetRequestHeader("X-Roots-Surface-Role","renderer");
            await socket.ConnectAsync(endpoint??new Uri("ws://127.0.0.1:8224/api/surface/v1/audio"),ct);
            return new(socket,epoch,leadMs,ct);
        }catch{socket.Dispose();throw;}
    }

    // Called by the route capture callback with complete, normalized PCM16
    // 48 kHz stereo frames. Ownership of bytes is transferred to the session.
    // The route keeps a separate original bypass until readiness and restores
    // that bypass on any false result or Failed indication.
    public bool SubmitOriginal(byte[] pcm)
    {
        if(pcm.Length==0||pcm.Length%4!=0||pcm.Length/4>SurfaceWire.MaxAudioFrames)return false;
        lock(captureGate){
            if(Failed||stop.IsCancellationRequested)return false;
            uint frames=(uint)(pcm.Length/4);
            if(sourceOffset>uint.MaxValue-frames){Fail();return false;}
            var packet=new SurfaceAudioPacket(SurfaceWire.OriginalPcm,Epoch,0,sourceOffset,frames,0,0,pcm);
            if(!Reader.PushOriginal(packet)||!outgoing.Writer.TryWrite(packet)){Fail();return false;}
            sourceOffset+=frames;return true;
        }
    }
    private void Fail(){
        if(Interlocked.Exchange(ref failed,1)==0){
            Reader.Disconnect();outgoing.Writer.TryComplete();stop.Cancel();socket.Abort();
        }
    }
    private async Task SendAsync(CancellationToken ct){
        await foreach(var p in outgoing.Reader.ReadAllAsync(ct)){
            using var deadline=CancellationTokenSource.CreateLinkedTokenSource(ct);
            deadline.CancelAfter(TimeSpan.FromSeconds(2));
            await SurfaceWire.SendAsync(socket,SurfaceWire.EncodeAudio(p),deadline.Token);
        }
    }
    private async Task ReceiveAsync(CancellationToken ct){
        while(!ct.IsCancellationRequested){
            using var bytes=await SurfaceWire.ReceiveOwnedAsync(socket,ct);
            if(bytes==null)break;
            var p=SurfaceWire.DecodeAudio(bytes.Memory.Span);
            if(p.Epoch!=Epoch)continue;
            if(!Reader.Accept(p,Environment.TickCount64))
                throw new InvalidDataException("Audio provider sequence or backlog failed.");
        }
    }
    private async Task RunAsync(){
        var sender=SendAsync(stop.Token);var receiver=ReceiveAsync(stop.Token);
        try{await Task.WhenAny(sender,receiver);}
        finally{
            Fail();
            try{await Task.WhenAll(sender,receiver);}catch(Exception){}
        }
    }
    public async ValueTask DisposeAsync(){
        Fail();
        try{await lifetime;}catch(Exception){}
        socket.Dispose();stop.Dispose();
    }
}
