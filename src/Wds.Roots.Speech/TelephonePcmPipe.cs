// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.IO.Pipes;
using System.Threading.Channels;

namespace Wds.Roots.Speech;

internal sealed class TelephonePcmPipe : IAsyncDisposable
{
    public string Name {get;}="Roots.Telephone."+Guid.NewGuid().ToString("N");
    readonly NamedPipeServerStream pipe;
    readonly object gate=new();
    readonly Channel<byte[]> incoming=Channel.CreateBounded<byte[]>(new BoundedChannelOptions(1000){
        SingleWriter=true,SingleReader=false,FullMode=BoundedChannelFullMode.Wait});
    readonly TaskCompletionSource<int> ready=new(TaskCreationOptions.RunContinuationsAsynchronously);
    TaskCompletionSource<uint>? ack;
    uint marker;
    bool listening;
    int chunkSamples;
    public TelephonePcmPipe()=>pipe=new(Name,PipeDirection.InOut,1,PipeTransmissionMode.Byte,
        PipeOptions.Asynchronous|PipeOptions.CurrentUserOnly,16384,16384);
    public Task ConnectAsync(CancellationToken ct)=>pipe.WaitForConnectionAsync(ct);
    public Task<int> Ready=>ready.Task;
    public void Listen(bool enabled)
    {
        lock(gate){listening=false;while(incoming.Reader.TryRead(out var old))Array.Clear(old);listening=enabled;}
    }
    public ValueTask<byte[]> ReadAudioAsync(CancellationToken ct)=>incoming.Reader.ReadAsync(ct);
    public async Task ReadLoopAsync(CancellationToken ct)
    {
        var header=new byte[8];
        try
        {
            while(true)
            {
                await pipe.ReadExactlyAsync(header,ct);
                uint kind=BinaryPrimitives.ReadUInt32LittleEndian(header),length=BinaryPrimitives.ReadUInt32LittleEndian(header.AsSpan(4));
                if(length==0||length>1280)throw new InvalidDataException("Telephone PCM frame size.");
                byte[] bytes=new byte[(int)length];await pipe.ReadExactlyAsync(bytes,ct);
                lock(gate)
                {
                    if(kind==1&&length==4&&chunkSamples==0)
                    {
                        uint n=BinaryPrimitives.ReadUInt32LittleEndian(bytes);
                        if(n is <40 or >640)throw new InvalidDataException("Telephone PCM chunk geometry.");
                        chunkSamples=(int)n;ready.TrySetResult(chunkSamples);
                    }
                    else if(kind==2&&chunkSamples>0&&length%2==0&&length<=chunkSamples*2)
                    {
                        if(listening)
                        {
                            if(!incoming.Writer.TryWrite(bytes))throw new IOException("Telephone receive queue overflow; no stale utterance replay.");
                        }
                        else Array.Clear(bytes);
                    }
                    else if(kind==5&&length==4&&ack!=null&&BinaryPrimitives.ReadUInt32LittleEndian(bytes)==marker)
                        ack.TrySetResult(marker);
                    else throw new InvalidDataException("Unexpected telephone PCM frame.");
                }
            }
        }
        finally
        {
            ready.TrySetException(new IOException("Telephone transport ended."));
            lock(gate){ack?.TrySetException(new IOException("Telephone transport ended."));incoming.Writer.TryComplete();}
        }
    }
    async Task WriteAsync(uint kind,byte[] bytes,CancellationToken ct)
    {
        byte[] frame=new byte[8+bytes.Length];
        BinaryPrimitives.WriteUInt32LittleEndian(frame,kind);
        BinaryPrimitives.WriteUInt32LittleEndian(frame.AsSpan(4),checked((uint)bytes.Length));
        bytes.CopyTo(frame,8);await pipe.WriteAsync(frame,ct);
    }
    public async Task SpeakAsync(byte[] pcm,CancellationToken ct)
    {
        if(chunkSamples==0||pcm.Length==0||pcm.Length%2!=0||pcm.Length>8000*2*30)
            throw new ArgumentException("Invalid telephone speech PCM.");
        Listen(false);
        TaskCompletionSource<uint> complete;
        uint sequence;
        lock(gate){if(ack!=null)throw new InvalidOperationException("Overlapping utterance.");sequence=++marker;ack=complete=new(TaskCreationOptions.RunContinuationsAsynchronously);}
        try
        {
            int size=chunkSamples*2;
            for(int i=0;i<pcm.Length;i+=size)
            {
                var packet=new byte[size];Array.Copy(pcm,i,packet,0,Math.Min(size,pcm.Length-i));
                await WriteAsync(3,packet,ct);
            }
            byte[] id=new byte[4];BinaryPrimitives.WriteUInt32LittleEndian(id,sequence);
            await WriteAsync(4,id,ct);await complete.Task.WaitAsync(TimeSpan.FromSeconds(40),ct);
        }
        finally{lock(gate)ack=null;}
    }
    public ValueTask DisposeAsync()=>pipe.DisposeAsync();
}
