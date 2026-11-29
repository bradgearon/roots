// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Text;
namespace Wds.Roots.Api.Surface;

// V2 wraps the unchanged RST1 packet. Element is a request correlation ID,
// not a screen object ID. Null source selects automatic source detection.
public static class SurfaceScoredWire
{
    public static byte[] Encode(SurfaceTextPacket packet,string? source)
    {
        if(packet.Kind!=SurfaceWire.Observe||source!=null&&(!SurfaceWire.LanguageValid(source)||source=="und"))
            throw new InvalidDataException("Invalid scored request.");
        var body=SurfaceWire.EncodeText(packet);int n=source?.Length??0;
        byte[] result=new byte[5+n+body.Length];"RSQ2"u8.CopyTo(result);result[4]=(byte)n;
        if(n>0)Encoding.ASCII.GetBytes(source!).CopyTo(result,5);
        body.CopyTo(result,5+n);return result;
    }
    public static (SurfaceTextPacket Packet,string? Source) Decode(ReadOnlySpan<byte> data)
    {
        if(data.Length<5||!data[..4].SequenceEqual("RSQ2"u8)||data[4] is not (0 or 2 or 3)||data.Length<5+data[4])
            throw new InvalidDataException("Invalid scored request header.");
        int n=data[4];string? source=n==0?null:Encoding.ASCII.GetString(data.Slice(5,n));
        if(source!=null&&(!SurfaceWire.LanguageValid(source)||source=="und"))throw new InvalidDataException("Invalid source language.");
        var packet=SurfaceWire.DecodeText(data[(5+n)..]);
        if(packet.Kind!=SurfaceWire.Observe)throw new InvalidDataException("Expected observation.");
        return (packet,source);
    }
    public static byte[] Cancel(ulong id)
    {
        if(id==0)throw new ArgumentException("Invalid correlation ID.");
        byte[] data=new byte[12];"RSC2"u8.CopyTo(data);BinaryPrimitives.WriteUInt64LittleEndian(data.AsSpan(4),id);return data;
    }
    public static bool TryCancel(ReadOnlySpan<byte> data,out ulong id)
    {
        id=0;if(data.Length<4||!data[..4].SequenceEqual("RSC2"u8))return false;
        if(data.Length!=12||(id=BinaryPrimitives.ReadUInt64LittleEndian(data[4..]))==0)
            throw new InvalidDataException("Invalid cancellation.");
        return true;
    }
}

public sealed class SurfaceReplyPromises
{
    private readonly ConcurrentDictionary<ulong,TaskCompletionSource<SurfaceTextPacket>> pending=new();
    public int Count=>pending.Count;
    public Task<SurfaceTextPacket> Register(ulong id)
    {
        var promise=new TaskCompletionSource<SurfaceTextPacket>(TaskCreationOptions.RunContinuationsAsynchronously);
        if(id==0||!pending.TryAdd(id,promise))throw new InvalidOperationException("Duplicate surface correlation ID.");
        return promise.Task;
    }
    public bool Complete(SurfaceTextPacket reply)=>pending.TryRemove(reply.Element,out var promise)&&promise.TrySetResult(reply);
    public void Remove(ulong id){if(pending.TryRemove(id,out var promise))promise.TrySetCanceled();}
    public void FailAll(Exception error)
    {
        foreach(var id in pending.Keys)if(pending.TryRemove(id,out var promise))promise.TrySetException(error);
    }
}
