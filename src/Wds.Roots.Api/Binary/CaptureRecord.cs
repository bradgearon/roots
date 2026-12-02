// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.Security.Cryptography;
using Wds.Roots.Api.Surface;

namespace Wds.Roots.Api.Binary;

// Wrap the exact already-encoded Surface text observation only when an
// authorized retention boundary needs it. No PCM, screenshots or background
// capture side effects. The private Tree remains the authoritative store.
public sealed class CaptureRecord
{
    public const ushort Type=0x0501;
    public const int Prefix=96;
    readonly ReadOnlyMemory<byte> frame;
    public Guid Source {get;}
    public Guid Epoch {get;}
    public long ObservedUnixMs {get;}
    public long MonotonicUs {get;}
    public ReadOnlyMemory<byte> Payload {get;}
    public ReadOnlyMemory<byte> Bytes=>frame;
    CaptureRecord(ReadOnlyMemory<byte> frame,Guid source,Guid epoch,long observed,long monotonic,ReadOnlyMemory<byte> payload)
    {this.frame=frame;Source=source;Epoch=epoch;ObservedUnixMs=observed;MonotonicUs=monotonic;Payload=payload;}
    public static byte[] Encode(Guid source,Guid epoch,long observed,long monotonic,ReadOnlySpan<byte> existingPacket)
    {
        if(source==Guid.Empty||epoch==Guid.Empty||observed<0||monotonic<0||existingPacket.Length>SurfaceWire.MaxMessage)
            throw new ArgumentException("Invalid capture record.");
        if(SurfaceWire.DecodeText(existingPacket).Kind!=SurfaceWire.Observe)throw new InvalidDataException("Only text observations may be retained.");
        var frame=RootsBinaryFrame.Allocate(Type,Prefix+existingPacket.Length);var b=frame.AsSpan(20);
        source.TryWriteBytes(b,true,out _);epoch.TryWriteBytes(b[16..],true,out _);
        BinaryPrimitives.WriteInt64LittleEndian(b[32..],observed);BinaryPrimitives.WriteInt64LittleEndian(b[40..],monotonic);
        BinaryPrimitives.WriteUInt32LittleEndian(b[48..],(uint)existingPacket.Length);
        SHA256.HashData(existingPacket,b.Slice(64,32));existingPacket.CopyTo(b[Prefix..]);return frame;
    }
    public static CaptureRecord Open(ReadOnlyMemory<byte> frame)
    {
        if(frame.Length>20+Prefix+SurfaceWire.MaxMessage+1024)throw new InvalidDataException("Capture frame too large.");
        var b=RootsBinaryFrame.Read(frame.Span,Type).Core;
        if(b.Length<Prefix)throw new InvalidDataException("Capture header.");
        Guid source=new(b[..16],true),epoch=new(b.Slice(16,16),true);
        long observed=BinaryPrimitives.ReadInt64LittleEndian(b[32..]),monotonic=BinaryPrimitives.ReadInt64LittleEndian(b[40..]);
        uint n=BinaryPrimitives.ReadUInt32LittleEndian(b[48..]);
        if(source==Guid.Empty||epoch==Guid.Empty||observed<0||monotonic<0||n>SurfaceWire.MaxMessage||
            b.Length!=Prefix+(long)n||b.Slice(52,12).IndexOfAnyExcept((byte)0)>=0||
            !CryptographicOperations.FixedTimeEquals(b.Slice(64,32),SHA256.HashData(b[Prefix..])))
            throw new InvalidDataException("Invalid capture record.");
        if(SurfaceWire.DecodeText(b[Prefix..]).Kind!=SurfaceWire.Observe)throw new InvalidDataException("Invalid observation kind.");
        return new(frame,source,epoch,observed,monotonic,frame.Slice(20+Prefix,(int)n));
    }
}
