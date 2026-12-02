// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.Security.Cryptography;

namespace Wds.Roots.Api.Binary;

// Direct, recipient-bound private Mesh announcement. The route generation is
// an opaque invalidation reference, not a locator. It cannot authorize dialing.
public sealed record MeshPresence(string Owner,string Recipient,Guid Epoch,ulong Sequence,
    long IssuedUnixMs,long ExpiresUnixMs,ReadOnlyMemory<byte> RouteGeneration,bool Listening)
{
    public const ushort Type=0x0107;
    public const int CoreSize=176,MaxBytes=20+CoreSize+64+1024;
    public const long LifetimeMs=90_000;
    static bool Hash(string? s)=>s is {Length:64}&&s.All(c=>c is >= '0' and <= '9' or >= 'a' and <= 'f');
    static bool Valid(MeshPresence p)=>Hash(p.Owner)&&Hash(p.Recipient)&&p.Owner!=p.Recipient&&
        p.Epoch!=Guid.Empty&&p.Sequence>0&&p.IssuedUnixMs>=0&&p.ExpiresUnixMs>p.IssuedUnixMs&&
        p.ExpiresUnixMs-p.IssuedUnixMs<=LifetimeMs&&p.RouteGeneration.Length==32&&
        p.RouteGeneration.Span.IndexOfAnyExcept((byte)0)>=0;
    public static byte[] Sign(MeshPresence p,string challenge,ECDsa key)
    {
        if(!Valid(p)||!Hash(challenge))throw new ArgumentException("Invalid presence record.");
        var frame=RootsBinaryFrame.Allocate(Type,CoreSize,RootsBinaryFrame.SignedP256);
        var b=frame.AsSpan(20,CoreSize);
        Convert.FromHexString(p.Owner).CopyTo(b);Convert.FromHexString(p.Recipient).CopyTo(b[32..]);
        Convert.FromHexString(challenge).CopyTo(b[64..]);p.Epoch.TryWriteBytes(b[96..],true,out _);
        BinaryPrimitives.WriteUInt64LittleEndian(b[112..],p.Sequence);
        BinaryPrimitives.WriteInt64LittleEndian(b[120..],p.IssuedUnixMs);
        BinaryPrimitives.WriteInt64LittleEndian(b[128..],p.ExpiresUnixMs);
        p.RouteGeneration.Span.CopyTo(b[136..]);
        BinaryPrimitives.WriteUInt32LittleEndian(b[168..],p.Listening?1u:0u);
        RootsBinaryFrame.Sign(frame,Type,key);return frame;
    }
    public static MeshPresence Verify(ReadOnlyMemory<byte> frame,string owner,string recipient,string challenge,ECDsa key,long now)
    {
        if(frame.Length>MaxBytes||!Hash(owner)||!Hash(recipient)||!Hash(challenge)||
            !RootsBinaryFrame.Verify(frame.Span,Type,key))throw new InvalidDataException("Presence signature.");
        var b=RootsBinaryFrame.Read(frame.Span,Type,RootsBinaryFrame.SignedP256).Core;
        if(b.Length!=CoreSize||!b[..32].SequenceEqual(Convert.FromHexString(owner))||
            !b.Slice(32,32).SequenceEqual(Convert.FromHexString(recipient))||
            !b.Slice(64,32).SequenceEqual(Convert.FromHexString(challenge)))
            throw new InvalidDataException("Presence scope or challenge.");
        uint flags=BinaryPrimitives.ReadUInt32LittleEndian(b[168..]);
        var p=new MeshPresence(owner,recipient,new Guid(b.Slice(96,16),true),
            BinaryPrimitives.ReadUInt64LittleEndian(b[112..]),BinaryPrimitives.ReadInt64LittleEndian(b[120..]),
            BinaryPrimitives.ReadInt64LittleEndian(b[128..]),frame.Slice(20+136,32),flags==1);
        if(!Valid(p)||flags>1||BinaryPrimitives.ReadUInt32LittleEndian(b[172..])!=0||
            p.ExpiresUnixMs<=now||(p.IssuedUnixMs>now&&p.IssuedUnixMs-now>5000))
            throw new InvalidDataException("Presence expiry or flags.");
        return p;
    }
}
