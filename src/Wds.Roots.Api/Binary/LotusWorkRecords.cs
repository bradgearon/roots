// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.Security.Cryptography;

namespace Wds.Roots.Api.Binary;

// Negotiation/authorization and admission belong to Lotus/Astro, not these
// codecs. All operation payloads are opaque content references, not JSON.
public sealed record LotusWorkKey(ReadOnlyMemory<byte> Scope,Guid Instance,Guid Request,ReadOnlyMemory<byte> Manifest);
public sealed record LotusRequestRecord(LotusWorkKey Key,Guid Session,Guid Idempotency,
    ReadOnlyMemory<byte> Input,ReadOnlyMemory<byte> Profile,long DeadlineUnixMs,uint Capability,uint MaxUnits,uint InputBytes);
public sealed record LotusChunkRecord(LotusWorkKey Key,Guid Lease,uint Chunk,uint Sequence,ulong Fence,
    ReadOnlyMemory<byte> Payload,uint PayloadBytes,ReadOnlyMemory<byte> Profile,bool Terminal);
public sealed record LotusLeaseRecord(LotusWorkKey Key,Guid Lease,ReadOnlyMemory<byte> Dictionary,uint Owner,uint Worker,
    ReadOnlyMemory<byte> Resource,ulong Fence,long ExpiresUnixMs,uint Units,uint Priority);
public sealed record LotusReceiptRecord(LotusWorkKey Key,Guid Lease,ReadOnlyMemory<byte> Dictionary,uint Owner,uint Contributor,
    uint Chunk,ulong Fence,ReadOnlyMemory<byte> Result,long AcceptedUnixMs,uint MeterUnit,ulong Metered);

public static class LotusWorkRecords
{
    public const ushort RequestType=0x0401,ChunkType=0x0402,LeaseType=0x0403,ReceiptType=0x0404;
    public const int RequestSize=216,ChunkSize=200,LeaseSize=208,ReceiptSize=216;
    public const uint MaxPayload=16*1024*1024;
    static bool Digest(ReadOnlyMemory<byte> x)=>x.Length==32&&x.Span.IndexOfAnyExcept((byte)0)>=0;
    static bool Same(LotusWorkKey a,LotusWorkKey b)=>a.Instance==b.Instance&&a.Request==b.Request&&
        a.Scope.Span.SequenceEqual(b.Scope.Span)&&a.Manifest.Span.SequenceEqual(b.Manifest.Span);
    static bool Key(LotusWorkKey k)=>Digest(k.Scope)&&Digest(k.Manifest)&&k.Instance!=Guid.Empty&&k.Request!=Guid.Empty;
    static void Put(Span<byte> b,LotusWorkKey k)
    {
        if(!Key(k))throw new ArgumentException("Invalid Lotus work identity.");
        k.Scope.Span.CopyTo(b);k.Instance.TryWriteBytes(b[32..],true,out _);
        k.Request.TryWriteBytes(b[48..],true,out _);k.Manifest.Span.CopyTo(b[64..]);
    }
    static LotusWorkKey Get(ReadOnlyMemory<byte> b)=>new(b[..32],new Guid(b.Span.Slice(32,16),true),new Guid(b.Span.Slice(48,16),true),b.Slice(64,32));
    static void U32(Span<byte> b,int off,uint n)=>BinaryPrimitives.WriteUInt32LittleEndian(b[off..],n);
    static void U64(Span<byte> b,int off,ulong n)=>BinaryPrimitives.WriteUInt64LittleEndian(b[off..],n);
    static void I64(Span<byte> b,int off,long n)=>BinaryPrimitives.WriteInt64LittleEndian(b[off..],n);
    static uint U32(ReadOnlySpan<byte> b,int off)=>BinaryPrimitives.ReadUInt32LittleEndian(b[off..]);
    static ulong U64(ReadOnlySpan<byte> b,int off)=>BinaryPrimitives.ReadUInt64LittleEndian(b[off..]);
    static long I64(ReadOnlySpan<byte> b,int off)=>BinaryPrimitives.ReadInt64LittleEndian(b[off..]);
    static ReadOnlyMemory<byte> Core(ReadOnlyMemory<byte> frame,ushort type,int size,ushort flags=0)
    {
        if(frame.Length>20+size+1024+(flags!=0?64:0))throw new InvalidDataException("Work record too large.");
        if(RootsBinaryFrame.Read(frame.Span,type,flags).Core.Length!=size)throw new InvalidDataException("Work record size.");
        return frame.Slice(20,size);
    }
    static bool Valid(LotusRequestRecord r)=>Key(r.Key)&&r.Session!=Guid.Empty&&r.Idempotency!=Guid.Empty&&
        Digest(r.Input)&&Digest(r.Profile)&&r.DeadlineUnixMs>0&&r.Capability!=0&&r.MaxUnits>0&&r.InputBytes is >0 and <=MaxPayload;
    static bool Valid(LotusChunkRecord r)=>Key(r.Key)&&r.Lease!=Guid.Empty&&r.Fence>0&&Digest(r.Payload)&&Digest(r.Profile)&&
        r.PayloadBytes<=MaxPayload&&(r.PayloadBytes>0||r.Terminal);
    static bool Valid(LotusLeaseRecord r)=>Key(r.Key)&&r.Lease!=Guid.Empty&&Digest(r.Dictionary)&&
        r.Owner>0&&r.Worker>0&&Digest(r.Resource)&&r.Fence>0&&r.ExpiresUnixMs>0&&r.Units>0&&r.Priority<=65535;
    static bool Valid(LotusReceiptRecord r)=>Key(r.Key)&&r.Lease!=Guid.Empty&&Digest(r.Dictionary)&&
        r.Owner>0&&r.Contributor>0&&r.Fence>0&&Digest(r.Result)&&r.AcceptedUnixMs>=0&&r.MeterUnit>0;
    public static byte[] Encode(LotusRequestRecord r)
    {
        if(!Valid(r))throw new ArgumentException("Invalid Lotus request.");
        var frame=RootsBinaryFrame.Allocate(RequestType,RequestSize);var b=frame.AsSpan(20);
        Put(b,r.Key);r.Session.TryWriteBytes(b[96..],true,out _);r.Idempotency.TryWriteBytes(b[112..],true,out _);
        r.Input.Span.CopyTo(b[128..]);r.Profile.Span.CopyTo(b[160..]);I64(b,192,r.DeadlineUnixMs);
        U32(b,200,r.Capability);U32(b,204,r.MaxUnits);U32(b,208,r.InputBytes);return frame;
    }
    public static LotusRequestRecord ReadRequest(ReadOnlyMemory<byte> frame)
    {
        var b=Core(frame,RequestType,RequestSize);var s=b.Span;
        var r=new LotusRequestRecord(Get(b),new Guid(s.Slice(96,16),true),new Guid(s.Slice(112,16),true),
            b.Slice(128,32),b.Slice(160,32),I64(s,192),U32(s,200),U32(s,204),U32(s,208));
        if(U32(s,212)!=0||!Valid(r))throw new InvalidDataException("Invalid Lotus request.");
        return r;
    }
    public static byte[] Encode(LotusChunkRecord r)
    {
        if(!Valid(r))throw new ArgumentException("Invalid Lotus chunk.");
        var frame=RootsBinaryFrame.Allocate(ChunkType,ChunkSize);var b=frame.AsSpan(20);
        Put(b,r.Key);r.Lease.TryWriteBytes(b[96..],true,out _);U32(b,112,r.Chunk);U32(b,116,r.Sequence);U64(b,120,r.Fence);
        r.Payload.Span.CopyTo(b[128..]);U32(b,160,r.PayloadBytes);U32(b,164,r.Terminal?1u:0u);
        r.Profile.Span.CopyTo(b[168..]);return frame;
    }
    public static LotusChunkRecord ReadChunk(ReadOnlyMemory<byte> frame)
    {
        var b=Core(frame,ChunkType,ChunkSize);var s=b.Span;
        uint flags=U32(s,164);
        var r=new LotusChunkRecord(Get(b),new Guid(s.Slice(96,16),true),U32(s,112),U32(s,116),U64(s,120),
            b.Slice(128,32),U32(s,160),b.Slice(168,32),flags==1);
        if(flags>1||!Valid(r))throw new InvalidDataException("Invalid Lotus chunk.");
        return r;
    }
    public static bool VerifyPayload(LotusChunkRecord r,ReadOnlySpan<byte> payload)=>
        payload.Length==r.PayloadBytes&&CryptographicOperations.FixedTimeEquals(SHA256.HashData(payload),r.Payload.Span);
    public static byte[] Encode(LotusLeaseRecord r,ECDsa key)
    {
        if(!Valid(r))throw new ArgumentException("Invalid Lotus lease.");
        var frame=RootsBinaryFrame.Allocate(LeaseType,LeaseSize,RootsBinaryFrame.SignedP256);var b=frame.AsSpan(20,LeaseSize);
        Put(b,r.Key);r.Lease.TryWriteBytes(b[96..],true,out _);r.Dictionary.Span.CopyTo(b[112..]);
        U32(b,144,r.Owner);U32(b,148,r.Worker);r.Resource.Span.CopyTo(b[152..]);U64(b,184,r.Fence);
        I64(b,192,r.ExpiresUnixMs);U32(b,200,r.Units);U32(b,204,r.Priority);
        RootsBinaryFrame.Sign(frame,LeaseType,key);return frame;
    }
    static bool Bound(MeshReferenceTable table,ReadOnlyMemory<byte> digest,uint owner,uint other,ushort scheme,ReadOnlySpan<byte> ownerBytes)
    {
        if(!digest.Span.SequenceEqual(table.Digest.Span)||owner==0||owner>(uint)table.Count||other==0||other>(uint)table.Count)return false;
        var refOwner=table.Get(owner);return refOwner.Scheme==scheme&&refOwner.Bytes.SequenceEqual(ownerBytes);
    }
    public static LotusLeaseRecord VerifyLease(ReadOnlyMemory<byte> frame,MeshReferenceTable table,ushort scheme,
        ReadOnlySpan<byte> ownerIdentity,ECDsa key,LotusWorkKey expected,long now)
    {
        if(!RootsBinaryFrame.Verify(frame.Span,LeaseType,key))throw new InvalidDataException("Invalid lease signature.");
        var b=Core(frame,LeaseType,LeaseSize,RootsBinaryFrame.SignedP256);var s=b.Span;
        var r=new LotusLeaseRecord(Get(b),new Guid(s.Slice(96,16),true),b.Slice(112,32),U32(s,144),U32(s,148),b.Slice(152,32),
            U64(s,184),I64(s,192),U32(s,200),U32(s,204));
        if(!Valid(r)||!Same(r.Key,expected)||r.ExpiresUnixMs<=now||!Bound(table,r.Dictionary,r.Owner,r.Worker,scheme,ownerIdentity))
            throw new InvalidDataException("Invalid lease scope/owner/expiry.");
        return r;
    }
    public static byte[] Encode(LotusReceiptRecord r,ECDsa key)
    {
        if(!Valid(r))throw new ArgumentException("Invalid Lotus contribution receipt.");
        var frame=RootsBinaryFrame.Allocate(ReceiptType,ReceiptSize,RootsBinaryFrame.SignedP256);var b=frame.AsSpan(20,ReceiptSize);
        Put(b,r.Key);r.Lease.TryWriteBytes(b[96..],true,out _);r.Dictionary.Span.CopyTo(b[112..]);
        U32(b,144,r.Owner);U32(b,148,r.Contributor);U32(b,152,r.Chunk);U64(b,156,r.Fence);
        r.Result.Span.CopyTo(b[164..]);I64(b,196,r.AcceptedUnixMs);U32(b,204,r.MeterUnit);U64(b,208,r.Metered);
        RootsBinaryFrame.Sign(frame,ReceiptType,key);return frame;
    }
    // Untrusted identity extraction used solely to verify a retained record.
    public static LotusWorkKey ReadReceiptKey(ReadOnlyMemory<byte> frame)
    {
        var key=Get(Core(frame,ReceiptType,ReceiptSize,RootsBinaryFrame.SignedP256));
        if(!Key(key))throw new InvalidDataException("Receipt key.");
        return key;
    }
    public static LotusReceiptRecord VerifyReceipt(ReadOnlyMemory<byte> frame,MeshReferenceTable table,ushort scheme,
        ReadOnlySpan<byte> ownerIdentity,ECDsa key,LotusWorkKey expected)
    {
        if(!RootsBinaryFrame.Verify(frame.Span,ReceiptType,key))throw new InvalidDataException("Invalid receipt signature.");
        var b=Core(frame,ReceiptType,ReceiptSize,RootsBinaryFrame.SignedP256);var s=b.Span;
        var r=new LotusReceiptRecord(Get(b),new Guid(s.Slice(96,16),true),b.Slice(112,32),U32(s,144),U32(s,148),
            U32(s,152),U64(s,156),b.Slice(164,32),I64(s,196),U32(s,204),U64(s,208));
        if(!Valid(r)||!Same(r.Key,expected)||!Bound(table,r.Dictionary,r.Owner,r.Contributor,scheme,ownerIdentity))
            throw new InvalidDataException("Invalid receipt scope/owner.");
        return r;
    }
}
