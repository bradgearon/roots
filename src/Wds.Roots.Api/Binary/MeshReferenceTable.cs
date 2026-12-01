// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.Text;

namespace Wds.Roots.Api.Binary;

// A scheme identifies an identity namespace, not a locator or an authorization.
// Same bytes under different schemes are NOT equivalent. Alias links require
// independent verified enrollment; the dictionary never infers them.
public static class MeshIdentitySchemes
{
    public const ushort TlsCertificateSha256=1, RepSpkiSha256=2, Libp2pPeerId=3, DidUtf8=4, IrohPublicKey=5;
    static readonly UTF8Encoding Utf8=new(false,true);
    public static bool Valid(ushort scheme,ReadOnlySpan<byte> bytes)
    {
        if(scheme is TlsCertificateSha256 or RepSpkiSha256 or IrohPublicKey)return bytes.Length==32;
        if(scheme==Libp2pPeerId)return bytes.Length is >=1 and <=128; // transport verifies multihash
        if(scheme!=DidUtf8||bytes.Length is <5 or >512||!bytes.StartsWith("did:"u8))return false;
        try
        {
            _=Utf8.GetCharCount(bytes);
            foreach(byte b in bytes)if(b<=32||b==127)return false;
            return true; // opaque DID bytes; controller proof and method validation are separate
        }
        catch(DecoderFallbackException){return false;}
    }
}
public sealed record MeshIdentity(ushort Scheme,ReadOnlyMemory<byte> Bytes);
public readonly ref struct MeshIdentityView(ushort scheme,ReadOnlySpan<byte> bytes)
{
    public ushort Scheme {get;}=scheme;
    public ReadOnlySpan<byte> Bytes {get;}=bytes;
}

// Wire indexes are one-based and scoped to the exact dictionary id/revision.
// The sorted snapshot is immutable and does not expose local database indexes.
// Store the original bytes and a small offset index; no per-entry object graph.
public sealed class MeshReferenceTable
{
    public const int MaxIdentities=65536;
    const int PrefixSize=28;
    readonly ReadOnlyMemory<byte> frame;
    readonly int[] offsets;
    public ReadOnlyMemory<byte> Digest {get;}
    public Guid DictionaryId {get;}
    public ulong Revision {get;}
    public int Count=>offsets.Length;
    MeshReferenceTable(ReadOnlyMemory<byte> frame,int[] offsets,Guid id,ulong revision)
    {this.frame=frame;this.offsets=offsets;DictionaryId=id;Revision=revision;Digest=System.Security.Cryptography.SHA256.HashData(frame.Span);}
    static int Compare(ushort a,ReadOnlySpan<byte> x,ushort b,ReadOnlySpan<byte> y)=>
        a!=b?a.CompareTo(b):x.SequenceCompareTo(y);
    public static byte[] Encode(Guid id,ulong revision,IReadOnlyList<MeshIdentity> sorted)
    {
        if(id==Guid.Empty||revision==0||sorted.Count>MaxIdentities)throw new ArgumentException("Invalid dictionary.");
        int size=PrefixSize;
        MeshIdentity? previous=null;
        foreach(var entry in sorted)
        {
            if(!MeshIdentitySchemes.Valid(entry.Scheme,entry.Bytes.Span)||
                previous!=null&&Compare(previous.Scheme,previous.Bytes.Span,entry.Scheme,entry.Bytes.Span)>=0)
                throw new ArgumentException("Dictionary must be sorted and unique.");
            size=checked(size+4+entry.Bytes.Length);previous=entry;
        }
        var bytes=RootsBinaryFrame.Allocate(RootsBinaryFrame.MeshDictionary,size);
        var core=bytes.AsSpan(RootsBinaryFrame.HeaderSize);
        id.TryWriteBytes(core,true,out _);
        BinaryPrimitives.WriteUInt64LittleEndian(core[16..],revision);
        BinaryPrimitives.WriteUInt32LittleEndian(core[24..],(uint)sorted.Count);
        int offset=PrefixSize;
        foreach(var e in sorted)
        {
            BinaryPrimitives.WriteUInt16LittleEndian(core[offset..],e.Scheme);
            BinaryPrimitives.WriteUInt16LittleEndian(core[(offset+2)..],(ushort)e.Bytes.Length);
            e.Bytes.Span.CopyTo(core[(offset+4)..]);offset+=4+e.Bytes.Length;
        }
        return bytes;
    }
    // Caller transfers immutable ownership of frame for the table's lifetime.
    public static MeshReferenceTable Open(ReadOnlyMemory<byte> frame)
    {
        var core=RootsBinaryFrame.Read(frame.Span,RootsBinaryFrame.MeshDictionary).Core;
        if(core.Length<PrefixSize)throw new InvalidDataException("Dictionary header.");
        Guid id=new(core[..16],true);
        ulong revision=BinaryPrimitives.ReadUInt64LittleEndian(core[16..]);
        uint count=BinaryPrimitives.ReadUInt32LittleEndian(core[24..]);
        if(id==Guid.Empty||revision==0||count>MaxIdentities||count>(uint)((core.Length-PrefixSize)/5))
            throw new InvalidDataException("Dictionary count.");
        var offsets=new int[(int)count];int pos=PrefixSize;
        ushort priorScheme=0;ReadOnlySpan<byte> prior=default;
        for(int i=0;i<offsets.Length;i++)
        {
            if(core.Length-pos<4)throw new InvalidDataException("Truncated identity.");
            ushort scheme=BinaryPrimitives.ReadUInt16LittleEndian(core[pos..]);
            int length=BinaryPrimitives.ReadUInt16LittleEndian(core[(pos+2)..]);
            if(length>core.Length-pos-4)throw new InvalidDataException("Truncated identity bytes.");
            var data=core.Slice(pos+4,length);
            if(!MeshIdentitySchemes.Valid(scheme,data)||(i>0&&Compare(priorScheme,prior,scheme,data)>=0))
                throw new InvalidDataException("Invalid identity or ordering.");
            offsets[i]=RootsBinaryFrame.HeaderSize+pos;
            priorScheme=scheme;prior=data;pos+=4+length;
        }
        if(pos!=core.Length)throw new InvalidDataException("Trailing identity bytes.");
        return new(frame,offsets,id,revision);
    }
    public MeshIdentityView Get(uint index)
    {
        if(index==0||index>(uint)offsets.Length)throw new ArgumentOutOfRangeException(nameof(index));
        var data=frame.Span[offsets[(int)index-1]..];
        return new(BinaryPrimitives.ReadUInt16LittleEndian(data),data.Slice(4,BinaryPrimitives.ReadUInt16LittleEndian(data[2..])));
    }
    public uint Find(ushort scheme,ReadOnlySpan<byte> bytes)
    {
        int lo=0,hi=Count-1;
        while(lo<=hi)
        {
            int mid=lo+(hi-lo)/2;var item=Get((uint)mid+1);
            int comparison=Compare(item.Scheme,item.Bytes,scheme,bytes);
            if(comparison==0)return (uint)mid+1;
            if(comparison<0)lo=mid+1;else hi=mid-1;
        }
        return 0;
    }
    public byte[] EncodePeerSet(ReadOnlySpan<uint> sorted)
    {
        if(sorted.Length>Count)throw new ArgumentException("Invalid peer count.");
        uint previous=0;
        foreach(uint index in sorted)
        {if(index<=previous||index>(uint)Count)throw new ArgumentException("Invalid peer set.");previous=index;}
        var bytes=RootsBinaryFrame.Allocate(RootsBinaryFrame.MeshPeerSet,PrefixSize+4*sorted.Length);
        var core=bytes.AsSpan(RootsBinaryFrame.HeaderSize);
        DictionaryId.TryWriteBytes(core,true,out _);
        BinaryPrimitives.WriteUInt64LittleEndian(core[16..],Revision);
        BinaryPrimitives.WriteUInt32LittleEndian(core[24..],(uint)sorted.Length);
        for(int i=0;i<sorted.Length;i++)BinaryPrimitives.WriteUInt32LittleEndian(core[(PrefixSize+4*i)..],sorted[i]);
        return bytes;
    }
    public MeshPeerSetView OpenPeerSet(ReadOnlySpan<byte> bytes)
    {
        var core=RootsBinaryFrame.Read(bytes,RootsBinaryFrame.MeshPeerSet).Core;
        if(core.Length<PrefixSize||new Guid(core[..16],true)!=DictionaryId||
            BinaryPrimitives.ReadUInt64LittleEndian(core[16..])!=Revision)
            throw new InvalidDataException("Wrong dictionary revision.");
        uint count=BinaryPrimitives.ReadUInt32LittleEndian(core[24..]);
        if(count>(uint)Count||core.Length!=PrefixSize+4L*count)throw new InvalidDataException("Invalid peer set size.");
        uint previous=0;
        for(int i=0;i<(int)count;i++)
        {
            uint index=BinaryPrimitives.ReadUInt32LittleEndian(core[(PrefixSize+4*i)..]);
            if(index<=previous||index>(uint)Count)throw new InvalidDataException("Invalid peer set index.");
            previous=index;
        }
        return new(core[PrefixSize..]);
    }
}
public readonly ref struct MeshPeerSetView
{
    readonly ReadOnlySpan<byte> data;
    public MeshPeerSetView(ReadOnlySpan<byte> data){this.data=data;}
    public int Count=>data.Length/4;
    public uint this[int index]=>index>=0&&index<Count?BinaryPrimitives.ReadUInt32LittleEndian(data[(4*index)..]):
        throw new ArgumentOutOfRangeException(nameof(index));
}
