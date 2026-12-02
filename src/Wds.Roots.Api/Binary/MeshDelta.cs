// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.Security.Cryptography;

namespace Wds.Roots.Api.Binary;

public enum MeshDeltaKind:ushort { AxonAdded=1,AxonRemoved=2,Present=3,Absent=4,Moved=5 }
public sealed record MeshDeltaEntry(uint Peer,MeshDeltaKind Kind,ReadOnlyMemory<byte> Reference);

// Signed, scope-bound delta. Dictionary meaning is pinned by exact bytes,
// not merely a local table index. A route reference is opaque, never an IP.
// Neither discovery nor a valid signature grants connectivity or computation.
public sealed class MeshDelta
{
    public const ushort Type=0x0105;
    public const int Prefix=136,RowSize=40,MaxRows=1024;
    readonly ReadOnlyMemory<byte> frame;
    public Guid Epoch {get;}
    public ulong Sequence {get;}
    public long ObservedUnixMs {get;}
    public long ExpiresUnixMs {get;}
    public uint Owner {get;}
    public bool Snapshot {get;}
    public int Count {get;}
    MeshDelta(ReadOnlyMemory<byte> frame,Guid epoch,ulong sequence,long observed,long expires,uint owner,bool snapshot,int count)
    {this.frame=frame;Epoch=epoch;Sequence=sequence;ObservedUnixMs=observed;ExpiresUnixMs=expires;Owner=owner;Snapshot=snapshot;Count=count;}
    public ReadOnlyMemory<byte> Bytes=>frame;
    public ReadOnlyMemory<byte> DictionaryDigest=>frame.Slice(20+24,32);
    public ReadOnlyMemory<byte> Scope=>frame.Slice(20+56,32);
    public MeshDeltaEntry Entry(int i)
    {
        if(i<0||i>=Count)throw new ArgumentOutOfRangeException(nameof(i));
        var row=frame.Slice(20+Prefix+i*RowSize,RowSize);
        return new(BinaryPrimitives.ReadUInt32LittleEndian(row.Span),(MeshDeltaKind)BinaryPrimitives.ReadUInt16LittleEndian(row.Span[4..]),row[8..]);
    }
    static int Compare(uint p,MeshDeltaKind k,ReadOnlySpan<byte> r,uint pp,MeshDeltaKind pk,ReadOnlySpan<byte> pr)
    {
        int c=p.CompareTo(pp);if(c!=0)return c;
        c=((ushort)k).CompareTo((ushort)pk);return c!=0?c:r.SequenceCompareTo(pr);
    }
    static bool RowValid(MeshReferenceTable dictionary,uint owner,uint peer,MeshDeltaKind kind,ReadOnlySpan<byte> reference)
    {
        if(peer==0||peer>(uint)dictionary.Count||peer==owner||reference.Length!=32||!Enum.IsDefined(kind))return false;
        bool zero=reference.IndexOfAnyExcept((byte)0)<0;
        return kind is MeshDeltaKind.Present or MeshDeltaKind.Absent?zero:!zero;
    }
    public static byte[] Encode(MeshReferenceTable dictionary,ReadOnlySpan<byte> scope,Guid epoch,ulong sequence,
        long observed,long expires,uint owner,bool snapshot,IReadOnlyList<MeshDeltaEntry> rows,ECDsa key)
    {
        if(scope.Length!=32||scope.IndexOfAnyExcept((byte)0)<0||epoch==Guid.Empty||sequence==0||
            observed<0||expires<=observed||expires-observed>300_000||owner==0||owner>(uint)dictionary.Count||rows.Count>MaxRows)
            throw new ArgumentException("Invalid Mesh delta.");
        if(snapshot&&sequence!=1)throw new ArgumentException("Initial snapshot requires sequence one.");
        var frame=RootsBinaryFrame.Allocate(Type,Prefix+rows.Count*RowSize,RootsBinaryFrame.SignedP256);
        var c=frame.AsSpan(20,Prefix+rows.Count*RowSize);
        dictionary.DictionaryId.TryWriteBytes(c,true,out _);
        BinaryPrimitives.WriteUInt64LittleEndian(c[16..],dictionary.Revision);
        dictionary.Digest.Span.CopyTo(c[24..]);scope.CopyTo(c[56..]);epoch.TryWriteBytes(c[88..],true,out _);
        BinaryPrimitives.WriteUInt64LittleEndian(c[104..],sequence);
        BinaryPrimitives.WriteInt64LittleEndian(c[112..],observed);BinaryPrimitives.WriteInt64LittleEndian(c[120..],expires);
        BinaryPrimitives.WriteUInt32LittleEndian(c[128..],owner);
        BinaryPrimitives.WriteUInt16LittleEndian(c[132..],(ushort)rows.Count);
        BinaryPrimitives.WriteUInt16LittleEndian(c[134..],(ushort)(snapshot?1:0));
        MeshDeltaEntry? previous=null;
        for(int i=0;i<rows.Count;i++)
        {
            var row=rows[i];
            if(previous!=null&&Compare(row.Peer,row.Kind,row.Reference.Span,previous.Peer,previous.Kind,previous.Reference.Span)<=0||!RowValid(dictionary,owner,row.Peer,row.Kind,row.Reference.Span)||
                snapshot&&row.Kind is MeshDeltaKind.AxonRemoved or MeshDeltaKind.Absent)
                throw new ArgumentException("Invalid or unordered Mesh delta rows.");
            var r=c.Slice(Prefix+i*RowSize,RowSize);
            BinaryPrimitives.WriteUInt32LittleEndian(r,row.Peer);BinaryPrimitives.WriteUInt16LittleEndian(r[4..],(ushort)row.Kind);
            row.Reference.Span.CopyTo(r[8..]);previous=row;
        }
        RootsBinaryFrame.Sign(frame,Type,key);return frame;
    }
    // The caller supplies the independently authorized owner identity, key,
    // scope and epoch. Frame memory must remain immutable for the view.
    public static MeshDelta? Verify(ReadOnlyMemory<byte> frame,MeshReferenceTable dictionary,ReadOnlySpan<byte> scope,
        ushort ownerScheme,ReadOnlySpan<byte> ownerIdentity,ECDsa key,Guid authorizedEpoch,long now)
    {
        if(frame.Length>20+Prefix+MaxRows*RowSize+64+1024||scope.Length!=32||
            !RootsBinaryFrame.Verify(frame.Span,Type,key))return null;
        try
        {
            var c=RootsBinaryFrame.Read(frame.Span,Type,RootsBinaryFrame.SignedP256).Core;
            if(c.Length<Prefix||new Guid(c[..16],true)!=dictionary.DictionaryId||
                BinaryPrimitives.ReadUInt64LittleEndian(c[16..])!=dictionary.Revision||
                !c.Slice(24,32).SequenceEqual(dictionary.Digest.Span)||!c.Slice(56,32).SequenceEqual(scope))return null;
            Guid epoch=new(c.Slice(88,16),true);
            ulong seq=BinaryPrimitives.ReadUInt64LittleEndian(c[104..]);
            long observed=BinaryPrimitives.ReadInt64LittleEndian(c[112..]),expires=BinaryPrimitives.ReadInt64LittleEndian(c[120..]);
            uint owner=BinaryPrimitives.ReadUInt32LittleEndian(c[128..]);
            int count=BinaryPrimitives.ReadUInt16LittleEndian(c[132..]),flags=BinaryPrimitives.ReadUInt16LittleEndian(c[134..]);
            if(epoch==Guid.Empty||epoch!=authorizedEpoch||seq==0||observed<0||observed>now+5000||
                expires<=now||expires<=observed||expires-observed>300_000||owner==0||owner>(uint)dictionary.Count||
                count>MaxRows||flags>1||flags==1&&seq!=1||c.Length!=Prefix+RowSize*count)return null;
            var identity=dictionary.Get(owner);
            if(identity.Scheme!=ownerScheme||!identity.Bytes.SequenceEqual(ownerIdentity))return null;
            uint previous=0;MeshDeltaKind previousKind=0;ReadOnlySpan<byte> previousRef=default;
            for(int i=0;i<count;i++)
            {
                var r=c.Slice(Prefix+i*RowSize,RowSize);
                uint peer=BinaryPrimitives.ReadUInt32LittleEndian(r);
                var kind=(MeshDeltaKind)BinaryPrimitives.ReadUInt16LittleEndian(r[4..]);
                if(i>0&&Compare(peer,kind,r[8..],previous,previousKind,previousRef)<=0||BinaryPrimitives.ReadUInt16LittleEndian(r[6..])!=0||
                    !RowValid(dictionary,owner,peer,kind,r[8..])||flags==1&&kind is MeshDeltaKind.AxonRemoved or MeshDeltaKind.Absent)return null;
                previous=peer;previousKind=kind;previousRef=r[8..];
            }
            return new(frame,epoch,seq,observed,expires,owner,flags==1,count);
        }
        catch(Exception e) when(e is ArgumentException or InvalidDataException){return null;}
    }
}

// One independently authorized owner/scope/epoch. Missing sequence requires
// a newly authorized resync; no silent rollback to an older snapshot.
public sealed class MeshDeltaCursor(Guid epoch,ReadOnlyMemory<byte> scope,ReadOnlyMemory<byte> dictionaryDigest,uint owner)
{
    readonly object gate=new();
    readonly byte[] boundScope=scope.ToArray(),boundDictionary=dictionaryDigest.ToArray();
    ulong sequence;
    public bool Accept(MeshDelta delta,long now)
    {
        lock(gate)
        {
            if(delta.Epoch!=epoch||delta.Owner!=owner||!delta.Scope.Span.SequenceEqual(boundScope)||
                !delta.DictionaryDigest.Span.SequenceEqual(boundDictionary)||delta.ExpiresUnixMs<=now||sequence==ulong.MaxValue||
                delta.Sequence!=sequence+1||(sequence==0)!=delta.Snapshot)return false;
            sequence=delta.Sequence;return true;
        }
    }
}
