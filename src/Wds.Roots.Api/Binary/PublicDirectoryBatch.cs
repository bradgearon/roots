// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;

namespace Wds.Roots.Api.Binary;

// The batch is a transport container; every enclosed card must independently
// authorize forwarding and retain its original owner signature and expiry.
public static class PublicDirectoryBatch
{
    public const ushort Type=0x0108;
    public const int Limit=8,MaxBytes=20+4+Limit*(2+PublicMeshFootprint.MaxBytes);
    public static byte[] Encode(IEnumerable<PublicMeshFootprint> cards,long now)
    {
        var chosen=cards.Where(c=>c.RelayAllowed&&c.ExpiresUnixMs>now+5000).DistinctBy(c=>c.Owner)
            .Take(Limit).OrderBy(c=>c.Owner,StringComparer.Ordinal).ToArray();
        var frame=RootsBinaryFrame.Allocate(Type,4+chosen.Sum(c=>2+c.Bytes.Length));
        var b=frame.AsSpan(20);BinaryPrimitives.WriteUInt16LittleEndian(b,(ushort)chosen.Length);int offset=4;
        foreach(var c in chosen){BinaryPrimitives.WriteUInt16LittleEndian(b[offset..],(ushort)c.Bytes.Length);
            c.Bytes.Span.CopyTo(b[(offset+2)..]);offset+=2+c.Bytes.Length;}
        return frame;
    }
    public static PublicMeshFootprint[] Read(ReadOnlyMemory<byte> frame,long now)
    {
        if(frame.Length>MaxBytes)throw new InvalidDataException("Directory batch size.");
        var view=RootsBinaryFrame.Read(frame.Span,Type);var b=view.Core;
        if(b.Length<4||!view.Extensions.IsEmpty||BinaryPrimitives.ReadUInt16LittleEndian(b[2..])!=0)
            throw new InvalidDataException("Directory batch header.");
        int count=BinaryPrimitives.ReadUInt16LittleEndian(b);if(count>Limit)throw new InvalidDataException("Directory batch count.");
        var result=new List<PublicMeshFootprint>(count);int pos=4;string prior="";
        for(int i=0;i<count;i++){
            if(b.Length-pos<2)throw new InvalidDataException("Directory card length.");
            int n=BinaryPrimitives.ReadUInt16LittleEndian(b[pos..]);pos+=2;
            if(n<20+PublicMeshFootprint.Prefix+64||n>PublicMeshFootprint.MaxBytes||n>b.Length-pos)
                throw new InvalidDataException("Directory card bounds.");
            var bytes=frame.Slice(20+pos,n);pos+=n;
            var core=RootsBinaryFrame.Read(bytes.Span,PublicMeshFootprint.Type,RootsBinaryFrame.SignedP256).Core;
            if(core.Length<PublicMeshFootprint.Prefix)throw new InvalidDataException("Directory owner.");
            string owner=Convert.ToHexString(core.Slice(20,32)).ToLowerInvariant();
            if(string.CompareOrdinal(owner,prior)<=0)throw new InvalidDataException("Directory ordering.");
            prior=owner;
            var card=PublicMeshFootprint.Verify(bytes,owner,now);
            if(!card.RelayAllowed)throw new InvalidDataException("Owner has not authorized public relay.");
            result.Add(card);
        }
        if(pos!=b.Length)throw new InvalidDataException("Trailing directory bytes.");
        return result.ToArray();
    }
}
