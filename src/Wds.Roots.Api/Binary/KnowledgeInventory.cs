// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.Text;

namespace Wds.Roots.Api.Binary;

public sealed record InventoryEntry(string Id,string Language,string Topic,int Demand);

// Dense fixed-width rows, followed by a UTF-8 topic arena. Language codes
// remain compatible with Mesh v1. IDs are raw SHA256, never textual on wire.
public sealed class KnowledgeInventory
{
    public const int MaxRows=256, RowSize=44, PrefixSize=8;
    public const int MaxSize=RootsBinaryFrame.HeaderSize+PrefixSize+MaxRows*(RowSize+360)+1024;
    static readonly UTF8Encoding Utf8=new(false,true);
    readonly ReadOnlyMemory<byte> bytes;
    readonly int coreLength;
    public int Count {get;}
    public int Total {get;}
    public bool More {get;}
    KnowledgeInventory(ReadOnlyMemory<byte> frame,int coreLength,int count,int total,bool more)
    {bytes=frame;this.coreLength=coreLength;Count=count;Total=total;More=more;}
    static bool Language(string? s)=>s is {Length:2 or 3}&&s.All(c=>c is >= 'a' and <= 'z');
    static bool LowerHash(string? s)=>s is {Length:64}&&s.All(c=>c is >= '0' and <= '9' or >= 'a' and <= 'f');
    public static byte[] Encode(IReadOnlyList<InventoryEntry> rows,int total,bool more)
    {
        if(rows.Count>MaxRows||total<rows.Count||more&&rows.Count==0)throw new ArgumentException("Invalid inventory count.");
        int size=PrefixSize+rows.Count*RowSize;string previous="";
        foreach(var row in rows)
        {
            if(!LowerHash(row.Id)||string.CompareOrdinal(row.Id,previous)<=0||!Language(row.Language)||
                row.Topic is not {Length:>0 and <=120}||row.Demand is <0 or >1000)
                throw new ArgumentException("Invalid inventory row.");
            size+=Utf8.GetByteCount(row.Topic);previous=row.Id;
        }
        var frame=RootsBinaryFrame.Allocate(RootsBinaryFrame.KnowledgeInventory,size);
        var core=frame.AsSpan(RootsBinaryFrame.HeaderSize);
        BinaryPrimitives.WriteUInt32LittleEndian(core,(uint)total);
        BinaryPrimitives.WriteUInt16LittleEndian(core[4..],(ushort)rows.Count);
        BinaryPrimitives.WriteUInt16LittleEndian(core[6..],(ushort)(more?1:0));
        int offset=PrefixSize+rows.Count*RowSize;
        for(int i=0;i<rows.Count;i++)
        {
            var row=rows[i];var r=core.Slice(PrefixSize+i*RowSize,RowSize);
            Convert.FromHexString(row.Id).CopyTo(r);
            BinaryPrimitives.WriteUInt16LittleEndian(r[32..],(ushort)row.Demand);
            Encoding.ASCII.GetBytes(row.Language.AsSpan(),r[34..37]);
            int n=Utf8.GetBytes(row.Topic.AsSpan(),core[offset..]);
            BinaryPrimitives.WriteUInt16LittleEndian(r[38..],(ushort)n);
            BinaryPrimitives.WriteUInt32LittleEndian(r[40..],(uint)offset);
            offset+=n;
        }
        return frame;
    }
    // Immutable owner buffer retained; validates once, reads rows on demand.
    public static KnowledgeInventory Open(ReadOnlyMemory<byte> frame)
    {
        if(frame.Length>MaxSize)throw new InvalidDataException("Inventory too large.");
        var core=RootsBinaryFrame.Read(frame.Span,RootsBinaryFrame.KnowledgeInventory).Core;
        if(core.Length<PrefixSize)throw new InvalidDataException("Inventory header.");
        uint total=BinaryPrimitives.ReadUInt32LittleEndian(core);
        int count=BinaryPrimitives.ReadUInt16LittleEndian(core[4..]);
        ushort flags=BinaryPrimitives.ReadUInt16LittleEndian(core[6..]);
        int offset=PrefixSize+count*RowSize;
        if(count>MaxRows||total>int.MaxValue||total<(uint)count||flags>1||flags==1&&count==0||offset>core.Length)
            throw new InvalidDataException("Inventory limits.");
        ReadOnlySpan<byte> previous=default;
        for(int i=0;i<count;i++)
        {
            var r=core.Slice(PrefixSize+i*RowSize,RowSize);
            int n=BinaryPrimitives.ReadUInt16LittleEndian(r[38..]);
            uint start=BinaryPrimitives.ReadUInt32LittleEndian(r[40..]);
            if(i>0&&previous.SequenceCompareTo(r[..32])>=0||BinaryPrimitives.ReadUInt16LittleEndian(r[32..])>1000||
                r[34] is <97 or >122||r[35] is <97 or >122||(r[36]!=0&&(r[36] is <97 or >122))||r[37]!=0||
                n is <1 or >360||start!=(uint)offset||n>core.Length-offset)
                throw new InvalidDataException("Invalid inventory row.");
            try{if(Utf8.GetCharCount(core.Slice(offset,n)) is <1 or >120)throw new InvalidDataException("Topic length.");}
            catch(DecoderFallbackException e){throw new InvalidDataException("Invalid topic UTF-8.",e);}
            previous=r[..32];offset+=n;
        }
        if(offset!=core.Length)throw new InvalidDataException("Trailing inventory bytes.");
        return new(frame,core.Length,count,(int)total,flags==1);
    }
    ReadOnlySpan<byte> Core=>bytes.Span.Slice(RootsBinaryFrame.HeaderSize,coreLength);
    ReadOnlySpan<byte> Row(int i)=>i>=0&&i<Count?Core.Slice(PrefixSize+i*RowSize,RowSize):
        throw new ArgumentOutOfRangeException(nameof(i));
    public ReadOnlySpan<byte> Id(int i)=>Row(i)[..32];
    public int Demand(int i)=>BinaryPrimitives.ReadUInt16LittleEndian(Row(i)[32..]);
    public string Topic(int i)
    {
        var r=Row(i);
        return Utf8.GetString(Core.Slice((int)BinaryPrimitives.ReadUInt32LittleEndian(r[40..]),BinaryPrimitives.ReadUInt16LittleEndian(r[38..])));
    }
    public InventoryEntry Entry(int i)
    {
        var r=Row(i);
        return new(Convert.ToHexString(r[..32]).ToLowerInvariant(),Encoding.ASCII.GetString(r.Slice(34,r[36]==0?2:3)),
            Topic(i),Demand(i));
    }
}
