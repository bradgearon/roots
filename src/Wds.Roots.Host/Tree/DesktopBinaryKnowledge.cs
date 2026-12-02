// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using Wds.Roots.Api.Binary;
using Wds.Roots.Tree;

namespace Wds.Roots.Host;

// Existing graph/publication identity and provenance domains are unchanged.
// The legacy JSON envelope is reconstructed only at the existing Tree/receipt boundary.
internal static class DesktopBinaryKnowledge
{
    internal const ushort ManifestType=0x0302, ArchiveType=0x0303, CheckpointType=0x0304;
    internal const int ManifestBytes=20+64*36, RowHeader=84;
    static readonly UTF8Encoding Utf8=new(false,true);
    static void Hash(Span<byte> target,string hash)
    {
        if(!MeshGraphItem.IsHash(hash))throw new InvalidDataException("Invalid knowledge hash.");
        Convert.FromHexString(hash).CopyTo(target);
    }
    static string Hash(ReadOnlySpan<byte> value)=>Convert.ToHexString(value).ToLowerInvariant();
    public static byte[] Manifest(DesktopKnowledgeManifest manifest)
    {
        var frame=RootsBinaryFrame.Allocate(ManifestType,64*36);
        var core=frame.AsSpan(20);
        for(int i=0;i<64;i++)
        {
            var part=manifest.Get(i);var row=core.Slice(i*36,36);
            Hash(row,part.Root);BinaryPrimitives.WriteUInt32LittleEndian(row[32..],(uint)part.Count);
        }
        return frame;
    }
    public static DesktopKnowledgeManifest.Part[] ReadManifest(ReadOnlySpan<byte> frame)
    {
        var core=RootsBinaryFrame.Read(frame,ManifestType).Core;
        if(core.Length!=64*36)throw new InvalidDataException("Invalid binary manifest.");
        var parts=new DesktopKnowledgeManifest.Part[64];
        long total=0;string empty=DesktopKnowledgeArchive.Hash([]);
        for(int i=0;i<64;i++)
        {
            var row=core.Slice(i*36,36);string root=Hash(row[..32]);uint count=BinaryPrimitives.ReadUInt32LittleEndian(row[32..]);
            if((total+=count)>4_000_000||count==0&&root!=empty)throw new InvalidDataException("Invalid manifest partition.");
            parts[i]=new(root,(int)count);
        }
        return parts;
    }
    // 100 byte rows: bucket u8, flags u8 (complete, cursor present),
    // reserved u16, remote/local/cursor digests. Ordered by bucket.
    public static byte[] Checkpoints(IReadOnlyDictionary<int,DesktopKnowledgeManifest.Checkpoint> values)
    {
        if(values.Count>64)throw new InvalidDataException("Checkpoint count.");
        var frame=RootsBinaryFrame.Allocate(CheckpointType,4+values.Count*100);
        var core=frame.AsSpan(20);
        BinaryPrimitives.WriteUInt32LittleEndian(core,(uint)values.Count);
        int offset=4;
        foreach(var (bucket,value) in values.OrderBy(x=>x.Key))
        {
            if(bucket is <0 or >=64||value.Complete&&value.After!=""||
                value.After!=""&&DesktopKnowledgeManifest.Bucket(value.After)!=bucket)
                throw new InvalidDataException("Invalid checkpoint cursor.");
            var row=core.Slice(offset,100);row[0]=(byte)bucket;
            row[1]=(byte)((value.Complete?1:0)|(value.After!=""?2:0));
            Hash(row[4..],value.Remote);Hash(row[36..],value.Local);
            if(value.After!="")Hash(row[68..],value.After);
            offset+=100;
        }
        return frame;
    }
    public static Dictionary<int,DesktopKnowledgeManifest.Checkpoint> ReadCheckpoints(ReadOnlySpan<byte> frame)
    {
        var core=RootsBinaryFrame.Read(frame,CheckpointType).Core;
        if(core.Length<4)throw new InvalidDataException("Checkpoint header.");
        uint count=BinaryPrimitives.ReadUInt32LittleEndian(core);
        if(count>64||core.Length!=4+100L*count)throw new InvalidDataException("Checkpoint size.");
        var result=new Dictionary<int,DesktopKnowledgeManifest.Checkpoint>();int previous=-1;
        for(int i=0;i<(int)count;i++)
        {
            var row=core.Slice(4+i*100,100);int bucket=row[0];int flags=row[1];
            if(bucket<=previous||bucket>=64||flags>2||row[2]!=0||row[3]!=0)throw new InvalidDataException("Checkpoint row.");
            string after=flags==2?Hash(row[68..]):"";
            if(after!=""&&DesktopKnowledgeManifest.Bucket(after)!=bucket)throw new InvalidDataException("Checkpoint cursor.");
            if(flags!=2&&row[68..].IndexOfAnyExcept((byte)0)>=0)throw new InvalidDataException("Checkpoint reserved cursor.");
            result.Add(bucket,new(Hash(row.Slice(4,32)),Hash(row.Slice(36,32)),after,flags==1));previous=bucket;
        }
        return result;
    }
    // Fixed row header: type byte, reserved byte, four u16 lengths at
    // offsets 2/4/6/8, reserved u16, id[32], digest[32], observed_ms:i64.
    // Legacy uses language/topic/text/link; graph uses source/key/language/text.
    public static byte[] Row(DesktopPublicItem item)
    {
        if(item.BinaryRow!=null)return item.BinaryRow;
        // The binary profile carries only the validated v1 semantic fields.
        // Preserve unexpected legacy extensions by refusing this profile.
        string[] canonical=item.Graph==null?["id","language","topic","text","link"]:
            ["id","language","topic","text","link","kind","source","external_id","observed_language","observed_ms","payload_sha256"];
        if(item.Envelope.EnumerateObject().Count()!=canonical.Length||
            item.Envelope.EnumerateObject().Any(p=>!canonical.Contains(p.Name,StringComparer.Ordinal)))
            throw new InvalidDataException("Publication has unsupported extension fields.");
        var g=item.Graph;
        string[] values=g==null?[item.Language,item.Topic,item.Text,item.Link]:[g.Source,g.Key,g.ObservedLanguage,g.Text];
        var lengths=values.Select(v=>Utf8.GetByteCount(v)).ToArray();
        if(lengths.Any(n=>n>16384))throw new InvalidDataException("Knowledge field too long.");
        var bytes=new byte[RowHeader+lengths.Sum()];
        bytes[0]=(byte)(g==null?0:g.Kind=="fragment"?1:2);
        Hash(bytes.AsSpan(12),item.Id);
        if(g!=null){Hash(bytes.AsSpan(44),g.Digest);BinaryPrimitives.WriteInt64LittleEndian(bytes.AsSpan(76),g.At);}
        int pos=RowHeader;
        for(int i=0;i<4;i++){
            BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(2+i*2),(ushort)lengths[i]);
            Utf8.GetBytes(values[i].AsSpan(),bytes.AsSpan(pos,lengths[i]));pos+=lengths[i];
        }
        return bytes;
    }
    public static DesktopPublicItem ReadRow(ReadOnlySpan<byte> row)
    {
        if(row.Length<RowHeader||row[0]>2||row[1]!=0||row[10]!=0||row[11]!=0)
            throw new InvalidDataException("Knowledge row header.");
        var fields=new string[4];int pos=RowHeader;
        for(int i=0;i<4;i++)
        {
            int n=BinaryPrimitives.ReadUInt16LittleEndian(row[(2+i*2)..]);
            if(n>16384||n>row.Length-pos)throw new InvalidDataException("Knowledge row length.");
            try{fields[i]=Utf8.GetString(row.Slice(pos,n));}
            catch(DecoderFallbackException e){throw new InvalidDataException("Invalid knowledge UTF8.",e);}
            pos+=n;
        }
        if(pos!=row.Length)throw new InvalidDataException("Trailing knowledge bytes.");
        string id=Hash(row.Slice(12,32));
        long at=BinaryPrimitives.ReadInt64LittleEndian(row[76..]);
        if(row[0]==0)
        {
            if(at!=0||row.Slice(44,32).IndexOfAnyExcept((byte)0)>=0)throw new InvalidDataException("Legacy provenance fields.");
            return DesktopPublicItem.Parse(JsonSerializer.SerializeToElement(new {id,language=fields[0],topic=fields[1],text=fields[2],link=fields[3]})) with {BinaryRow=row.ToArray()};
        }
        var graph=MeshGraphItem.Create(row[0]==1?"fragment":"branch",fields[0],fields[1],fields[2],at,fields[3]);
        if(graph.Id!=id||graph.Digest!=Hash(row.Slice(44,32)))throw new InvalidDataException("Knowledge identity or provenance mismatch.");
        return DesktopPublicItem.Parse(JsonSerializer.SerializeToElement(graph.Wire())) with {BinaryRow=row.ToArray()};
    }
    public static byte[] Archive(IReadOnlyList<byte[]> rows,int count)
    {
        if(count<1||count>rows.Count||count>DesktopKnowledgeArchive.MaxItems)throw new InvalidDataException("Archive count.");
        int size=checked(4+rows.Take(count).Sum(r=>checked(4+r.Length)));
        var frame=RootsBinaryFrame.Allocate(ArchiveType,size);
        var core=frame.AsSpan(20);
        BinaryPrimitives.WriteUInt32LittleEndian(core,(uint)count);int pos=4;
        for(int i=0;i<count;i++){
            var row=rows[i];BinaryPrimitives.WriteUInt32LittleEndian(core[pos..],(uint)row.Length);
            row.CopyTo(core[(pos+4)..]);pos+=4+row.Length;
        }
        return frame;
    }
    public static List<DesktopPublicItem> ReadArchive(ReadOnlySpan<byte> frame,IReadOnlyList<string> requested,int count)
    {
        var core=RootsBinaryFrame.Read(frame,ArchiveType).Core;
        if(core.Length<4||count<1||count>requested.Count||count>DesktopKnowledgeArchive.MaxItems||
            BinaryPrimitives.ReadUInt32LittleEndian(core)!=(uint)count)throw new InvalidDataException("Binary archive count.");
        int pos=4;var result=new List<DesktopPublicItem>(count);
        for(int i=0;i<count;i++){
            if(core.Length-pos<4)throw new InvalidDataException("Truncated row length.");
            uint n=BinaryPrimitives.ReadUInt32LittleEndian(core[pos..]);pos+=4;
            if(n<RowHeader||n>(uint)(core.Length-pos))throw new InvalidDataException("Invalid row bounds.");
            var item=ReadRow(core.Slice(pos,(int)n));pos+=(int)n;
            if(item.Id!=requested[i])throw new InvalidDataException("Unexpected archive member.");
            result.Add(item);
        }
        if(pos!=core.Length)throw new InvalidDataException("Trailing archive bytes.");
        return result;
    }
}
