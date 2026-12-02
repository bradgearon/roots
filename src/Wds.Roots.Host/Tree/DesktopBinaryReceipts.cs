// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.IO.Compression;
using System.Security.Cryptography;
using System.Text.Json;
using Wds.Roots.Api.Binary;
using Wds.Roots.Tree;
using Receipt=Wds.Roots.Host.DesktopPublicAxonReceipt;

namespace Wds.Roots.Host;

// Local durable receipt stream: bounded independent RBIN records. File rename
// (.pending.rbin.gz -> .rbin.gz) remains the commit marker. The already
// validated knowledge row is copied as-is, not reserialized to JSON.
internal static class DesktopBinaryReceipts
{
    internal const ushort Type=0x0305;
    const int Prefix=80,MaxRecord=256*1024;
    internal const long MaxArchive=64*1024*1024;
    internal static byte[] Encode(Receipt receipt)
    {
        if(!MeshGraphItem.IsHash(receipt.Peer)||receipt.At<0)throw new InvalidDataException("Receipt provenance.");
        byte[] payload;uint flags=0;
        try{payload=DesktopBinaryKnowledge.Row(receipt.Parsed);}
        catch(InvalidDataException){
            // Preserve unsupported legacy envelope extensions losslessly.
            payload=System.Text.Encoding.UTF8.GetBytes(receipt.Item.GetRawText());flags=1;
        }
        if(payload.Length>MaxRecord-20-Prefix)throw new InvalidDataException("Receipt record too large.");
        var frame=RootsBinaryFrame.Allocate(Type,Prefix+payload.Length);var c=frame.AsSpan(20);
        Convert.FromHexString(receipt.Peer).CopyTo(c);BinaryPrimitives.WriteInt64LittleEndian(c[32..],receipt.At);
        BinaryPrimitives.WriteUInt32LittleEndian(c[40..],flags);
        BinaryPrimitives.WriteUInt32LittleEndian(c[44..],(uint)payload.Length);
        SHA256.HashData(payload,c.Slice(48,32));payload.CopyTo(c[Prefix..]);return frame;
    }
    internal static Receipt Decode(ReadOnlySpan<byte> frame,bool committed)
    {
        if(frame.Length>MaxRecord)throw new InvalidDataException("Receipt record limit.");
        var c=RootsBinaryFrame.Read(frame,Type).Core;
        if(c.Length<Prefix)throw new InvalidDataException("Receipt header.");
        string peer=Convert.ToHexString(c[..32]).ToLowerInvariant();
        long at=BinaryPrimitives.ReadInt64LittleEndian(c[32..]);
        uint flags=BinaryPrimitives.ReadUInt32LittleEndian(c[40..]),n=BinaryPrimitives.ReadUInt32LittleEndian(c[44..]);
        if(at<0||flags>1||n==0||c.Length!=Prefix+(long)n||
            !CryptographicOperations.FixedTimeEquals(c.Slice(48,32),SHA256.HashData(c[Prefix..])))
            throw new InvalidDataException("Receipt length or digest.");
        DesktopPublicItem item;
        if(flags==0)item=DesktopBinaryKnowledge.ReadRow(c[Prefix..]);
        else{
            using var doc=JsonDocument.Parse(c[Prefix..].ToArray());
            item=DesktopPublicItem.Parse(doc.RootElement);
        }
        return new Receipt(item,peer,at,committed);
    }
    internal static void WriteArchive(string path,IReadOnlyList<Receipt> values)
    {
        if(values.Count is <1 or >DesktopKnowledgeArchive.MaxItems)throw new InvalidDataException("Receipt count.");
        string temp=path+"."+Guid.NewGuid().ToString("N")+".tmp";
        try{
            using(var file=new FileStream(temp,FileMode.CreateNew,FileAccess.Write,FileShare.None)){
                using(var gzip=new GZipStream(file,CompressionLevel.Fastest,true)){
                    long raw=0;
                    foreach(var receipt in values){
                        byte[] frame=Encode(receipt);
                        if((raw+=frame.Length)>MaxArchive)throw new InvalidDataException("Receipt archive size.");
                        gzip.Write(frame);
                    }
                }
                file.Flush(true);
            }
            if(new FileInfo(temp).Length>MaxArchive)throw new InvalidDataException("Receipt archive compressed limit.");
            if(!OperatingSystem.IsWindows())File.SetUnixFileMode(temp,UnixFileMode.UserRead|UnixFileMode.UserWrite);
            File.Move(temp,path,true);
        }finally{File.Delete(temp);}
    }
    // Each frame has its own bounded length and digest. Read incrementally
    // without decompressing/deserializing the whole archive as an object graph.
    internal static IEnumerable<Receipt> ReadArchive(string path,bool committed)
    {
        if(new FileInfo(path).Length>MaxArchive)throw new InvalidDataException("Receipt archive compressed limit.");
        using var file=File.OpenRead(path);using var gzip=new GZipStream(file,CompressionMode.Decompress);
        byte[] header=new byte[20];long raw=0;int count=0;
        while(true){
            if(gzip.Read(header,0,1)==0)break;
            gzip.ReadExactly(header,1,19);
            if(!header.AsSpan(0,4).SequenceEqual("RBIN"u8))throw new InvalidDataException("Receipt archive magic.");
            uint n=BinaryPrimitives.ReadUInt32LittleEndian(header.AsSpan(12));
            if(n<Prefix||n>MaxRecord-20||(raw+=20+n)>MaxArchive||++count>DesktopKnowledgeArchive.MaxItems)
                throw new InvalidDataException("Receipt archive bounds.");
            var frame=new byte[20+(int)n];header.CopyTo(frame,0);gzip.ReadExactly(frame,20,(int)n);
            yield return Decode(frame,committed);
        }
        if(count==0)throw new InvalidDataException("Empty receipt archive.");
    }
}
