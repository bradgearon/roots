// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.IO.Compression;
using System.Security.Cryptography;
using Wds.Roots.Api.Binary;

namespace Wds.Roots.Api.Lotus;

// Exact, opaque, text-only llama.cpp slot checkpoints. Content-defined
// boundaries recover reuse when a serialized layer or token array shifts.
// This is lossless transport, NOT semantic sparsity, tensor fusion or C2C.
public sealed record PoeticBlock(string Hash,int Length);
public sealed record PoeticCheckpoint(Guid Run,int Revision,int Tokens,long Bytes,string Digest,
    string Parent,PoeticBlock[] Blocks);
public sealed record PoeticTransfer(int Revision,int Tokens,long StateBytes,long PayloadBytes,
    long ReusedBytes,int Blocks,int SentBlocks,long FramedBytes,long ElapsedMs,long CompressionSavedBytes=0);
public sealed record PoeticIndex(PoeticCheckpoint Manifest,string FilePath);
public sealed record PoeticWire(Func<int,CancellationToken,Task<byte[]>> Read,
    Func<byte[],CancellationToken,Task> Write);

public static class PoeticCache
{
    public const int MinBlock=64*1024,MaxBlock=128*1024,MaxTokens=4096;
    public const long MaxStateBytes=384L*1024*1024;
    public const int MaxBlocks=(int)(MaxStateBytes/MinBlock)+1;
    public const int ManifestLimit=20+100+36*MaxBlocks;
    public const ushort ManifestType=0x0410,WantType=0x0411,BlockType=0x0413;
    public static readonly string EmptyDigest=new('0',64);
    static readonly ulong[] Gear=MakeGear();
    static ulong[] MakeGear()
    {
        var values=new ulong[256];ulong x=0x243f6a8885a308d3;
        unchecked{
            for(int i=0;i<values.Length;i++){
                x+=0x9e3779b97f4a7c15;ulong z=x;
                z=(z^(z>>30))*0xbf58476d1ce4e5b9;z=(z^(z>>27))*0x94d049bb133111eb;
                values[i]=z^(z>>31);
            }
        }
        return values;
    }
    static string Hash(ReadOnlySpan<byte> b)=>Convert.ToHexString(SHA256.HashData(b)).ToLowerInvariant();
    public static bool IsDigest(string? x)=>x is {Length:64}&&x.All(c=>c is >= '0' and <= '9' or >= 'a' and <= 'f');
    static bool Nonzero(string? x)=>IsDigest(x)&&x!=EmptyDigest;
    public static void Validate(PoeticCheckpoint m)
    {
        if(m.Run==Guid.Empty||m.Revision is <1 or >2||m.Tokens is <1 or >MaxTokens||
            m.Bytes is <1 or >MaxStateBytes||!Nonzero(m.Digest)||!IsDigest(m.Parent)||
            (m.Revision==1)!=(m.Parent==EmptyDigest)||m.Blocks is not {Length:>=1 and <=MaxBlocks})
            throw new InvalidDataException("Checkpoint identity or size.");
        long total=0;
        for(int i=0;i<m.Blocks.Length;i++){
            var b=m.Blocks[i];
            if(b==null||!Nonzero(b.Hash)||b.Length is <1 or >MaxBlock||
                i<m.Blocks.Length-1&&b.Length<MinBlock)throw new InvalidDataException("Checkpoint block bounds.");
            total+=b.Length;
        }
        if(total!=m.Bytes)throw new InvalidDataException("Checkpoint length mismatch.");
    }

    // b11960 LLAMA_STATE_SEQ_MAGIC, VERSION 4, server_tokens format 1.
    // Bound/validate the text token header before any native restore. The
    // opaque remainder still requires a trusted, explicitly approved sender.
    public static int[] ReadSlotTokens(string file)
    {
        using var f=File.OpenRead(file);
        if(f.Length is <32 or >MaxStateBytes)throw new InvalidDataException("Slot file size.");
        using var r=new BinaryReader(f);
        if(r.ReadUInt32()!=0x67677371u||r.ReadUInt32()!=4)throw new InvalidDataException("Unsupported native slot version.");
        uint packed=r.ReadUInt32();
        if(packed is <5 or >MaxTokens+4||12L+packed*4L>=f.Length||
            r.ReadInt32()!=-1||r.ReadUInt32()!=1)throw new InvalidDataException("Unsupported slot token encoding.");
        uint count=r.ReadUInt32();
        if(count is <1 or >MaxTokens||packed!=count+4)throw new InvalidDataException("Slot token count.");
        var tokens=new int[(int)count];
        for(int i=0;i<tokens.Length;i++){
            tokens[i]=r.ReadInt32();if(tokens[i]<0)throw new InvalidDataException("Invalid text token.");
        }
        if(r.ReadUInt32()!=0)throw new InvalidDataException("Multimodal slot state is not supported.");
        return tokens;
    }
    public static async Task<PoeticIndex> IndexAsync(string file,Guid run,int revision,int tokens,string parent,CancellationToken ct)
    {
        using var f=new FileStream(file,FileMode.Open,FileAccess.Read,FileShare.Read,128*1024,true);
        long length=f.Length;
        if(length is <1 or >MaxStateBytes)throw new InvalidDataException("Native state exceeds the bounded experiment.");
        using var full=IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        byte[] input=new byte[128*1024],block=new byte[MaxBlock];int n=0;ulong rolling=0;long total=0;
        var blocks=new List<PoeticBlock>();
        void Cut(){blocks.Add(new(Hash(block.AsSpan(0,n)),n));n=0;rolling=0;}
        while(true){
            int got=await f.ReadAsync(input.AsMemory(),ct);if(got==0)break;
            total+=got;if(total>length)throw new IOException("Checkpoint changed while indexing.");
            full.AppendData(input,0,got);
            for(int i=0;i<got;i++){
                byte b=input[i];block[n++]=b;rolling=unchecked((rolling<<1)+Gear[b]);
                if(n==MaxBlock||n>=MinBlock&&(rolling&0x7fff)==0)Cut();
            }
        }
        if(n!=0)Cut();
        if(total!=length)throw new IOException("Checkpoint changed while indexing.");
        var m=new PoeticCheckpoint(run,revision,tokens,length,Convert.ToHexString(full.GetHashAndReset()).ToLowerInvariant(),parent,blocks.ToArray());
        Validate(m);return new(m,file);
    }
    static void PutId(Span<byte> s,Guid run,int revision)
    {run.TryWriteBytes(s,true,out _);BinaryPrimitives.WriteInt32LittleEndian(s[16..],revision);}
    static void CheckId(ReadOnlySpan<byte> s,Guid run,int revision)
    {
        if(s.Length<20||new Guid(s[..16],true)!=run||BinaryPrimitives.ReadInt32LittleEndian(s[16..])!=revision)
            throw new InvalidDataException("Wrong Lotus checkpoint identity.");
    }
    static void I32(Span<byte> s,int off,int v)=>BinaryPrimitives.WriteInt32LittleEndian(s[off..],v);
    static int I32(ReadOnlySpan<byte> s,int off)=>BinaryPrimitives.ReadInt32LittleEndian(s[off..]);
    static string Digest(ReadOnlySpan<byte> s)=>Convert.ToHexString(s).ToLowerInvariant();
    public static byte[] Encode(PoeticCheckpoint m)
    {
        Validate(m);
        var f=RootsBinaryFrame.Allocate(ManifestType,100+36*m.Blocks.Length);var b=f.AsSpan(20);
        PutId(b,m.Run,m.Revision);I32(b,20,m.Tokens);BinaryPrimitives.WriteInt64LittleEndian(b[24..],m.Bytes);
        Convert.FromHexString(m.Digest).CopyTo(b[32..]);Convert.FromHexString(m.Parent).CopyTo(b[64..]);
        I32(b,96,m.Blocks.Length);
        for(int i=0;i<m.Blocks.Length;i++){var item=m.Blocks[i];int pos=100+36*i;
            Convert.FromHexString(item.Hash).CopyTo(b[pos..]);I32(b,pos+32,item.Length);}
        return f;
    }
    public static PoeticCheckpoint Decode(byte[] f)
    {
        if(f.Length>ManifestLimit)throw new InvalidDataException("Checkpoint manifest too large.");
        var v=RootsBinaryFrame.Read(f,ManifestType);var b=v.Core;
        if(b.Length<100||!v.Extensions.IsEmpty)throw new InvalidDataException("Checkpoint manifest.");
        int count=I32(b,96);if(count is <1 or >MaxBlocks||b.Length!=100+36*count)throw new InvalidDataException("Manifest block count.");
        var blocks=new PoeticBlock[count];
        for(int i=0;i<count;i++){int pos=100+36*i;blocks[i]=new(Digest(b.Slice(pos,32)),I32(b,pos+32));}
        var m=new PoeticCheckpoint(new Guid(b[..16],true),I32(b,16),I32(b,20),BinaryPrimitives.ReadInt64LittleEndian(b[24..]),
            Digest(b.Slice(32,32)),Digest(b.Slice(64,32)),blocks);Validate(m);return m;
    }
    static Dictionary<PoeticBlock,long> Offsets(PoeticCheckpoint? m)
    {
        var d=new Dictionary<PoeticBlock,long>();long pos=0;
        if(m!=null)foreach(var b in m.Blocks){d.TryAdd(b,pos);pos+=b.Length;}
        return d;
    }
    public static bool[] Missing(PoeticCheckpoint next,PoeticCheckpoint? prior)
    {
        Validate(next);
        if(prior!=null)Validate(prior);
        if(next.Revision==1?prior!=null:prior==null||prior.Run!=next.Run||prior.Revision!=1||prior.Digest!=next.Parent)
            throw new InvalidDataException("Missing or wrong parent checkpoint.");
        var seen=Offsets(prior);
        var missing=new bool[next.Blocks.Length];
        for(int i=0;i<missing.Length;i++)missing[i]=seen.TryAdd(next.Blocks[i],0);
        return missing;
    }
    static byte[] Want(PoeticCheckpoint m,bool[] missing)
    {
        var f=RootsBinaryFrame.Allocate(WantType,20+(missing.Length+7)/8);
        PutId(f.AsSpan(20),m.Run,m.Revision);
        for(int i=0;i<missing.Length;i++)if(missing[i])f[40+i/8]|=(byte)(1<<(i%8));
        return f;
    }
    static bool[] ReadWant(PoeticCheckpoint m,byte[] f)
    {
        var v=RootsBinaryFrame.Read(f,WantType);var b=v.Core;CheckId(b,m.Run,m.Revision);
        int count=m.Blocks.Length;
        if(!v.Extensions.IsEmpty||b.Length!=20+(count+7)/8)throw new InvalidDataException("Checkpoint request size.");
        if(count%8!=0&&(b[^1]>>(count%8))!=0)throw new InvalidDataException("Checkpoint request padding.");
        var result=new bool[count];
        for(int i=0;i<count;i++)result[i]=(b[20+i/8]&(1<<(i%8)))!=0;
        // A peer may request extra known blocks, but never arbitrary files.
        return result;
    }
    // A changed content-defined block may still differ in only a few
    // bytes. Try a lossless Brotli residual against the verified parent's
    // same absolute range, or standalone compression, whichever is smaller.
    // No tensor arithmetic or lossy approximation is performed.
    static byte[]? Compress(byte[] data)
    {
        var dst=new byte[data.Length];
        return BrotliEncoder.TryCompress(data,dst,out int written,quality:1,window:22)&&written<data.Length
            ?dst.AsSpan(0,written).ToArray():null;
    }
    static async Task<byte[]?> ParentRange(FileStream? parent,long pos,int length,CancellationToken ct)
    {
        if(parent==null||pos<0||pos>parent.Length-length)return null;
        byte[] data=new byte[length];parent.Position=pos;
        await parent.ReadExactlyAsync(data.AsMemory(),ct);return data;
    }
    static byte[] BlockFrame(PoeticCheckpoint m,int index,byte[] raw,byte[]? parent)
    {
        byte mode=0;byte[] data=raw;
        if(Compress(raw) is {} compressed){mode=1;data=compressed;}
        if(parent!=null){
            byte[] residual=new byte[raw.Length];
            for(int i=0;i<raw.Length;i++)residual[i]=(byte)(raw[i]^parent[i]);
            if(Compress(residual) is {} delta&&delta.Length<data.Length){mode=2;data=delta;}
        }
        var f=RootsBinaryFrame.Allocate(BlockType,25+data.Length);PutId(f.AsSpan(20),m.Run,m.Revision);
        I32(f.AsSpan(20),20,index);f[44]=mode;data.CopyTo(f,45);return f;
    }
    static byte[] ReadBlock(PoeticCheckpoint m,int index,byte[] f,byte[]? parent)
    {
        var v=RootsBinaryFrame.Read(f,BlockType);var b=v.Core;CheckId(b,m.Run,m.Revision);
        int size=m.Blocks[index].Length;
        if(!v.Extensions.IsEmpty||b.Length<26||b.Length>25+size||I32(b,20)!=index)
            throw new InvalidDataException("Checkpoint block order or size.");
        byte mode=b[24];var encoded=b[25..];byte[] data;
        if(mode==0&&encoded.Length==size)data=encoded.ToArray();
        else if((mode==1||mode==2&&parent!=null)&&encoded.Length<size){
            data=new byte[size];
            using var decoder=new BrotliDecoder();
            if(decoder.Decompress(encoded,data,out int consumed,out int written)!=System.Buffers.OperationStatus.Done||
                consumed!=encoded.Length||written!=size)
                throw new InvalidDataException("Invalid compressed checkpoint block.");
            if(mode==2)for(int i=0;i<size;i++)data[i]^=parent![i];
        }else throw new InvalidDataException("Unsupported checkpoint block encoding.");
        if(Hash(data)!=m.Blocks[index].Hash)throw new InvalidDataException("Checkpoint block digest.");
        return data;
    }
    static async Task<byte[]> At(FileStream f,long pos,PoeticBlock b,CancellationToken ct)
    {
        f.Position=pos;byte[] data=new byte[b.Length];await f.ReadExactlyAsync(data.AsMemory(),ct);
        if(Hash(data)!=b.Hash)throw new InvalidDataException("Local checkpoint block changed.");return data;
    }
    static PoeticTransfer Report(PoeticCheckpoint m,long payload,long raw,int count,long framed,long ms)=>
        new(m.Revision,m.Tokens,m.Bytes,payload,m.Bytes-raw,m.Blocks.Length,count,framed,ms,raw-payload);
    public static async Task<PoeticTransfer> SendAsync(PoeticWire wire,PoeticIndex source,CancellationToken ct,PoeticIndex? prior=null)
    {
        var watch=System.Diagnostics.Stopwatch.StartNew();var m=source.Manifest;byte[] manifest=Encode(m);
        _=Missing(m,prior?.Manifest);
        using var parent=prior==null?null:new FileStream(prior.FilePath,FileMode.Open,FileAccess.Read,FileShare.Read,MaxBlock,true);
        if(parent!=null&&parent.Length!=prior!.Manifest.Bytes)throw new InvalidDataException("Parent file changed.");
        await wire.Write(manifest,ct);
        var wantBytes=await wire.Read(40+(MaxBlocks+7)/8,ct);var want=ReadWant(m,wantBytes);
        long framed=manifest.Length+wantBytes.Length+8,payload=0,raw=0,pos=0;int count=0;
        using var f=new FileStream(source.FilePath,FileMode.Open,FileAccess.Read,FileShare.Read,MaxBlock,true);
        if(f.Length!=m.Bytes)throw new IOException("Checkpoint file changed.");
        for(int i=0;i<m.Blocks.Length;i++){
            ct.ThrowIfCancellationRequested();var b=m.Blocks[i];
            if(want[i]){
                var data=await At(f,pos,b,ct);var basis=await ParentRange(parent,pos,b.Length,ct);
                var frame=BlockFrame(m,i,data,basis);await wire.Write(frame,ct);
                payload+=frame.Length-45;raw+=data.Length;count++;framed+=frame.Length+4;
            }
            pos+=b.Length;
        }
        return Report(m,payload,raw,count,framed,watch.ElapsedMilliseconds);
    }
    // Reconstruct to a new path, never overwrite the verified parent. Only
    // publish the candidate after every block AND the whole digest match.
    public static async Task<(PoeticIndex Index,PoeticTransfer Transfer)> ReceiveAsync(PoeticWire wire,
        string destination,Guid run,int revision,PoeticIndex? prior,CancellationToken ct)
    {
        var watch=System.Diagnostics.Stopwatch.StartNew();
        byte[] manifest=await wire.Read(ManifestLimit,ct);var m=Decode(manifest);
        if(m.Run!=run||m.Revision!=revision)throw new InvalidDataException("Unexpected Lotus revision.");
        var missing=Missing(m,prior?.Manifest);var want=Want(m,missing);await wire.Write(want,ct);
        long framed=manifest.Length+want.Length+8,payload=0,raw=0,pos=0;int count=0;bool created=false,complete=false;
        try{
            using var parent=prior==null?null:new FileStream(prior.FilePath,FileMode.Open,FileAccess.Read,FileShare.Read,MaxBlock,true);
            if(parent!=null&&parent.Length!=prior!.Manifest.Bytes)throw new InvalidDataException("Parent file changed.");
            var old=Offsets(prior?.Manifest);var written=new Dictionary<PoeticBlock,long>();
            using(var f=new FileStream(destination,FileMode.CreateNew,FileAccess.ReadWrite,FileShare.None,MaxBlock,true)){
                created=true;using var full=IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
                for(int i=0;i<m.Blocks.Length;i++){
                    ct.ThrowIfCancellationRequested();var b=m.Blocks[i];byte[] data;
                    if(missing[i]){
                        var frame=await wire.Read(45+MaxBlock,ct);
                        var basis=await ParentRange(parent,pos,b.Length,ct);data=ReadBlock(m,i,frame,basis);
                        payload+=frame.Length-45;raw+=data.Length;count++;framed+=frame.Length+4;
                    }else if(old.TryGetValue(b,out long offset)){
                        data=await At(parent!,offset,b,ct);
                    }else if(written.TryGetValue(b,out offset)){
                        data=await At(f,offset,b,ct);
                    }else throw new InvalidDataException("Missing local block.");
                    f.Position=pos;await f.WriteAsync(data.AsMemory(),ct);full.AppendData(data);
                    written.TryAdd(b,pos);pos+=data.Length;
                }
                if(pos!=m.Bytes||Digest(full.GetHashAndReset())!=m.Digest)throw new InvalidDataException("Reconstructed state digest.");
                await f.FlushAsync(ct);f.Flush(true);
            }
            complete=true;return (new(m,destination),Report(m,payload,raw,count,framed,watch.ElapsedMilliseconds));
        }finally{if(created&&!complete)File.Delete(destination);}
    }
}
