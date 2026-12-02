// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text.RegularExpressions;
using Wds.Roots.Api.Binary;

namespace Wds.Roots.Api.Lotus;

public sealed record PoeticValuePage(int Layer,int Page,int Bytes,string Hash)
{
    public string Name=>FormattableString.Invariant($"p-{Layer}-{Page}.bin");
}
public sealed record PoeticValueManifest(Guid Run,int Revision,string CoreDigest,PoeticValuePage[] Pages)
{
    public long Bytes=>Pages.Sum(p=>(long)p.Bytes);
}
public sealed record PoeticPageStats(int Revision,int InventoryPages,long InventoryBytes,int RequestedPages,
    long RequestedBytes,int ReusedPages,long ReusedBytes,int ResidentPages,long ResidentBytes,long WireBytes,
    int PrefetchPages=0,long PrefetchBytes=0,int RetainedPages=0,long RetainedBytes=0);

// Native F16 pages: CPU V-only or GPU paired K/V according to the verified
// engine profile, addressed by layer and original logical 16-token interval.
// Structural metadata and keys (CPU) or compact extrema (GPU) travel separately.
// Page hashes prove bytes, not semantic equivalence across unrelated prefixes.
public static class PoeticValuePages
{
    public const int PageTokens=16,MaxPageBytes=1024*1024,MaxPages=256*256;
    public const int ManifestLimit=20+56+44*MaxPages,DataLimit=20+32+MaxPageBytes;
    const ushort ManifestType=0x0414,PageType=0x0415;
    static readonly Regex FilePattern=new(@"^p-(0|[1-9][0-9]{0,2})-(0|[1-9][0-9]{0,2})\.bin$",RegexOptions.CultureInvariant);
    static string Hash(ReadOnlySpan<byte> bytes)=>Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();
    public static string DirectoryFor(string slot)=>slot+".pages";
    public static string PathFor(string slot,PoeticValuePage page)=>Path.Combine(DirectoryFor(slot),page.Name);

    public static void Validate(PoeticValueManifest m,PoeticCheckpoint core)
    {
        if(m.Run!=core.Run||m.Revision!=core.Revision||m.CoreDigest!=core.Digest||
            m.Pages is not {Length:>0 and <=MaxPages})
            throw new InvalidDataException("V page inventory scope.");
        long total=0;int layer=-1,page=-1;int firstSize=0;
        foreach(var p in m.Pages){
            if(p==null||p.Layer is <0 or >=256||p.Page is <0 or >=256||p.Bytes is <2 or >MaxPageBytes||
                p.Bytes%2!=0||!PoeticCache.IsDigest(p.Hash)||p.Hash==PoeticCache.EmptyDigest)
                throw new InvalidDataException("V page bounds.");
            if(p.Layer!=layer){
                if(p.Layer<=layer||p.Page!=0)throw new InvalidDataException("Unordered V layer.");
                layer=p.Layer;page=-1;firstSize=p.Bytes;
            }
            if(p.Page!=page+1||p.Page>=(core.Tokens+PageTokens-1)/PageTokens||
                p.Bytes>firstSize)
                throw new InvalidDataException("Unordered V token page.");
            page=p.Page;total+=p.Bytes;
            if(total+core.Bytes>PoeticCache.MaxStateBytes)throw new InvalidDataException("Combined K/V state budget.");
        }
        // All full-attention layers cover the same logical prefix. Final
        // native cell count may be one less than the server's token list.
        var groups=m.Pages.GroupBy(p=>p.Layer).ToArray();
        int count=groups[0].Count();
        if(count!=(core.Tokens+PageTokens-1)/PageTokens&&count!=(core.Tokens-1+PageTokens-1)/PageTokens)
            throw new InvalidDataException("Unexpected V prefix page count.");
        foreach(var g in groups){
            var rows=g.ToArray();
            if(rows.Length!=count||rows.Take(rows.Length-1).Any(p=>p.Bytes!=rows[0].Bytes))
                throw new InvalidDataException("Inconsistent V page shape.");
        }
    }

    public static async Task<PoeticValueManifest> IndexAsync(PoeticIndex core,CancellationToken ct)
    {
        string directory=DirectoryFor(core.FilePath);
        var pages=new List<PoeticValuePage>();long total=core.Manifest.Bytes;
        foreach(var file in Directory.EnumerateFiles(directory)){
            ct.ThrowIfCancellationRequested();
            var m=FilePattern.Match(Path.GetFileName(file));
            if(!m.Success)throw new InvalidDataException("Unexpected native V page file.");
            long size=new FileInfo(file).Length;
            if(size is <2 or >MaxPageBytes||pages.Count>=MaxPages||(total+=size)>PoeticCache.MaxStateBytes)
                throw new InvalidDataException("Native V page budget.");
            using var stream=File.OpenRead(file);
            string digest=Convert.ToHexString(await SHA256.HashDataAsync(stream,ct)).ToLowerInvariant();
            pages.Add(new(int.Parse(m.Groups[1].Value,System.Globalization.CultureInfo.InvariantCulture),int.Parse(m.Groups[2].Value,System.Globalization.CultureInfo.InvariantCulture),(int)size,digest));
        }
        var result=new PoeticValueManifest(core.Manifest.Run,core.Manifest.Revision,core.Manifest.Digest,
            pages.OrderBy(p=>p.Layer).ThenBy(p=>p.Page).ToArray());
        Validate(result,core.Manifest);return result;
    }

    public static byte[] Encode(PoeticValueManifest m,PoeticCheckpoint core)
    {
        Validate(m,core);
        byte[] f=RootsBinaryFrame.Allocate(ManifestType,56+44*m.Pages.Length);
        var b=f.AsSpan(20);m.Run.TryWriteBytes(b,true,out _);
        BinaryPrimitives.WriteInt32LittleEndian(b[16..],m.Revision);
        Convert.FromHexString(m.CoreDigest).CopyTo(b[20..]);
        BinaryPrimitives.WriteInt32LittleEndian(b[52..],m.Pages.Length);
        for(int i=0;i<m.Pages.Length;i++){
            var p=m.Pages[i];var dst=b.Slice(56+44*i,44);
            BinaryPrimitives.WriteInt32LittleEndian(dst,p.Layer);
            BinaryPrimitives.WriteInt32LittleEndian(dst[4..],p.Page);
            BinaryPrimitives.WriteInt32LittleEndian(dst[8..],p.Bytes);
            Convert.FromHexString(p.Hash).CopyTo(dst[12..]);
        }
        return f;
    }
    public static PoeticValueManifest Decode(byte[] frame,PoeticCheckpoint core)
    {
        if(frame.Length>ManifestLimit)throw new InvalidDataException("V inventory limit.");
        var v=RootsBinaryFrame.Read(frame,ManifestType);var b=v.Core;
        if(b.Length<56||!v.Extensions.IsEmpty)throw new InvalidDataException("V inventory header.");
        int count=BinaryPrimitives.ReadInt32LittleEndian(b[52..]);
        if(count is <1 or >MaxPages||b.Length!=56+44*count)throw new InvalidDataException("V inventory count.");
        var pages=new PoeticValuePage[count];
        for(int i=0;i<count;i++){
            var p=b.Slice(56+44*i,44);
            pages[i]=new(BinaryPrimitives.ReadInt32LittleEndian(p),BinaryPrimitives.ReadInt32LittleEndian(p[4..]),
                BinaryPrimitives.ReadInt32LittleEndian(p[8..]),Convert.ToHexString(p[12..]).ToLowerInvariant());
        }
        var m=new PoeticValueManifest(new Guid(b[..16],true),BinaryPrimitives.ReadInt32LittleEndian(b[16..]),
            Convert.ToHexString(b.Slice(20,32)).ToLowerInvariant(),pages);
        Validate(m,core);return m;
    }
    public static string ManifestDigest(PoeticValueManifest m,PoeticCheckpoint core)=>Hash(Encode(m,core));
    public static byte[] VerifyBytes(PoeticValuePage page,byte[] data)
    {
        if(data.Length!=page.Bytes||Hash(data)!=page.Hash)throw new InvalidDataException("V page digest or length.");
        return data;
    }
    public static byte[] EncodePage(PoeticValueManifest m,PoeticValuePage p,byte[] data)
    {
        VerifyBytes(p,data);
        byte[] f=RootsBinaryFrame.Allocate(PageType,32+data.Length);var b=f.AsSpan(20);
        m.Run.TryWriteBytes(b,true,out _);BinaryPrimitives.WriteInt32LittleEndian(b[16..],m.Revision);
        BinaryPrimitives.WriteInt32LittleEndian(b[20..],p.Layer);BinaryPrimitives.WriteInt32LittleEndian(b[24..],p.Page);
        BinaryPrimitives.WriteInt32LittleEndian(b[28..],p.Bytes);data.CopyTo(b[32..]);return f;
    }
    public static byte[] DecodePage(PoeticValueManifest m,PoeticValuePage p,byte[] f)
    {
        if(f.Length>DataLimit)throw new InvalidDataException("V data limit.");
        var v=RootsBinaryFrame.Read(f,PageType);var b=v.Core;
        if(b.Length!=32+p.Bytes||!v.Extensions.IsEmpty||new Guid(b[..16],true)!=m.Run||
            BinaryPrimitives.ReadInt32LittleEndian(b[16..])!=m.Revision||
            BinaryPrimitives.ReadInt32LittleEndian(b[20..])!=p.Layer||
            BinaryPrimitives.ReadInt32LittleEndian(b[24..])!=p.Page||
            BinaryPrimitives.ReadInt32LittleEndian(b[28..])!=p.Bytes)
            throw new InvalidDataException("V page correlation.");
        return VerifyBytes(p,b[32..].ToArray());
    }
}
