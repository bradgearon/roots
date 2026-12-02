// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
namespace Wds.Roots.Api.Lotus;

// A shared, bounded, content-addressed host cache. Authorization is supplied
// by the owning Lotus session: both peers must opt in and re-arm each run.
// Physical VRAM residency remains process-local; these verified bytes are
// reusable by later authorized agents without another network transfer.
public sealed class PoeticPageRetention
{
    public const long MaxBytes=512L*1024*1024;
    public const int MaxFiles=16384;
    public static readonly TimeSpan Lifetime=TimeSpan.FromHours(24);
    public static string Root=>Path.Combine(PoeticProvider.DirectoryPath,"retained-pages");
    readonly string scope;
    readonly long limit;
    long bytes;
    int files;

    public PoeticPageRetention(string root,string profile,string peer,long limit=MaxBytes)
    {
        if(!PoeticCache.IsDigest(profile)||!PoeticCache.IsDigest(peer)||
            limit<=0||limit>MaxBytes)throw new ArgumentException("Invalid retained page scope.");
        this.limit=limit;
        PoeticProvider.EnsurePrivate(root);
        var entries=new DirectoryInfo(root).EnumerateFiles("*.page",new EnumerationOptions{
            RecurseSubdirectories=true,AttributesToSkip=FileAttributes.ReparsePoint,IgnoreInaccessible=false
        }).OrderBy(f=>f.LastWriteTimeUtc).ToArray();
        var cutoff=DateTime.UtcNow-Lifetime;
        foreach(var f in entries){
            if(f.LastWriteTimeUtc<cutoff||f.Length<=0||f.Length>PoeticValuePages.MaxPageBytes)f.Delete();
            else{bytes+=f.Length;files++;}
        }
        foreach(var f in entries){
            if(bytes<=limit&&files<=MaxFiles)break;
            f.Refresh();if(!f.Exists)continue;
            long size=f.Length;f.Delete();bytes-=size;files--;
        }
        var modelScope=Path.Combine(root,profile);
        scope=Path.Combine(modelScope,peer);
        PoeticProvider.EnsurePrivate(modelScope);PoeticProvider.EnsurePrivate(scope);
    }
    string FileFor(PoeticValuePage p){
        if(!PoeticCache.IsDigest(p.Hash)||p.Bytes<=0||p.Bytes>PoeticValuePages.MaxPageBytes)
            throw new ArgumentException("Invalid retained page identity.");
        return Path.Combine(scope,FormattableString.Invariant($"{p.Hash}-{p.Bytes}.page"));
    }
    void Remove(FileInfo f){
        if(!f.Exists)return;
        long size=f.Length;f.Delete();bytes=Math.Max(0,bytes-size);files=Math.Max(0,files-1);
    }
    public async Task<byte[]?> TryReadAsync(PoeticValuePage p,CancellationToken ct)
    {
        var f=new FileInfo(FileFor(p));
        if(!f.Exists)return null;
        if(f.Length!=p.Bytes||f.LastWriteTimeUtc<DateTime.UtcNow-Lifetime){Remove(f);return null;}
        try{return PoeticValuePages.VerifyBytes(p,await File.ReadAllBytesAsync(f.FullName,ct));}
        catch(InvalidDataException){Remove(f);return null;}
    }
    public async Task StoreAsync(PoeticValuePage p,byte[] data,CancellationToken ct)
    {
        PoeticValuePages.VerifyBytes(p,data);
        string path=FileFor(p);
        if(File.Exists(path)||bytes+p.Bytes>limit||files>=MaxFiles)return;
        string temp=path+"."+Guid.NewGuid().ToString("N")+".tmp";
        try{
            await File.WriteAllBytesAsync(temp,data,ct);
            File.Move(temp,path);bytes+=p.Bytes;files++;
        }finally{if(File.Exists(temp))File.Delete(temp);}
    }
}
