// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Security.Cryptography;
using System.Text.Json;

namespace Wds.Roots.Api.Lotus;

// Local numerical memory of a Lotus. The journal remains authoritative;
// this cache may be discarded at any time without losing an instruction.
// Never reuse merely because two prompts are semantically similar.
public sealed class CognitiveKvStore(string root)
{
    public const long StorageLimit=2L*1024*1024*1024;
    public const int EntryLimit=16;
    const int ManifestLimit=16*1024*1024;
    static readonly JsonSerializerOptions Json=new(JsonSerializerDefaults.Web);
    sealed record Snapshot(string Address,string Profile,Guid RequestId,Guid Generation,
        PoeticCheckpoint Core,PoeticValueManifest Pages,DateTimeOffset Stored);
    public sealed record Staged(PoeticIndex? Index,int Tokens,long Bytes,string Reason);
    public sealed record Retained(int Tokens,long Bytes,int Pages);
    string Scope(string address)=>Path.Combine(root,CognitiveLotusAddress.Parse(address).Id.ToString("N"));
    static string GenerationPath(string scope,Guid generation)=>Path.Combine(scope,generation.ToString("N"));
    static string Pointer(string scope)=>Path.Combine(scope,"current.json");
    static string CorePath(string generation)=>Path.Combine(generation,"state-1.bin");

    static Snapshot? Read(string scope)
    {
        string file=Pointer(scope);
        if(!File.Exists(file))return null;
        if(new FileInfo(file).Length>ManifestLimit)throw new InvalidDataException("Retained KV manifest limit.");
        var m=JsonSerializer.Deserialize<Snapshot>(File.ReadAllText(file),Json)
            ??throw new InvalidDataException("Retained KV manifest.");
        if(m.Generation==Guid.Empty||m.RequestId==Guid.Empty||!PoeticCache.IsDigest(m.Profile)||
            m.Core==null||m.Pages==null)throw new InvalidDataException("Retained KV identity.");
        PoeticCache.Validate(m.Core);PoeticValuePages.Validate(m.Pages,m.Core);
        return m;
    }
    public static bool ExactPrefix(ReadOnlySpan<int> previous,ReadOnlySpan<int> next)=>
        previous.Length>0&&previous.Length<=next.Length&&next[..previous.Length].SequenceEqual(previous);

    // Stream the exact expected byte count, verify before native import.
    // Copy only declared .bin pages, never the old GPU .meta registry,
    // page requests, or any path provided by the remote requester.
    static async Task CopyVerified(string source,string target,long bytes,string digest,CancellationToken ct)
    {
        using var input=new FileStream(source,FileMode.Open,FileAccess.Read,FileShare.Read,128*1024,true);
        if(input.Length!=bytes)throw new InvalidDataException("Retained KV length mismatch.");
        using var output=new FileStream(target,FileMode.CreateNew,FileAccess.Write,FileShare.None,128*1024,true);
        using var hash=IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        byte[] buffer=new byte[128*1024];long count=0;
        while(true){
            int n=await input.ReadAsync(buffer.AsMemory(),ct);if(n==0)break;
            count+=n;if(count>bytes)throw new InvalidDataException("Retained KV length changed.");
            hash.AppendData(buffer,0,n);await output.WriteAsync(buffer.AsMemory(0,n),ct);
        }
        if(count!=bytes||!string.Equals(Convert.ToHexString(hash.GetHashAndReset()),digest,StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Retained KV digest mismatch.");
        await output.FlushAsync(ct);
    }
    static async Task CopyState(string source,string target,PoeticCheckpoint core,PoeticValueManifest pages,CancellationToken ct)
    {
        await CopyVerified(source,target,core.Bytes,core.Digest,ct);
        PoeticProvider.EnsurePrivate(PoeticValuePages.DirectoryFor(target));
        foreach(var p in pages.Pages){
            ct.ThrowIfCancellationRequested();
            await CopyVerified(PoeticValuePages.PathFor(source,p),PoeticValuePages.PathFor(target,p),p.Bytes,p.Hash,ct);
        }
    }
    static void DeleteDirectory(string path)
    {
        try{if(Directory.Exists(path))Directory.Delete(path,true);}
        catch(Exception e) when(e is IOException or UnauthorizedAccessException){}
    }
    static void DeleteFile(string path)
    {
        try{if(File.Exists(path))File.Delete(path);}
        catch(Exception e) when(e is IOException or UnauthorizedAccessException){}
    }
    static bool CacheError(Exception e)=>e is IOException or InvalidDataException or UnauthorizedAccessException or
        JsonException or ArgumentException or InvalidOperationException;

    public async Task<Staged> TryStageAsync(CognitiveTurn turn,string profile,Guid run,int[] prefix,string destination,CancellationToken ct)
    {
        string scope=Scope(turn.Info.Address);
        bool copying=false;
        try{
            ct.ThrowIfCancellationRequested();
            var m=Read(scope);
            if(m==null)return new(null,0,0,"No retained checkpoint.");
            if(m.Address!=turn.Info.Address||m.Profile!=profile)
                return new(null,0,0,"Retained checkpoint belongs to a different Lotus or model profile.");
            if(!turn.History.Any(e=>e.Kind=="Output"&&e.RequestId==m.RequestId))
                return new(null,0,0,"Retained checkpoint has no accepted prior output in this journal.");
            string source=CorePath(GenerationPath(scope,m.Generation));
            int[] old=PoeticCache.ReadSlotTokens(source);
            if(old.Length!=m.Core.Tokens||!ExactPrefix(old,prefix))
                return new(null,0,0,"Retained tokens are not an exact prefix of the new working context.");
            if(File.Exists(destination)||Directory.Exists(PoeticValuePages.DirectoryFor(destination)))
                throw new InvalidOperationException("Native scratch destination already exists.");
            copying=true;
            await CopyState(source,destination,m.Core,m.Pages,ct);
            if(!PoeticCache.ReadSlotTokens(destination).SequenceEqual(old))
                throw new InvalidDataException("Retained native tokens changed.");
            // A checkpoint's serialized bytes are independent of the outer
            // run ID. Bind the verified core to the new local revision one.
            var rebound=m.Core with{Run=run,Revision=1,Parent=PoeticCache.EmptyDigest};
            PoeticCache.Validate(rebound);
            return new(new PoeticIndex(rebound,destination),old.Length,m.Core.Bytes+m.Pages.Bytes,"Verified exact-prefix checkpoint.");
        }catch(Exception e) when(CacheError(e)){
            if(copying){DeleteFile(destination);DeleteDirectory(PoeticValuePages.DirectoryFor(destination));}
            return new(null,0,0,"Retained checkpoint unavailable or invalid ("+e.GetType().Name+").");
        }catch{
            if(copying){DeleteFile(destination);DeleteDirectory(PoeticValuePages.DirectoryFor(destination));}
            throw;
        }
    }

    public void Discard(string address)
    {
        string scope=Scope(address);
        DeleteFile(Pointer(scope));
        DeleteDirectory(scope);
    }

    // Call only after the matching output is durably recorded in the Lotus.
    // The previous committed generation stays readable until the pointer to
    // the fully verified new generation is atomically published.
    public async Task<Retained> PublishAsync(CognitiveTurn turn,string profile,PoeticIndex index,PoeticValueManifest pages,CancellationToken ct)
    {
        PoeticCache.Validate(index.Manifest);PoeticValuePages.Validate(pages,index.Manifest);
        if(!PoeticCache.IsDigest(profile)||PoeticCache.ReadSlotTokens(index.FilePath).Length!=index.Manifest.Tokens)
            throw new InvalidDataException("Retained KV profile or token mismatch.");
        string scope=Scope(turn.Info.Address);
        PoeticProvider.EnsurePrivate(root);PoeticProvider.EnsurePrivate(scope);
        Guid generation=Guid.NewGuid();
        string dir=GenerationPath(scope,generation);PoeticProvider.EnsurePrivate(dir);
        bool published=false;
        try{
            await CopyState(index.FilePath,CorePath(dir),index.Manifest,pages,ct);
            ct.ThrowIfCancellationRequested();
            PoeticProvider.Atomic(Pointer(scope),new Snapshot(turn.Info.Address,profile,turn.Instruction.RequestId,generation,
                index.Manifest,pages,DateTimeOffset.UtcNow));
            published=true;
            Prune(scope);
            return new(index.Manifest.Tokens,index.Manifest.Bytes+pages.Bytes,pages.Pages.Length);
        }finally{if(!published)DeleteDirectory(dir);}
    }

    // Only our GUID-named generations/scopes. Discard obsolete and
    // crash-left generations, then evict least recently published caches.
    // This never touches the Lotus journals or another node's directory.
    void Prune(string keep)
    {
        try{
            var entries=new List<(string Scope,long Bytes,DateTimeOffset Stored)>();
            foreach(string scope in Directory.EnumerateDirectories(root)){
                if(!Guid.TryParseExact(Path.GetFileName(scope),"N",out _))continue;
                Snapshot? m=null;
                try{m=Read(scope);}catch(Exception e) when(CacheError(e)){}
                foreach(string dir in Directory.EnumerateDirectories(scope)){
                    if(Guid.TryParseExact(Path.GetFileName(dir),"N",out var id)&&id!=(m?.Generation??Guid.Empty))
                        DeleteDirectory(dir);
                }
                if(m!=null)entries.Add((scope,m.Core.Bytes+m.Pages.Bytes,m.Stored));
            }
            long bytes=entries.Sum(e=>e.Bytes);int count=entries.Count;
            foreach(var e in entries.OrderBy(e=>e.Stored)){
                if(bytes<=StorageLimit&&count<=EntryLimit)break;
                if(string.Equals(e.Scope,keep,StringComparison.OrdinalIgnoreCase))continue;
                DeleteFile(Pointer(e.Scope));DeleteDirectory(e.Scope);bytes-=e.Bytes;count--;
            }
        }catch(Exception e) when(CacheError(e)){}
    }
}
