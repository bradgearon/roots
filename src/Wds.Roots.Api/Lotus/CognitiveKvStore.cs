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
    const int RevisionLimit=8;
    static readonly JsonSerializerOptions Json=new(JsonSerializerDefaults.Web);
    sealed record Snapshot(string Address,string Profile,Guid RequestId,Guid Generation,
        PoeticCheckpoint Core,PoeticValueManifest Pages,DateTimeOffset Stored,int Format=0,int[]? TokenIds=null);
    public sealed record Staged(PoeticIndex? Index,int Tokens,long Bytes,string Reason);
    public sealed record Retained(int Tokens,long Bytes,int Pages,long WrittenBytes=0,long ReusedBytes=0,int WrittenBlobs=0,int ReusedBlobs=0);
    string Scope(string address)=>Path.Combine(root,CognitiveLotusAddress.Parse(address).Id.ToString("N"));
    static string GenerationPath(string scope,Guid generation)=>Path.Combine(scope,generation.ToString("N"));
    static string Pointer(string scope)=>Path.Combine(scope,"current.json");
    static string CorePath(string generation)=>Path.Combine(generation,"state-1.bin");

    static Snapshot? Read(string scope)=>ReadManifest(Pointer(scope));
    static Snapshot? ReadManifest(string file)
    {
        if(!File.Exists(file))return null;
        if(new FileInfo(file).Length>ManifestLimit)throw new InvalidDataException("Retained KV manifest limit.");
        var m=JsonSerializer.Deserialize<Snapshot>(File.ReadAllText(file),Json)
            ??throw new InvalidDataException("Retained KV manifest.");
        if(m.Generation==Guid.Empty||m.RequestId==Guid.Empty||!PoeticCache.IsDigest(m.Profile)||
            m.Core==null||m.Pages==null)throw new InvalidDataException("Retained KV identity.");
        PoeticCache.Validate(m.Core);PoeticValuePages.Validate(m.Pages,m.Core);
        if(m.Format is not (0 or 1)||m.Format==1&&(m.TokenIds==null||m.TokenIds.Length!=m.Core.Tokens||m.TokenIds.Any(t=>t<0)))
            throw new InvalidDataException("Retained KV storage format.");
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
    // Each Lotus owns its private content-addressed blob namespace. The
    // numerical core is split at the existing content-defined boundaries;
    // K/V pages are stored by exact SHA-256 and length, independently of
    // their revision, layer or position. Only manifests carry those roles.
    static string BlobDir(string scope)=>Path.Combine(scope,"blobs");
    static string BlobPath(string scope,string hash,int bytes)
    {
        if(!PoeticCache.IsDigest(hash)||bytes<=0||bytes>PoeticValuePages.MaxPageBytes)
            throw new InvalidDataException("Invalid retained blob identity.");
        return Path.Combine(BlobDir(scope),hash+"-"+bytes.ToString(System.Globalization.CultureInfo.InvariantCulture)+".blob");
    }
    static IEnumerable<(string Hash,int Bytes)> BlobRefs(Snapshot m)=>
        m.Core.Blocks.Select(b=>(b.Hash,b.Length)).Concat(m.Pages.Pages.Select(p=>(p.Hash,p.Bytes)));
    static string RevisionFile(string scope,Guid generation)=>Path.Combine(scope,"rev-"+generation.ToString("N")+".json");
    static string HashBytes(byte[] bytes)=>Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();
    static async Task<byte[]> ReadBlob(string path,int bytes,string hash,CancellationToken ct)
    {
        using var f=new FileStream(path,FileMode.Open,FileAccess.Read,FileShare.Read,128*1024,true);
        if(f.Length!=bytes)throw new InvalidDataException("Retained blob size mismatch.");
        var data=new byte[bytes];await f.ReadExactlyAsync(data,ct);
        if(HashBytes(data)!=hash)throw new InvalidDataException("Retained blob digest mismatch.");
        return data;
    }
    sealed class WriteStats
    {
        public long Written,Reused;
        public int NewBlobs,ReusedBlobs;
    }
    static async Task StoreBlob(string scope,byte[] data,string hash,WriteStats stats,CancellationToken ct)
    {
        if(HashBytes(data)!=hash)throw new InvalidDataException("Native export blob digest mismatch.");
        string path=BlobPath(scope,hash,data.Length);
        if(File.Exists(path)){
            try{
                await ReadBlob(path,data.Length,hash,ct);
                stats.Reused+=data.Length;stats.ReusedBlobs++;return;
            }catch(InvalidDataException){
                // Repair a damaged local blob only with freshly verified
                // bytes of the same identity. Publish atomically below.
            }
        }
        string temporary=path+"."+Guid.NewGuid().ToString("N")+".tmp";
        try{
            using(var output=new FileStream(temporary,FileMode.CreateNew,FileAccess.Write,FileShare.None,128*1024,true)){
                await output.WriteAsync(data,ct);output.Flush(true);
            }
            File.Move(temporary,path,true);
            stats.Written+=data.Length;stats.NewBlobs++;
        }finally{DeleteFile(temporary);}
    }
    static async Task StoreState(string scope,PoeticIndex index,PoeticValueManifest pages,WriteStats stats,CancellationToken ct)
    {
        PoeticProvider.EnsurePrivate(BlobDir(scope));
        using var input=new FileStream(index.FilePath,FileMode.Open,FileAccess.Read,FileShare.Read,128*1024,true);
        if(input.Length!=index.Manifest.Bytes)throw new InvalidDataException("Native core changed.");
        using var full=IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach(var block in index.Manifest.Blocks){
            var data=new byte[block.Length];await input.ReadExactlyAsync(data,ct);
            full.AppendData(data);await StoreBlob(scope,data,block.Hash,stats,ct);
        }
        if(Convert.ToHexString(full.GetHashAndReset()).ToLowerInvariant()!=index.Manifest.Digest)
            throw new InvalidDataException("Native core digest mismatch.");
        foreach(var page in pages.Pages){
            var data=await ReadBlob(PoeticValuePages.PathFor(index.FilePath,page),page.Bytes,page.Hash,ct);
            await StoreBlob(scope,data,page.Hash,stats,ct);
        }
    }
    static async Task AssembleState(string scope,Snapshot m,string target,CancellationToken ct)
    {
        using(var output=new FileStream(target,FileMode.CreateNew,FileAccess.Write,FileShare.None,128*1024,true)){
            using var full=IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            foreach(var block in m.Core.Blocks){
                byte[] data=await ReadBlob(BlobPath(scope,block.Hash,block.Length),block.Length,block.Hash,ct);
                full.AppendData(data);await output.WriteAsync(data,ct);
            }
            if(Convert.ToHexString(full.GetHashAndReset()).ToLowerInvariant()!=m.Core.Digest)
                throw new InvalidDataException("Reassembled core digest mismatch.");
            await output.FlushAsync(ct);
        }
        PoeticProvider.EnsurePrivate(PoeticValuePages.DirectoryFor(target));
        foreach(var page in m.Pages.Pages){
            var data=await ReadBlob(BlobPath(scope,page.Hash,page.Bytes),page.Bytes,page.Hash,ct);
            await File.WriteAllBytesAsync(PoeticValuePages.PathFor(target,page),data,ct);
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
            int[] old=m.Format==1?m.TokenIds!:PoeticCache.ReadSlotTokens(source);
            if(old.Length!=m.Core.Tokens||!ExactPrefix(old,prefix))
                return new(null,0,0,"Retained tokens are not an exact prefix of the new working context.");
            if(File.Exists(destination)||Directory.Exists(PoeticValuePages.DirectoryFor(destination)))
                throw new InvalidOperationException("Native scratch destination already exists.");
            copying=true;
            if(m.Format==1)await AssembleState(scope,m,destination,ct);
            else await CopyState(source,destination,m.Core,m.Pages,ct);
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
        int[] tokens=PoeticCache.ReadSlotTokens(index.FilePath);
        var stats=new WriteStats();
        await StoreState(scope,index,pages,stats,ct);
        ct.ThrowIfCancellationRequested();
        var snapshot=new Snapshot(turn.Info.Address,profile,turn.Instruction.RequestId,generation,index.Manifest,pages,DateTimeOffset.UtcNow,1,tokens);
        // The revision is immutable; publish current only once all blobs
        // are verified. A failed publication leaves the prior head usable.
        PoeticProvider.Atomic(RevisionFile(scope,generation),snapshot);
        PoeticProvider.Atomic(Pointer(scope),snapshot);
        Prune(scope);
        return new(index.Manifest.Tokens,index.Manifest.Bytes+pages.Bytes,pages.Pages.Length,
            stats.Written,stats.Reused,stats.NewBlobs,stats.ReusedBlobs);
    }

    static IEnumerable<string> ScopeDirectories(string root)=>Directory.EnumerateDirectories(root)
        .Where(p=>Guid.TryParseExact(Path.GetFileName(p),"N",out _));
    static long DiskBytes(string scope)=>new DirectoryInfo(scope).EnumerateFiles("*",new EnumerationOptions{
        RecurseSubdirectories=true,AttributesToSkip=FileAttributes.ReparsePoint
    }).Sum(f=>f.Length);
    static List<(string Path,Snapshot State)> Revisions(string scope)
    {
        var result=new List<(string Path,Snapshot State)>();
        foreach(string file in Directory.EnumerateFiles(scope,"rev-*.json")){
            string name=Path.GetFileNameWithoutExtension(file);
            if(!Guid.TryParseExact(name[4..],"N",out var id))continue;
            try{
                var m=ReadManifest(file);
                if(m!=null&&m.Format==1&&m.Generation==id)result.Add((file,m));
                else DeleteFile(file);
            }catch(Exception e) when(CacheError(e)){DeleteFile(file);}
        }
        return result.OrderByDescending(x=>x.State.Stored).ToList();
    }
    static void Collect(string scope,Snapshot current,int retain)
    {
        var revisions=Revisions(scope);
        int historical=0;
        var live=new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        void Mark(Snapshot m){
            if(m.Format==1)foreach(var (hash,bytes) in BlobRefs(m))live.Add(BlobPath(scope,hash,bytes));
        }
        Mark(current);
        foreach(var rev in revisions){
            if(rev.State.Generation==current.Generation){Mark(rev.State);continue;}
            if(historical++<retain){Mark(rev.State);continue;}
            DeleteFile(rev.Path);
            // If deletion failed, preserve the referenced blobs.
            if(File.Exists(rev.Path))Mark(rev.State);
        }
        string dir=BlobDir(scope);
        if(Directory.Exists(dir))foreach(string file in Directory.EnumerateFiles(dir)){
            if(file.EndsWith(".tmp",StringComparison.OrdinalIgnoreCase)||
                file.EndsWith(".blob",StringComparison.OrdinalIgnoreCase)&&!live.Contains(file))DeleteFile(file);
        }
        // Legacy generations are removed only after a new manifest has
        // become current. Keep the active legacy checkpoint during upgrade.
        foreach(string child in Directory.EnumerateDirectories(scope)){
            if(Guid.TryParseExact(Path.GetFileName(child),"N",out var id)&&(current.Format!=0||id!=current.Generation))
                DeleteDirectory(child);
        }
    }

    // Count actual stored bytes (not summed logical revision sizes). Keep
    // the current head, remove older manifests and unreferenced blobs
    // first, then evict least recently published Lotus caches.
    void Prune(string keep)
    {
        try{
            var entries=new List<(string Scope,Snapshot State)>();
            foreach(string scope in ScopeDirectories(root)){
                Snapshot? m=null;
                try{m=Read(scope);}catch(Exception e) when(CacheError(e)){}
                if(m==null){DeleteDirectory(scope);continue;}
                Collect(scope,m,RevisionLimit-1);
                entries.Add((scope,m));
            }
            long bytes=entries.Sum(e=>DiskBytes(e.Scope));int count=entries.Count;
            if(bytes>StorageLimit){
                foreach(var entry in entries.OrderBy(e=>e.State.Stored)){
                    long before=DiskBytes(entry.Scope);
                    Collect(entry.Scope,entry.State,0);
                    bytes-=before-DiskBytes(entry.Scope);
                    if(bytes<=StorageLimit)break;
                }
            }
            foreach(var e in entries.OrderBy(e=>e.State.Stored)){
                if(bytes<=StorageLimit&&count<=EntryLimit)break;
                if(string.Equals(e.Scope,keep,StringComparison.OrdinalIgnoreCase))continue;
                long before=DiskBytes(e.Scope);DeleteDirectory(e.Scope);
                if(!Directory.Exists(e.Scope)){bytes-=before;count--;}
            }
        }catch(Exception e) when(CacheError(e)){}
    }
}
