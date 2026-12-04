// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

// Owner-local exact numerical state only. Never restore using a filename,
// approximate model family, or operator-declared profile alone.
internal sealed record DevelopmentRetainedCache(string Deployment,PoeticCheckpoint Manifest);
internal static class DevelopmentNativeCache
{
    sealed record Asset(string Path,long Length,long Modified,string Digest);
    static readonly JsonSerializerOptions Json=new(JsonSerializerDefaults.Web);
    internal static async Task<string> FingerprintAsync(PoeticProvider settings,string profile,bool thinking,CancellationToken ct)
    {
        string engine=Path.GetFullPath(settings.EnginePath),model=Path.GetFullPath(settings.ModelPath);
        var libraries=Directory.EnumerateFiles(Path.GetDirectoryName(engine)!)
            .Where(p=>Path.GetExtension(p).Equals(".dll",StringComparison.OrdinalIgnoreCase)||
                Path.GetFileName(p).Contains(".so",StringComparison.OrdinalIgnoreCase)||
                Path.GetExtension(p).Equals(".dylib",StringComparison.OrdinalIgnoreCase)).Take(129).ToArray();
        if(libraries.Length>128)throw new IOException("Native deployment library limit.");
        var files=new[]{engine,model}.Concat(libraries).Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal).ToArray();
        var assets=new List<Asset>();
        long bytes=0;
        foreach(string path in files){
            ct.ThrowIfCancellationRequested();
            var info=new FileInfo(path);
            if(!info.Exists||(info.Attributes&FileAttributes.ReparsePoint)!=0)throw new IOException("Native asset unavailable or linked.");
            long length=info.Length,modified=info.LastWriteTimeUtc.Ticks;
            bytes=checked(bytes+length);
            if(bytes>64L*1024*1024*1024)throw new IOException("Native deployment fingerprint byte limit.");
            await using var stream=new FileStream(path,FileMode.Open,FileAccess.Read,FileShare.Read,1024*1024,true);
            var hash=Convert.ToHexString(await SHA256.HashDataAsync(stream,ct)).ToLowerInvariant();
            info.Refresh();
            if(info.Length!=length||info.LastWriteTimeUtc.Ticks!=modified)throw new IOException("Native asset changed during fingerprint.");
            assets.Add(new(path,length,modified,hash));
        }
        var descriptor=new {schema="roots.development.exact-local.v1",profile,thinking,settings.GpuLayers,
            os=RuntimeInformation.OSDescription,architecture=RuntimeInformation.ProcessArchitecture.ToString(),
            cuda=Environment.GetEnvironmentVariable("CUDA_VISIBLE_DEVICES"),assets};
        return Convert.ToHexString(SHA256.HashData(JsonSerializer.SerializeToUtf8Bytes(descriptor,Json))).ToLowerInvariant();
    }
    internal static void Commit(string metadata,string deployment,PoeticCheckpoint manifest)
    {
        PoeticCache.Validate(manifest);
        if(!PoeticCache.IsDigest(deployment))throw new ArgumentException("Native deployment digest.");
        PoeticProvider.Atomic(metadata,new DevelopmentRetainedCache(deployment,manifest));
    }
    internal static async Task<(PoeticCheckpoint Manifest,int[] Tokens)> ReadAsync(string metadata,string state,
        Guid run,string deployment,CancellationToken ct)
    {
        if(!File.Exists(metadata)||new FileInfo(metadata).Length>1024*1024||!File.Exists(state))
            throw new IOException("Retained numerical state unavailable.");
        var saved=JsonSerializer.Deserialize<DevelopmentRetainedCache>(File.ReadAllText(metadata),Json)
            ??throw new InvalidDataException("Retained numerical metadata.");
        PoeticCache.Validate(saved.Manifest);
        if(saved.Deployment!=deployment||saved.Manifest.Run!=run||saved.Manifest.Revision!=1)
            throw new InvalidDataException("Retained numerical deployment identity changed.");
        int[] tokens=PoeticCache.ReadSlotTokens(state);
        if(tokens.Length!=saved.Manifest.Tokens)throw new InvalidDataException("Retained token count.");
        var verified=await PoeticCache.IndexAsync(state,run,1,tokens.Length,PoeticCache.EmptyDigest,ct);
        if(verified.Manifest.Digest!=saved.Manifest.Digest||verified.Manifest.Bytes!=saved.Manifest.Bytes||
            !verified.Manifest.Blocks.SequenceEqual(saved.Manifest.Blocks))
            throw new InvalidDataException("Retained numerical bytes changed.");
        return(saved.Manifest,tokens);
    }
}
