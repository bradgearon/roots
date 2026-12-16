using System.Diagnostics;
using System.Globalization;
using System.Text;

namespace Wds.Roots.Api.Models;

public enum EarlyLlamaGraphMode { Compare, Reuse }

/// <summary>Explicit trusted local llama.cpp/Vulkan configuration. Use the
/// patched b11960 Roots Vulkan engine and the original unmodified GGUF
/// and RootsMap, never an RCT compact package. Prompt reuse is scoped
/// to the exact plain completion prompt and supported graph architecture.</summary>
public sealed record EarlyLlamaGraphRequest(
    string Engine, string Model, string Map, string Prompt, int Port,
    string ApiKey, int GpuLayers, EarlyLlamaGraphMode Mode = EarlyLlamaGraphMode.Compare,
    int Context = 2048, int Threads = 20, int ThreadsBatch = 24,
    int StorageDepth = 8, int StorageChunkKiB = 65536, int StorageInflightMiB = 512);

public static class EarlyLlamaGraphApi
{
    // Caller owns model-server process lifetime and readiness, and submits
    // the exact known plain completion after ready. The engine checks all
    // early graph / KV eligibility and falls back on a cache miss.
    public static ProcessStartInfo CreateStartInfo(EarlyLlamaGraphRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (!OperatingSystem.IsWindows()) throw new PlatformNotSupportedException("Roots Vulkan array ingress is Windows-only.");
        if (request.Mode is not (EarlyLlamaGraphMode.Compare or EarlyLlamaGraphMode.Reuse)
            || request.Port is < 1024 or > 65535 || request.GpuLayers is < 1 or > 256
            || request.Context is < 256 or > 131072 || request.Threads is < 1 or > 128
            || request.ThreadsBatch is < 1 or > 128 || string.IsNullOrWhiteSpace(request.ApiKey)
            || request.ApiKey.Any(char.IsWhiteSpace) || string.IsNullOrWhiteSpace(request.Prompt)
            || Encoding.UTF8.GetByteCount(request.Prompt)>16384
            || request.StorageDepth is < 2 or > 32 || request.StorageDepth%2!=0
            || request.StorageChunkKiB is < 64 or > 65536 || request.StorageChunkKiB%64!=0
            || request.StorageInflightMiB is < 64 or > 2048
            || (long)request.StorageDepth*request.StorageChunkKiB>(long)request.StorageInflightMiB*1024)
            throw new ArgumentException("Invalid early llama graph request.", nameof(request));
        string engine=Path.GetFullPath(request.Engine), model=Path.GetFullPath(request.Model), map=Path.GetFullPath(request.Map);
        foreach (string path in new[]{engine,model,map})
            if (!File.Exists(path)) throw new FileNotFoundException("Early llama input",path);
        // Native RootsMap parser validates all shard extents and the
        // original file binding. Reject RCT masks at the public boundary.
        using (var reader = new StreamReader(map))
        {
            var header=(reader.ReadLine()??"").Split(' ',StringSplitOptions.RemoveEmptyEntries);
            if(header.Length!=5||header[0]!="ROOTS_STRIPE_1"||
               !long.TryParse(header[1],NumberStyles.None,CultureInfo.InvariantCulture,out long bytes)||
               bytes!=new FileInfo(model).Length)
                throw new InvalidDataException("Early llama requires an original RootsMap of this GGUF.");
        }
        var start=new ProcessStartInfo(engine){WorkingDirectory=Path.GetDirectoryName(engine)!,UseShellExecute=false,CreateNoWindow=true};
        foreach (string arg in new[]{"-m",model,"--device","Vulkan0","-ngl",N(request.GpuLayers),
            "--split-mode","none","--main-gpu","0","--fit","off","--load-mode","mmap","--no-warmup",
            "--ctx-size",N(request.Context),"--parallel","1","-b","256","-ub","128","--cache-ram","0",
            "--spec-type","none","--sleep-idle-seconds","-1","--host","127.0.0.1","--port",N(request.Port),
            "--api-key",request.ApiKey,"--no-webui","--threads",N(request.Threads),"--threads-batch",N(request.ThreadsBatch)})
            start.ArgumentList.Add(arg);
        // No ambient request-specific flags, alternate map or unqualified
        // storage path can override the explicit application selection.
        foreach(string key in start.Environment.Keys.Where(k=>k.StartsWith("WDS_NVME_",StringComparison.OrdinalIgnoreCase)
                ||k.StartsWith("WDS_LLAMA_",StringComparison.OrdinalIgnoreCase)).ToArray())
            start.Environment.Remove(key);
        foreach(string flag in new[]{"WDS_LLAMA_VULKAN_BAR","WDS_NVME_GPU_PUBLICATION","WDS_NVME_GPU_PUBLICATION_FAST",
            "WDS_NVME_GPU_PUBLICATION_CACHE","WDS_NVME_SECTOR_LAYOUT","WDS_NVME_STREAM","WDS_NVME_PACK_SECTORS",
            "WDS_NVME_COALESCE","WDS_NVME_DEVICE_LOCAL","WDS_NVME_ROOTSMAP_HOST","WDS_NVME_ROOTSMAP_CPU",
            "WDS_NVME_SHARED_STORAGE","WDS_NVME_PARALLEL_HOST","WDS_NVME_LOAD_LAYER_ORDER","WDS_NVME_LOAD_LAYER_FINE",
            "WDS_NVME_EARLY_RANGE_ACQUIRE","WDS_NVME_EARLY_ASYNC_ACQUIRE","WDS_NVME_EARLY_EMBEDDING",
            "WDS_NVME_EARLY_QKV","WDS_NVME_EARLY_LAYER","WDS_NVME_EARLY_CHAIN","WDS_NVME_EARLY_GPU_LAYER",
            "WDS_NVME_EARLY_GPU_CHAIN","WDS_NVME_EARLY_GPU_FUSED","WDS_NVME_EARLY_GPU_RESIDENT","WDS_NVME_EARLY_GPU_WORKER"})
            start.Environment[flag]="1";
        start.Environment["WDS_LLAMA_DIRECTSTORAGE"]="0";
        start.Environment["WDS_LLAMA_DIRECTSTORAGE_FINAL"]="0";
        start.Environment["WDS_LLAMA_VULKAN_BAR_VERIFY"]="0";
        start.Environment["WDS_NVME_SERVER_POOL_MIB"]="0";
        start.Environment["WDS_NVME_ROOTSMAP"]=map;
        start.Environment["WDS_NVME_ROOTSMAP_MODEL"]=model;
        start.Environment["WDS_NVME_EARLY_PROMPT"]=request.Prompt;
        start.Environment["WDS_NVME_STRIPED_SCHEDULE"]="adaptive";
        start.Environment["WDS_NVME_QUEUE_DEPTH"]=N(request.StorageDepth);
        start.Environment["WDS_NVME_CHUNK_KIB"]=N(request.StorageChunkKiB);
        start.Environment["WDS_NVME_INFLIGHT_MIB"]=N(request.StorageInflightMiB);
        start.Environment["GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"]="1";
        if(request.Mode==EarlyLlamaGraphMode.Compare){
            start.Environment["WDS_NVME_EARLY_LAYER_COMPARE"]="1";
            start.Environment["WDS_NVME_EARLY_QKV_REUSE"]="1";
        }else{
            start.Environment["WDS_NVME_EARLY_PREFIX_REUSE"]="1";
            start.Environment["WDS_NVME_EARLY_GPU_CHAIN_REUSE"]="1";
            start.Environment["WDS_NVME_EARLY_PREFIX_COMPACT"]="1";
        }
        return start;
    }
    private static string N(int value)=>value.ToString(CultureInfo.InvariantCulture);
}
