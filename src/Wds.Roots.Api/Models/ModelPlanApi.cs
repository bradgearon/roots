using System.Diagnostics;
using System.Globalization;
using System.Text.Json;

namespace Wds.Roots.Api.Models;

public sealed record StorageArrayEndpoint(string Directory, int Weight = 1);

/// <summary>Trusted local model preparation request. Auto preserves the original
/// GGUF arithmetic; selecting rct explicitly authorizes an approximate conversion.</summary>
public sealed record ModelPlanRequest(string Model, string Cache, string Format = "auto",
    string Goal = "total", string? Engine = null, string? Probe = null, string? Map = null,
    string? DeviceUuid = null, StorageArrayEndpoint[]? Endpoints = null,
    int Context = 1024, int Tokens = 32, int Matrices = 20, int Workers = 2,
    string? Planner = null, string Python = "python",
    string Prompt = "Write a short C++ hello world.", int? GpuLayers = null, string Coverage = "ffn", bool BenchmarkQ6Rax = false,
    string Encoder = "cpu", string? TileVerify = null, int CpuShare = 10, string Qualification = "quick", string RaxPolicy = "auto", string StoragePolicy = "auto",
    string? Name = null, bool ResidentCompile = false, int ResidentMib = 9216, int MinColdTps = 25,
    double AdaptiveError = .16, int? EncodeThreads = null, int? RefinePasses = null);

public sealed record PreparedModelPlan(string Python, string Planner, string Profile,
    string Format, bool Reused)
{
    public ProcessStartInfo CreateStartInfo(string? prompt = null, int? tokens = null,
        string? map = null, string rax = "plan", string? selection = null, string? host = null)
    {
        if (tokens is < 1 or > 1024) throw new ArgumentOutOfRangeException(nameof(tokens));
        if (rax is not ("plan" or "off" or "all" or "q6")) throw new ArgumentException("Invalid RAX route.", nameof(rax));
        if (selection is not (null or "gpu@auto+workers" or "gpu@auto+elastic+workers")) throw new ArgumentException("Invalid RCT worker selection.", nameof(selection));
        if (Format!="rct" && (map is not null || selection is not null || host is not null || rax is not ("plan" or "off"))) throw new ArgumentException("Explicit ingress, worker or RAX route requires RCT.");
        var start = new ProcessStartInfo(Python) {
            UseShellExecute = false,
            WorkingDirectory = Path.GetDirectoryName(Planner)!
        };
        foreach (string arg in new[] { Planner, "run", "--plan", Profile })
            start.ArgumentList.Add(arg);
        if (prompt is not null) {
            if (string.IsNullOrWhiteSpace(prompt)) throw new ArgumentException("Empty prompt.", nameof(prompt));
            start.ArgumentList.Add("--prompt");start.ArgumentList.Add(prompt);
        }
        if (tokens.HasValue) {
            start.ArgumentList.Add("--tokens");
            start.ArgumentList.Add(tokens.Value.ToString(CultureInfo.InvariantCulture));
        }
        if (map is not null) { start.ArgumentList.Add("--map");start.ArgumentList.Add(Path.GetFullPath(map)); }
        if (rax!="plan") { start.ArgumentList.Add("--rax");start.ArgumentList.Add(rax); }
        if (selection is not null) { start.ArgumentList.Add("--selection");start.ArgumentList.Add(selection); }
        if (host is not null) { start.ArgumentList.Add("--host");start.ArgumentList.Add(Path.GetFullPath(host)); }
        return start;
    }

    /// <summary>Run the authenticated retained RCT API through the same local launcher as RAX.
    /// Worker mode is opt-in and requires native qualification on the target machine.</summary>
    public ProcessStartInfo CreateRctServiceStartInfo(string host, string? map = null,
        int port = 18083, int context = 512, int threads = 20, int threadsBatch = 24,
        string rax = "all", string selection = "gpu@auto+elastic+workers")
    {
        if (Format!="rct" || port is < 1024 or > 65535 || context is < 512 or > 8192 ||
            threads is < 1 or > 128 || threadsBatch is < 1 or > 128 ||
            rax is not ("all" or "off" or "q6" or "plan") ||
            selection is not ("gpu@auto+workers" or "gpu@auto+elastic+workers"))
            throw new ArgumentException("Invalid retained RCT service policy.");
        var start=new ProcessStartInfo(Python){UseShellExecute=false,WorkingDirectory=Path.GetDirectoryName(Planner)!};
        foreach(var arg in new[]{Planner,"serve","--plan",Profile,"--host",Path.GetFullPath(host),
            "--selection",selection=="gpu@auto+workers"?"gpu@auto+elastic+workers":selection,"--rax",rax,"--port",port.ToString(CultureInfo.InvariantCulture),
            "--context",context.ToString(CultureInfo.InvariantCulture),"--threads",threads.ToString(CultureInfo.InvariantCulture),
            "--threads-batch",threadsBatch.ToString(CultureInfo.InvariantCulture),"--auth","auto"})
            start.ArgumentList.Add(arg);
        if(map is not null){start.ArgumentList.Add("--map");start.ArgumentList.Add(Path.GetFullPath(map));}
        return start;
    }
}

/// <summary>Local retained RAX session using the same host and transport as the RAX HTTP service.
/// The host admits only its qualified expert catalog; this is not an RCT archive conversion.</summary>
public sealed record RaxResidentModelRequest(string Model, string? Host = null,
    string Selection = "gpu@auto+elastic+workers", int GpuLayers = 30,
    int Context = 512, int Threads = 20, int ThreadsBatch = 24,
    string? Planner = null, string Python = "python");

public sealed record LocalModelServiceRequest(string Model, string? Cache = null, string? Host = null,
    int Port = 18083, int? Context = null, int? Threads = null, int? ThreadsBatch = null,
    bool Raw = false, bool RequireApiKey = false, string? Planner = null, string Python = "python");

public static partial class ModelOptimizationApi
{
    // The same name resolver and service selection used by roots serve.
    // No PowerShell dependency; native backend availability is platform-specific.
    public static ProcessStartInfo CreateModelServiceStartInfo(LocalModelServiceRequest request)
    {
        if (string.IsNullOrWhiteSpace(request.Model) || request.Port is < 1024 or > 65535 ||
            request.Threads is < 1 or > 128 || request.ThreadsBatch is < 1 or > 128)
            throw new ArgumentException("Invalid local model service request.");
        string planner = FindPlanner(request.Planner);
        var start = new ProcessStartInfo(request.Python) { UseShellExecute = false,
            WorkingDirectory = Path.GetDirectoryName(planner)! };
        void Add(string flag, string value) { start.ArgumentList.Add(flag); start.ArgumentList.Add(value); }
        string N(int value) => value.ToString(CultureInfo.InvariantCulture);
        start.ArgumentList.Add(planner); start.ArgumentList.Add("serve"); start.ArgumentList.Add(request.Model);
        Add("--port", N(request.Port)); Add("--auth", request.RequireApiKey ? "key" : "none");
        if (request.Raw) start.ArgumentList.Add("--raw");
        if (request.Cache is not null) Add("--cache", Path.GetFullPath(request.Cache));
        if (request.Host is not null) Add("--host", Path.GetFullPath(request.Host));
        if (request.Context.HasValue) Add("--context", N(request.Context.Value));
        if (request.Threads.HasValue) Add("--threads", N(request.Threads.Value));
        if (request.ThreadsBatch.HasValue) Add("--threads-batch", N(request.ThreadsBatch.Value));
        return start;
    }

    public static ProcessStartInfo CreateRaxResidentStartInfo(RaxResidentModelRequest request,
        string? prompt = null, int tokens = 128, bool interactive = false,
        int? benchmark = null, string promptMode = "chat")
    {
        ArgumentNullException.ThrowIfNull(request);
        if (request.GpuLayers is < 1 or > 256 || request.Context is < 128 or > 131072 ||
            request.Threads is < 1 or > 128 || request.ThreadsBatch is < 1 or > 128 ||
            tokens is < 1 or > 1024 || benchmark is < 1 or > 20 ||
            string.IsNullOrWhiteSpace(request.Selection) ||
            promptMode is not ("raw" or "chat" or "formatted") ||
            (interactive && (prompt is not null || benchmark.HasValue)))
            throw new ArgumentException("Invalid retained RAX execution policy.", nameof(request));
        string planner = FindPlanner(request.Planner);
        string model = Path.GetFullPath(request.Model);
        if (!File.Exists(model)) throw new FileNotFoundException("GGUF model",model);
        var start = new ProcessStartInfo(request.Python) {
            UseShellExecute=false, WorkingDirectory=Path.GetDirectoryName(planner)!
        };
        void Add(string key,string value){start.ArgumentList.Add(key);start.ArgumentList.Add(value);}
        string N(int n)=>n.ToString(CultureInfo.InvariantCulture);
        start.ArgumentList.Add(planner);start.ArgumentList.Add("run");
        Add("--model",model);Add("--selection",request.Selection);
        Add("--gpu-layers",N(request.GpuLayers));Add("--context",N(request.Context));
        Add("--threads",N(request.Threads));Add("--threads-batch",N(request.ThreadsBatch));
        Add("--tokens",N(tokens));Add("--prompt-mode",promptMode);
        if(request.Host is not null)Add("--host",Path.GetFullPath(request.Host));
        if(prompt is not null)Add("--prompt",prompt);
        if(interactive)start.ArgumentList.Add("--interactive");
        if(benchmark.HasValue)Add("--benchmark",N(benchmark.Value));
        return start;
    }

    private static string FindPlanner(string? configured)
    {
        configured = string.IsNullOrWhiteSpace(configured)
            ? Environment.GetEnvironmentVariable("ROOTS_MODEL_PLANNER") : configured;
        if (!string.IsNullOrWhiteSpace(configured)) {
            string path = Path.GetFullPath(configured);
            if (File.Exists(path)) return path;
            throw new FileNotFoundException("Roots model planner", path);
        }
        foreach (string root in new[] { AppContext.BaseDirectory, Directory.GetCurrentDirectory() }) {
            var directory = new DirectoryInfo(root);
            for (int i = 0; i < 8 && directory is not null; i++, directory = directory.Parent) {
                string candidate = Path.Combine(directory.FullName, "scripts", "roots-model.py");
                if (File.Exists(candidate)) return candidate;
            }
        }
        throw new FileNotFoundException("Configure ROOTS_MODEL_PLANNER or ModelPlanRequest.Planner.");
    }

    /// <summary>Prepare a model from GGUF, optionally build a qualified RCT
    /// package, and persist the selected physical GPU and execution route.</summary>
    public static Task<PreparedModelPlan> CompileAsync(string model, string cache, string name,
        int residentMib = 9216, int minColdTps = 25, int workers = 2, int? encodeThreads = null,
        CancellationToken cancellationToken = default) =>
        PrepareAsync(new ModelPlanRequest(model, cache, Format: "rct", Goal: "decode", Context: 2048,
            Tokens: 128, Matrices: 2048, Workers: workers, Coverage: "projections", Encoder: "cuda",
            Qualification: "none", Name: name, ResidentCompile: true, ResidentMib: residentMib,
            MinColdTps: minColdTps, EncodeThreads: encodeThreads), cancellationToken);

    public static async Task<PreparedModelPlan> PrepareAsync(ModelPlanRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        string planner = FindPlanner(request.Planner);
        string source = Path.GetFullPath(request.Model), cache = Path.GetFullPath(request.Cache);
        if (!File.Exists(source)) throw new FileNotFoundException("GGUF model", source);
        if (request.ResidentCompile && (request.Format!="rct" || request.GpuLayers.HasValue || request.Qualification is not ("none" or "full")))
            throw new ArgumentException("Resident compilation requires RCT, automatic placement and either compile-only or full qualification.", nameof(request));
        if (request.Format is not ("auto" or "gguf" or "rct") ||
            request.Goal is not ("startup" or "decode" or "total") ||
            request.Context is < 512 or > 8192 || request.Tokens is < 16 or > 1024 ||
            request.Matrices is < 1 or > 2048 || request.Workers is < 1 or > 6 ||
            request.GpuLayers is < 1 or > 256 || (request.Format=="rct" && request.GpuLayers==1) ||
            request.Coverage is not ("ffn" or "projections") ||
            request.Encoder is not ("cpu" or "cuda") ||
            (request.TileVerify is not null && request.TileVerify is not ("none" or "full" or "gpu")) ||
            request.CpuShare is < 0 or > 50 || request.Qualification is not ("none" or "quick" or "full") ||
            request.RaxPolicy is not ("auto" or "off" or "all" or "q6") ||
            request.StoragePolicy is not ("auto" or "array" or "mapped") ||
            string.IsNullOrWhiteSpace(request.Prompt))
            throw new ArgumentException("Invalid model plan policy.", nameof(request));
        var start = new ProcessStartInfo(request.Python) {
            UseShellExecute = false, CreateNoWindow = true,
            WorkingDirectory = Path.GetDirectoryName(planner)!,
            RedirectStandardOutput = true, RedirectStandardError = true,
            StandardOutputEncoding = System.Text.Encoding.UTF8,
            StandardErrorEncoding = System.Text.Encoding.UTF8
        };
        void Add(string key, string value) { start.ArgumentList.Add(key);start.ArgumentList.Add(value); }
        string N(int n) => n.ToString(CultureInfo.InvariantCulture);
        start.ArgumentList.Add(planner);start.ArgumentList.Add(request.ResidentCompile ? "compile" : "prepare");
        if(request.Name is not null)Add("--name",request.Name);
        if(request.ResidentCompile){
            Add("--resident-mib",N(request.ResidentMib));Add("--min-cold-tps",N(request.MinColdTps));
            Add("--adaptive-error",request.AdaptiveError.ToString(CultureInfo.InvariantCulture));
        }
        if(request.EncodeThreads.HasValue)Add("--encode-threads",N(request.EncodeThreads.Value));
        if(request.RefinePasses.HasValue)Add("--refine-passes",N(request.RefinePasses.Value));
        Add("--model",source);Add("--cache",cache);Add("--format",request.Format);Add("--goal",request.Goal);
        Add("--context",N(request.Context));Add("--tokens",N(request.Tokens));
        Add("--matrices",N(request.Matrices));Add("--workers",N(request.Workers));Add("--prompt",request.Prompt);
        Add("--coverage",request.Coverage);Add("--rax",request.BenchmarkQ6Rax?"q6":request.RaxPolicy);
        Add("--storage",request.StoragePolicy);
        Add("--encoder",request.Encoder);Add("--cpu-share",N(request.CpuShare));Add("--qualification",request.Qualification);
        if(request.TileVerify is not null) Add("--tile-verify",request.TileVerify);
        if (request.Engine is not null) Add("--engine",Path.GetFullPath(request.Engine));
        if (request.Probe is not null) Add("--probe",Path.GetFullPath(request.Probe));
        if (request.Map is not null) Add("--map",Path.GetFullPath(request.Map));
        if (request.DeviceUuid is not null) Add("--device",request.DeviceUuid);
        if (request.GpuLayers.HasValue) Add("--layers",N(request.GpuLayers.Value));
        var endpoints=request.Endpoints ?? [];
        if(endpoints.Length>16)throw new ArgumentException("Too many storage endpoints.",nameof(request));
        foreach(var endpoint in endpoints) {
            if(endpoint.Weight is < 1 or > 1000000)throw new ArgumentException("Invalid storage endpoint weight.",nameof(request));
            Add("--cache-channel",Path.GetFullPath(endpoint.Directory));start.ArgumentList.Add(N(endpoint.Weight));
        }
        using var process = new Process { StartInfo = start };
        cancellationToken.ThrowIfCancellationRequested();
        if (!process.Start()) throw new InvalidOperationException("Could not start Roots model planner.");
        var output=process.StandardOutput.ReadToEndAsync();
        var errors=process.StandardError.ReadToEndAsync();
        try { await process.WaitForExitAsync(cancellationToken).ConfigureAwait(false); }
        catch(OperationCanceledException) {
            try { if(!process.HasExited)process.Kill(entireProcessTree:true); } catch(InvalidOperationException) { }
            await process.WaitForExitAsync().ConfigureAwait(false);
            await Task.WhenAll(output,errors).ConfigureAwait(false);
            throw;
        }
        string stdout=await output.ConfigureAwait(false),stderr=await errors.ConfigureAwait(false);
        if(process.ExitCode!=0)throw new InvalidOperationException($"Roots model planning failed ({process.ExitCode}): {stderr}");
        const string prefix="roots_model_plan=";
        string receipt=stdout.Split('\n').Select(s=>s.TrimEnd('\r')).Single(s=>s.StartsWith(prefix,StringComparison.Ordinal));
        using var json=JsonDocument.Parse(receipt[prefix.Length..]);
        var root=json.RootElement;
        string profile=Path.GetFullPath(root.GetProperty("path").GetString() ?? throw new InvalidDataException("Missing model plan."));
        string relative=Path.GetRelativePath(cache,profile);
        if(Path.IsPathRooted(relative)||relative==".."||relative.StartsWith(".."+Path.DirectorySeparatorChar,StringComparison.Ordinal)||!File.Exists(profile))
            throw new InvalidDataException("Model plan outside configured cache.");
        string format=root.GetProperty("format").GetString() ?? "";
        if(format!=(request.Format=="auto"?"gguf":request.Format))throw new InvalidDataException("Model format mismatch.");
        return new PreparedModelPlan(request.Python,planner,profile,format,root.GetProperty("reused").GetBoolean());
    }
}
