using System.Diagnostics;
using System.Globalization;
using System.Text.Json;

namespace Wds.Roots.Api.Models;

/// <summary>Local trusted model configuration. Never accept an executable or
/// filesystem path from an unauthenticated network request.</summary>
public sealed record ModelOptimizationRequest(
    string Engine, string Package, string Cache, string? Map = null, int[]? LaneWeights = null);

public sealed record OptimizedModel(string Engine, string Profile, bool Reused)
{
    // All storage/runtime flags are owned by the native persisted profile.
    public ProcessStartInfo CreateStartInfo(string? prompt = null, int context = 1024, int tokens = 128)
    {
        if (context is < 512 or > 8192 || tokens is < 1 or > 2048)
            throw new ArgumentOutOfRangeException(nameof(context));
        var start = new ProcessStartInfo(Engine) {
            WorkingDirectory = Path.GetDirectoryName(Engine)!,
            UseShellExecute = false
        };
        start.ArgumentList.Add("--optimized-profile");
        start.ArgumentList.Add(Profile);
        start.ArgumentList.Add("--speed");
        start.ArgumentList.Add("--ctx");
        start.ArgumentList.Add(context.ToString(CultureInfo.InvariantCulture));
        start.ArgumentList.Add("--tokens");
        start.ArgumentList.Add(tokens.ToString(CultureInfo.InvariantCulture));
        if (prompt is null) start.ArgumentList.Add("--interactive");
        else {
            if (string.IsNullOrWhiteSpace(prompt)) throw new ArgumentException("Prompt is empty.", nameof(prompt));
            start.ArgumentList.Add("--prompt");
            start.ArgumentList.Add(prompt);
        }
        return start;
    }
}

public static partial class ModelOptimizationApi
{
    /// <summary>Prepare once, then reuse by source manifest, map and placement
    /// identity. The native loader independently verifies weights at execution.</summary>
    public static async Task<OptimizedModel> PrepareAsync(ModelOptimizationRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        string engine = Path.GetFullPath(request.Engine);
        string package = Path.GetFullPath(request.Package);
        string cache = Path.GetFullPath(request.Cache);
        if (!File.Exists(engine)) throw new FileNotFoundException("RCT executable", engine);
        if (!File.Exists(Path.Combine(package, "package.rct")))
            throw new FileNotFoundException("RCT package manifest", package);
        string map = string.IsNullOrWhiteSpace(request.Map) ? "auto" : Path.GetFullPath(request.Map);
        if (map != "auto" && !File.Exists(map)) throw new FileNotFoundException("RootsMap", map);
        int[] weights = request.LaneWeights?.ToArray() ?? [];
        if (weights.Length > 16 || weights.Any(w => w is < 1 or > 1000000))
            throw new ArgumentException("Invalid RootsMap lane weights.", nameof(request));
        var start = new ProcessStartInfo(engine) {
            WorkingDirectory = Path.GetDirectoryName(engine)!,
            UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardOutput = true, RedirectStandardError = true,
            StandardOutputEncoding = System.Text.Encoding.UTF8,
            StandardErrorEncoding = System.Text.Encoding.UTF8
        };
        foreach (string arg in new[] {"optimize-package", package, cache, map}) start.ArgumentList.Add(arg);
        foreach (int weight in weights) start.ArgumentList.Add(weight.ToString(CultureInfo.InvariantCulture));
        using var process = new Process { StartInfo = start };
        cancellationToken.ThrowIfCancellationRequested();
        if (!process.Start()) throw new InvalidOperationException("Could not start model optimizer.");
        var stdout = process.StandardOutput.ReadToEndAsync();
        var stderr = process.StandardError.ReadToEndAsync();
        try { await process.WaitForExitAsync(cancellationToken).ConfigureAwait(false); }
        catch (OperationCanceledException) {
            try { if (!process.HasExited) process.Kill(entireProcessTree: true); }
            catch (InvalidOperationException) { }
            await process.WaitForExitAsync().ConfigureAwait(false);
            await Task.WhenAll(stdout, stderr).ConfigureAwait(false);
            throw;
        }
        string output = await stdout.ConfigureAwait(false), errors = await stderr.ConfigureAwait(false);
        if (process.ExitCode != 0)
            throw new InvalidOperationException($"Model optimization failed ({process.ExitCode}): {errors}");
        const string prefix = "rct_optimize_ready=yes reused=";
        string line = output.Split('\n').Select(s => s.TrimEnd('\r'))
            .Single(s => s.StartsWith(prefix, StringComparison.Ordinal));
        int at = line.IndexOf(" profile=", StringComparison.Ordinal);
        if (at < prefix.Length) throw new InvalidDataException("Missing optimizer profile.");
        string reused = line[prefix.Length..at];
        if (reused is not ("yes" or "no")) throw new InvalidDataException("Invalid optimizer reuse state.");
        string profile = JsonSerializer.Deserialize<string>(line[(at+9)..])
            ?? throw new InvalidDataException("Invalid optimizer profile path.");
        profile = Path.GetFullPath(profile);
        string relative = Path.GetRelativePath(cache, profile);
        if (Path.IsPathRooted(relative) || relative == ".." ||
            relative.StartsWith(".." + Path.DirectorySeparatorChar, StringComparison.Ordinal) ||
            !File.Exists(profile)) throw new InvalidDataException("Optimizer profile not inside configured cache.");
        return new(engine, profile, reused == "yes");
    }
}
