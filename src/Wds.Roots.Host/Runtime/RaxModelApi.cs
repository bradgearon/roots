using System.Diagnostics;
using System.Net.Http.Headers;
using System.Text.Json;

namespace Wds.Roots.Host.Runtime;

/// <summary>Opt-in retained model API. Owns the Python loopback adapter
/// and its native model child via the existing process job. The
/// translation service and remote Axon authorization are unchanged.</summary>
internal static class RaxModelApi
{
    private static string Setting(string key, string fallback) =>
        Environment.GetEnvironmentVariable(key) is { Length: > 0 } value ? value : fallback;

    private static string Number(string key, int fallback, int min, int max)
    {
        if (!int.TryParse(Setting(key, fallback.ToString(System.Globalization.CultureInfo.InvariantCulture)), out int n) ||
            n < min || n > max)
            throw new ArgumentException($"Invalid {key}.");
        return n.ToString(System.Globalization.CultureInfo.InvariantCulture);
    }

    internal static async Task<ManagedModelProcess?> StartConfiguredAsync(string root, HttpClient readiness, CancellationToken token)
    {
        string? model = Environment.GetEnvironmentVariable("ROOTS_RAX_MODEL");
        if (string.IsNullOrWhiteSpace(model)) return null;
        string key = Environment.GetEnvironmentVariable("ROOTS_RESIDENT_API_KEY") ?? "";
        if (string.IsNullOrWhiteSpace(key))
            throw new InvalidOperationException("Set ROOTS_RESIDENT_API_KEY before enabling the RAX model API.");
        model = Path.GetFullPath(model, root);
        string exe = Path.GetFullPath(Setting("ROOTS_RAX_HOST_EXE", "build/rax-live/Release/roots-rax-host.exe"), root);
        string adapter = Path.Combine(root, "native", "memory-fabric", "serve-gemma-native.py");
        foreach (string file in new[] { model, exe, adapter })
            if (!File.Exists(file)) throw new FileNotFoundException("RAX model API input not found", file);
        string port = Number("ROOTS_RAX_PORT", 18083, 1024, 65535);
        RuntimePort.EnsureAvailable(int.Parse(port));
        string instance = Guid.NewGuid().ToString("N");
        var start = new ProcessStartInfo(Setting("ROOTS_RAX_PYTHON", "python")) { WorkingDirectory = root };
        foreach (string arg in new[] { adapter, "--backend", "rax", "--exe", exe, "--gguf", model,
            "--selection", Setting("ROOTS_RAX_SELECTION", "26-29@auto+workers"),
            "--gpu-layers", Number("ROOTS_RAX_GPU_LAYERS", 20, 1, 256),
            "--context", Number("ROOTS_RAX_CONTEXT", 512, 128, 131072),
            "--threads", Number("ROOTS_RAX_THREADS", 20, 1, 128),
            "--threads-batch", Number("ROOTS_RAX_THREADS_BATCH", 24, 1, 128),
            "--port", port, "--instance", instance })
            start.ArgumentList.Add(arg);
        var process = ManagedModelProcess.Start(start, line => Console.WriteLine("[RAX] " + line), "RAX model API");
        try
        {
            string endpoint = $"http://127.0.0.1:{port}";
            await process.WaitUntilReadyAsync(async ct =>
            {
                using var request = new HttpRequestMessage(HttpMethod.Get, endpoint + "/health");
                request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", key);
                try
                {
                    using var response = await readiness.SendAsync(request, ct);
                    if (!response.IsSuccessStatusCode) return false;
                    using var json = JsonDocument.Parse(await response.Content.ReadAsStringAsync(ct));
                    var data = json.RootElement;
                    return data.TryGetProperty("instance", out var id) && id.GetString() == instance &&
                        data.TryGetProperty("backend", out var backend) && backend.GetString() == "rax" &&
                        data.TryGetProperty("exact_startup_logits", out var exact) && exact.TryGetInt64(out long n) && n > 0;
                }
                catch (HttpRequestException) { return false; }
                catch (TaskCanceledException) when (!ct.IsCancellationRequested) { return false; }
            }, TimeSpan.FromMinutes(5), token);
            Console.WriteLine($"RAX model API ready at {endpoint}; owner PID {process.ProcessId}.");
            return process;
        }
        catch
        {
            await process.DisposeAsync();
            throw;
        }
    }
}
