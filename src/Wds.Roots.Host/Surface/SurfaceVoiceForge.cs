// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Diagnostics;
using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Threading.Channels;

namespace Wds.Roots.Host;

// A trusted speech provider submits one clean, speaker-resolved sample per
// application/character. No diarization or speaker identification is implied.
// All inference, Forge lookup, and preview generation occur off the audio path.
internal sealed class SurfaceVoiceForge : IAsyncDisposable
{
    public sealed record Observation(string ApplicationKey, string SpeakerKey, byte[]? Pcm);
    public sealed record Status(string BindingKey, string State, JsonElement? Voice = null, string? Error = null);
    private sealed record Job(string Key, byte[]? Pcm);
    private readonly object gate = new();
    private readonly Dictionary<string, Status> states = new(StringComparer.Ordinal);
    private readonly Channel<Job> jobs = Channel.CreateBounded<Job>(new BoundedChannelOptions(4)
    {
        SingleReader = true, SingleWriter = false, FullMode = BoundedChannelFullMode.Wait
    });
    private readonly CancellationTokenSource stop = new();
    private readonly HttpClient http;
    private readonly Task runner;
    private readonly string python, worker, modelDir, revision, device, localSecret;
    private Process? child;
    private Task? stderrDrain;

    private SurfaceVoiceForge(string python, string worker, string modelDir, string revision,
        string device, string localSecret, string forgeToken, int port)
    {
        this.python = python; this.worker = worker; this.modelDir = modelDir;
        this.revision = revision; this.device = device; this.localSecret = localSecret;
        http = new HttpClient(new HttpClientHandler { AllowAutoRedirect = false, UseProxy = false })
        {
            BaseAddress = new Uri($"http://127.0.0.1:{port}/api/forge/v1/stars/voice/"),
            Timeout = Timeout.InfiniteTimeSpan, MaxResponseContentBufferSize = 32 * 1024
        };
        http.DefaultRequestHeaders.Add("X-Forge-Token", forgeToken);
        runner = Task.Run(RunAsync);
    }

    private static bool Hex(string? s, int length) => s != null && s.Length == length &&
        s.All(c => c is >= '0' and <= '9' or >= 'a' and <= 'f');

    public static SurfaceVoiceForge? TryCreate(string localSecret)
    {
        if (Environment.GetEnvironmentVariable("ROOTS_VOICE_FORGE_ENABLED") != "1") return null;
        try
        {
            string Required(string name) => Environment.GetEnvironmentVariable(name)
                ?? throw new InvalidOperationException("Missing voice Forge configuration.");
            string python = Required("ROOTS_TIMBRE_PYTHON");
            string worker = Required("ROOTS_TIMBRE_WORKER");
            string model = Required("ROOTS_TIMBRE_MODEL_DIR");
            string revision = Required("ROOTS_TIMBRE_REVISION");
            string tokenPath = Required("ROOTS_VOICE_FORGE_TOKEN_FILE");
            string device = Environment.GetEnvironmentVariable("ROOTS_TIMBRE_DEVICE") ?? "cpu";
            int port = int.Parse(Environment.GetEnvironmentVariable("ROOTS_VOICE_FORGE_PORT") ?? "8102");
            if (new[] { python, worker, tokenPath }.Any(p => !Path.IsPathFullyQualified(p) || !File.Exists(p)) ||
                !Path.IsPathFullyQualified(model) || !File.Exists(Path.Combine(model, "config.json")) ||
                !Hex(revision, 40) || Path.GetFileName(Path.TrimEndingDirectorySeparator(model)) != revision ||
                device is not ("cpu" or "cuda:0") || port is < 1024 or > 65535)
                throw new ArgumentException("Invalid voice Forge configuration.");
            string forgeToken = File.ReadAllText(tokenPath).Trim();
            if (!Hex(forgeToken, 64)) throw new ArgumentException("Invalid Forge token.");
            return new(python, worker, model, revision, device, localSecret, forgeToken, port);
        }
        catch (Exception)
        {
            Console.Error.WriteLine("Surface voice Forge disabled: invalid local configuration.");
            return null; // Never make translation startup depend on the optional service.
        }
    }

    private static bool ValidLabel(string? value) => !string.IsNullOrWhiteSpace(value) &&
        value.Length <= 128 && !value.Any(char.IsControl);

    public Status? Submit(Observation request)
    {
        if (!ValidLabel(request.ApplicationKey) || !ValidLabel(request.SpeakerKey) ||
            (request.Pcm != null && (request.Pcm.Length is < 160000 or > 480000 || request.Pcm.Length % 2 != 0)))
            throw new ArgumentException("Expected stable application/speaker keys and optional 5-15s mono PCM16 at 16kHz.");
        // The provider supplies an application namespace and character/track ID.
        // No raw source name, speaker key or captured audio goes to Six Stars.
        byte[] source = JsonSerializer.SerializeToUtf8Bytes(new[] { request.ApplicationKey, request.SpeakerKey });
        string key = Convert.ToHexString(HMACSHA256.HashData(Encoding.UTF8.GetBytes(localSecret), source)).ToLowerInvariant();
        lock (gate)
        {
            if (stop.IsCancellationRequested) return null;
            if (states.TryGetValue(key, out var existing) && existing.State is "queued" or "working" or "ready")
                return existing;
            if (states.Count >= 128 && !states.ContainsKey(key))
            {
                string? evict = states.Values.FirstOrDefault(x => x.State is not ("queued" or "working"))?.BindingKey;
                if (evict == null) return null;
                states.Remove(evict);
            }
            if (!jobs.Writer.TryWrite(new(key, request.Pcm))) return null;
            var status = new Status(key, "queued");
            states[key] = status;
            return status;
        }
    }

    public Status? Get(string key)
    {
        if (!Hex(key, 64)) throw new ArgumentException("Invalid binding key.");
        lock (gate) return states.GetValueOrDefault(key);
    }

    private void Set(Status state) { lock (gate) states[state.BindingKey] = state; }

    private async Task RunAsync()
    {
        try
        {
            await foreach (var job in jobs.Reader.ReadAllAsync(stop.Token))
            {
                Set(new(job.Key, "working"));
                try
                {
                    using var deadline = CancellationTokenSource.CreateLinkedTokenSource(stop.Token);
                    deadline.CancelAfter(TimeSpan.FromMinutes(10));
                    var ct = deadline.Token;
                    var prior = await LookupAsync(job.Key, ct);
                    if (prior.HasValue) { Set(new(job.Key, "ready", prior)); continue; }
                    if (job.Pcm == null) { Set(new(job.Key, "unbound")); continue; }
                    string prompt = await AnalyzeAsync(job.Pcm, ct);
                    // The loopback Forge accepts a bounded, Content-Length request.
                    using var body = new StringContent(JsonSerializer.Serialize(
                        new { bindingKey = job.Key, designPrompt = prompt, timbreRevision = revision }),
                        Encoding.UTF8, "application/json");
                    using var response = await http.PostAsync(
                        new Uri(http.BaseAddress!.AbsoluteUri.TrimEnd('/')), body, ct);
                    response.EnsureSuccessStatusCode();
                    Set(new(job.Key, "ready", await ReadVoiceAsync(response, job.Key, ct)));
                }
                catch (OperationCanceledException) when (stop.IsCancellationRequested) { break; }
                catch (Exception)
                {
                    // A later observation can retry. Never emit source audio or model output in diagnostics.
                    StopWorker();
                    Set(new(job.Key, "failed", Error: "voice_forge_unavailable"));
                }
                finally { if (job.Pcm != null) Array.Clear(job.Pcm); }
            }
        }
        catch (OperationCanceledException) { }
        finally
        {
            StopWorker();
            while (jobs.Reader.TryRead(out var pending))
                if (pending.Pcm != null) Array.Clear(pending.Pcm);
        }
    }

    private async Task<JsonElement?> LookupAsync(string key, CancellationToken ct)
    {
        using var response = await http.GetAsync(key, ct);
        if (response.StatusCode == HttpStatusCode.NotFound) return null;
        response.EnsureSuccessStatusCode();
        return await ReadVoiceAsync(response, key, ct);
    }

    private static async Task<JsonElement> ReadVoiceAsync(HttpResponseMessage response, string key, CancellationToken ct)
    {
        using var doc = JsonDocument.Parse(await response.Content.ReadAsByteArrayAsync(ct));
        var root = doc.RootElement;
        if (root.GetProperty("starId").GetString() != "forged-" + key ||
            root.GetProperty("voiceId").GetString() != "forged-" + key ||
            root.GetProperty("source").GetString() != "synthetic-voice-design" ||
            root.GetProperty("voiceOnly").GetBoolean() != true ||
            root.GetProperty("active").GetBoolean() != false ||
            !Path.IsPathFullyQualified(root.GetProperty("voiceCloneAudioFile").GetString() ?? "") ||
            string.IsNullOrWhiteSpace(root.GetProperty("voiceCloneRefText").GetString()))
            throw new InvalidDataException("Invalid Forge result.");
        return root.Clone();
    }

    private async Task<string> AnalyzeAsync(byte[] pcm, CancellationToken ct)
    {
        if (child == null || child.HasExited)
        {
            StopWorker();
            var start = new ProcessStartInfo(python)
            {
                UseShellExecute = false, CreateNoWindow = true,
                RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true
            };
            foreach (string arg in new[] { "-u", worker, "--model-dir", modelDir, "--revision", revision, "--device", device })
                start.ArgumentList.Add(arg);
            start.Environment["HF_HUB_OFFLINE"] = "1";
            start.Environment["TRANSFORMERS_OFFLINE"] = "1";
            child = Process.Start(start) ?? throw new InvalidOperationException("Timbre worker unavailable.");
            stderrDrain = DrainAsync(child.StandardError);
        }
        // Persistent worker loads once, lazily; request-level deadlines cannot
        // block renderer callbacks, and a failed process is never reused.
        string payload = JsonSerializer.Serialize(new { pcm });
        await child.StandardInput.WriteLineAsync(payload.AsMemory(), ct);
        await child.StandardInput.FlushAsync(ct);
        string? line = await child.StandardOutput.ReadLineAsync(ct);
        if (line == null || line.Length > 8192) throw new InvalidDataException("Timbre response.");
        using var doc = JsonDocument.Parse(line);
        if (!doc.RootElement.GetProperty("ok").GetBoolean()) throw new InvalidDataException("Timbre unavailable.");
        string prompt = doc.RootElement.GetProperty("designPrompt").GetString() ?? "";
        if (prompt.Length is < 1 or > 512 || !prompt.All(c => char.IsAsciiLetterOrDigit(c) || c is ' ' or ',' or '.' or '-'))
            throw new InvalidDataException("Timbre acoustic description.");
        return prompt;
    }

    private static async Task DrainAsync(StreamReader stream)
    {
        try { while (await stream.ReadLineAsync() != null) { } }
        catch (IOException) { } catch (ObjectDisposedException) { }
    }

    private void StopWorker()
    {
        if (child == null) return;
        try { if (!child.HasExited) { child.Kill(entireProcessTree: true); child.WaitForExit(2000); } }
        catch (Exception) { }
        child.Dispose();
        child = null;
        stderrDrain = null;
    }

    public async ValueTask DisposeAsync()
    {
        lock (gate) { stop.Cancel(); jobs.Writer.TryComplete(); }
        try { await runner; }
        finally { http.Dispose(); stop.Dispose(); }
    }
}
