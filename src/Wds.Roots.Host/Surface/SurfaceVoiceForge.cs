// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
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
    private readonly string tokenPath, localSecret;

    private SurfaceVoiceForge(string tokenPath, string localSecret, int port)
    {
        this.tokenPath = tokenPath; this.localSecret = localSecret;
        http = new HttpClient(new HttpClientHandler { AllowAutoRedirect = false, UseProxy = false })
        {
            BaseAddress = new Uri($"http://127.0.0.1:{port}/api/forge/v1/stars/voice/"),
            Timeout = Timeout.InfiniteTimeSpan, MaxResponseContentBufferSize = 32 * 1024
        };
        runner = Task.Run(RunAsync);
    }

    private static bool Hex(string? s, int length) => s != null && s.Length == length &&
        s.All(c => c is >= '0' and <= '9' or >= 'a' and <= 'f');

    public static SurfaceVoiceForge? TryCreate(string localSecret)
    {
        if (Environment.GetEnvironmentVariable("ROOTS_VOICE_FORGE_ENABLED") != "1")
        {
            Console.WriteLine("Surface voice Forge disabled; start Roots with --voice-forge to enable native voice creation.");
            return null;
        }
        try
        {
            string tokenPath = Environment.GetEnvironmentVariable("ROOTS_VOICE_FORGE_TOKEN_FILE") ??
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"SixStars","forge-token.txt");
            int port = int.Parse(Environment.GetEnvironmentVariable("ROOTS_VOICE_FORGE_PORT") ?? "8102");
            if (!Path.IsPathFullyQualified(tokenPath) || port is < 1024 or > 65535)
                throw new ArgumentException("Invalid voice Forge configuration.");
            Console.WriteLine($"Surface voice Forge: native .NET acoustic descriptors, Six Stars loopback port {port}.");
            if (!File.Exists(tokenPath))
                Console.WriteLine("Surface voice Forge: waiting for Six Stars --voice-forge to create the shared token.");
            return new(tokenPath, localSecret, port);
        }
        catch (Exception)
        {
            Console.Error.WriteLine("Surface voice Forge disabled: invalid local configuration.");
            return null;
        }
    }

    // Read the per-user token at request time so either launcher may start
    // first. Do not store the token in logs, request URLs, or source control.
    private async Task<HttpResponseMessage> SendAsync(HttpMethod method, Uri uri, HttpContent? content, CancellationToken ct)
    {
        if (!File.Exists(tokenPath))
            throw new InvalidOperationException("Six Stars Forge token is unavailable; start Six Stars with --voice-forge.");
        string token = (await File.ReadAllTextAsync(tokenPath, ct)).Trim();
        if (!Hex(token,64)) throw new InvalidDataException("Invalid Forge token.");
        using var request = new HttpRequestMessage(method, uri) { Content = content };
        request.Headers.Add("X-Forge-Token", token);
        return await http.SendAsync(request, ct);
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
                    string prompt = AcousticVoiceDescription.Describe(job.Pcm, ct);
                    Console.WriteLine("Surface voice Forge: acoustic description ready; requesting native synthetic preview.");
                    if (!Hex(AcousticVoiceDescription.Revision, 40))
                        throw new InvalidDataException("Acoustic descriptor revision must be 40 lowercase hex characters.");
                    // The loopback Forge accepts a bounded, Content-Length request.
                    using var body = new StringContent(JsonSerializer.Serialize(
                        new { bindingKey = job.Key, designPrompt = prompt, timbreRevision = AcousticVoiceDescription.Revision }),
                        Encoding.UTF8, "application/json");
                    using var response = await SendAsync(HttpMethod.Post,
                        new Uri(http.BaseAddress!.AbsoluteUri.TrimEnd('/')), body, ct);
                    response.EnsureSuccessStatusCode();
                    Set(new(job.Key, "ready", await ReadVoiceAsync(response, job.Key, ct)));
                    Console.WriteLine("Surface voice Forge: synthetic voice-only Star ready.");
                }
                catch (OperationCanceledException) when (stop.IsCancellationRequested) { break; }
                catch (Exception ex)
                {
                    // Log only a safe error category/status, never the prompt or PCM.
                    string status = ex is HttpRequestException h && h.StatusCode is { } code
                        ? $"HTTP {(int)code}" : ex.GetType().Name;
                    Console.Error.WriteLine("Surface voice Forge: request failed ("+status+"); check the Six Stars Forge launcher.");
                    Set(new(job.Key, "failed", Error: "voice_forge_unavailable"));
                }
                finally { if (job.Pcm != null) Array.Clear(job.Pcm); }
            }
        }
        catch (OperationCanceledException) { }
        finally
        {
            while (jobs.Reader.TryRead(out var pending))
                if (pending.Pcm != null) Array.Clear(pending.Pcm);
        }
    }

    private async Task<JsonElement?> LookupAsync(string key, CancellationToken ct)
    {
        using var response = await SendAsync(HttpMethod.Get, new Uri(http.BaseAddress!, key), null, ct);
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

    public async ValueTask DisposeAsync()
    {
        lock (gate) { stop.Cancel(); jobs.Writer.TryComplete(); }
        try { await runner; }
        finally { http.Dispose(); stop.Dispose(); }
    }
}
