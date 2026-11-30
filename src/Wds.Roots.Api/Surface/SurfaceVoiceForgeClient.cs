// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Net;
using System.Net.Http.Json;

namespace Wds.Roots.Api.Surface;

// Use from the trusted speech provider after diarization/character resolution.
// Call outside capture/render callbacks. A missing Forge never blocks dubbing;
// retain the configured preset until Ready is observed at a phrase boundary.
public sealed class SurfaceVoiceForgeClient : IDisposable
{
    private readonly HttpClient http;

    public sealed record ForgedVoice(string StarId, string VoiceId, string VoiceDesignPrompt,
        string VoiceCloneAudioFile, string VoiceCloneRefText, bool XVectorOnly, bool VoiceOnly);
    public sealed record ObservationStatus(string BindingKey, string State, ForgedVoice? Voice, string? Error)
    {
        public bool Ready => State == "ready" && Voice != null;
    }

    public SurfaceVoiceForgeClient(string token, int localHostPort = 8224)
    {
        if (token.Length != 64 || !token.All(Uri.IsHexDigit) || localHostPort is < 1024 or > 65535)
            throw new ArgumentException("Invalid local Roots endpoint configuration.");
        http = new HttpClient(new HttpClientHandler { AllowAutoRedirect = false, UseProxy = false })
        {
            BaseAddress = new Uri($"http://127.0.0.1:{localHostPort}/api/surface/v1/voice/"),
            Timeout = TimeSpan.FromSeconds(5),
            MaxResponseContentBufferSize = 32 * 1024
        };
        http.DefaultRequestHeaders.Add("X-SixStars-Token", token);
    }

    // pcm=null resolves an existing binding without source audio or model
    // loading. Otherwise supply 5-15 seconds of clean 16 kHz mono signed PCM16 LE.
    // applicationKey must be stable across launches; speakerKey is an authorized
    // character/track identifier, not an inferred real-world identity.
    public async Task<ObservationStatus?> ObserveAsync(string applicationKey, string speakerKey,
        byte[]? pcm = null, CancellationToken ct = default)
    {
        using var response = await http.PostAsJsonAsync("observe",
            new { applicationKey, speakerKey, pcm }, ct);
        if (response.StatusCode == HttpStatusCode.ServiceUnavailable)
            return new("", "unavailable", null, null);
        if (response.StatusCode == HttpStatusCode.TooManyRequests)
            return new("", "busy", null, null);
        response.EnsureSuccessStatusCode();
        return await response.Content.ReadFromJsonAsync<ObservationStatus>(cancellationToken: ct);
    }

    public async Task<ObservationStatus?> GetAsync(string bindingKey, CancellationToken ct = default)
    {
        if (bindingKey.Length != 64 || !bindingKey.All(Uri.IsHexDigit))
            throw new ArgumentException("Invalid binding key.");
        using var response = await http.GetAsync(bindingKey, ct);
        if (response.StatusCode == HttpStatusCode.ServiceUnavailable)
            return new(bindingKey, "unavailable", null, null);
        if (response.StatusCode == HttpStatusCode.NotFound)
            return null;
        response.EnsureSuccessStatusCode();
        return await response.Content.ReadFromJsonAsync<ObservationStatus>(cancellationToken: ct);
    }

    public void Dispose() => http.Dispose();
}
