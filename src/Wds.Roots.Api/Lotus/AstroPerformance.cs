// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Text.Json;

namespace Wds.Roots.Api.Lotus;

// Actual backend-reported evaluation counts/durations, not character estimates,
// total request time, or aggregate device throughput.
public sealed record AstroTiming(long PromptTokens, double PromptMs, long OutputTokens, double OutputMs)
{
    public static AstroTiming? Read(JsonElement root)
    {
        if (!root.TryGetProperty("timings", out var t) || t.ValueKind != JsonValueKind.Object) return null;
        static long Count(JsonElement t, string k) => t.TryGetProperty(k, out var v) &&
            v.ValueKind == JsonValueKind.Number && v.TryGetInt64(out long n) && n is >= 0 and <= 2_000_000 ? n : 0;
        static double Ms(JsonElement t, string k) => t.TryGetProperty(k, out var v) &&
            v.ValueKind == JsonValueKind.Number && v.TryGetDouble(out double n) && double.IsFinite(n) &&
            n is > 0 and <= 600_000 ? n : 0;
        long p = Count(t,"prompt_n"), o = Count(t,"predicted_n");
        double pm = Ms(t,"prompt_ms"), om = Ms(t,"predicted_ms");
        if (p == 0 || pm == 0) { p = 0; pm = 0; }
        if (o == 0 || om == 0) { o = 0; om = 0; }
        return p == 0 && o == 0 ? null : new(p,pm,o,om);
    }
}

public sealed record AstroPerformance(long Samples, long PromptTokens, double PromptMs,
    long OutputTokens, double OutputMs, long ObservedUnixMs)
{
    public double? PromptTokensPerSecond => PromptMs > 0 ? PromptTokens * 1000d / PromptMs : null;
    public double? OutputTokensPerSecond => OutputMs > 0 ? OutputTokens * 1000d / OutputMs : null;
    public static AstroPerformance Empty { get; } = new(0,0,0,0,0,0);
    public bool Valid => Samples is >= 0 and <= 1_000_000_000 &&
        PromptTokens is >= 0 and <= 2_000_000_000_000_000 &&
        OutputTokens is >= 0 and <= 2_000_000_000_000_000 &&
        double.IsFinite(PromptMs) && PromptMs is >= 0 and <= 600_000_000_000_000 &&
        double.IsFinite(OutputMs) && OutputMs is >= 0 and <= 600_000_000_000_000 &&
        (PromptTokens == 0) == (PromptMs == 0) && (OutputTokens == 0) == (OutputMs == 0) &&
        ObservedUnixMs >= 0 && (Samples > 0 || (PromptTokens == 0 && OutputTokens == 0 && ObservedUnixMs == 0));
}

// Bounded exponentially decayed aggregate (approximately 256 observations).
// No prompt, output, individual request, or per-user information retained.
public sealed class AstroPerformanceIndex
{
    AstroPerformance value;
    public AstroPerformanceIndex(AstroPerformance? retained = null) =>
        value = retained is { Valid: true } ? retained : AstroPerformance.Empty;
    public AstroPerformance Snapshot => Volatile.Read(ref value);
    public void Observe(AstroTiming? t, long now)
    {
        if (t == null || now <= 0) return;
        bool p = t.PromptTokens is > 0 and <= 2_000_000 && double.IsFinite(t.PromptMs) && t.PromptMs is > 0 and <= 600_000;
        bool o = t.OutputTokens is > 0 and <= 2_000_000 && double.IsFinite(t.OutputMs) && t.OutputMs is > 0 and <= 600_000;
        if (!p && !o) return;
        AstroPerformance before, after;
        do
        {
            before = Volatile.Read(ref value);
            bool decay = before.Samples >= 256;
            long pt = decay ? before.PromptTokens * 255 / 256 : before.PromptTokens;
            long ot = decay ? before.OutputTokens * 255 / 256 : before.OutputTokens;
            double pm = pt == 0 ? 0 : before.PromptMs * (decay ? 255d/256 : 1d);
            double om = ot == 0 ? 0 : before.OutputMs * (decay ? 255d/256 : 1d);
            after = new(Math.Min(256,before.Samples+1), pt + (p?t.PromptTokens:0), pm + (p?t.PromptMs:0),
                ot + (o?t.OutputTokens:0), om + (o?t.OutputMs:0), Math.Max(before.ObservedUnixMs,now));
        } while (!ReferenceEquals(Interlocked.CompareExchange(ref value,after,before),before));
    }
}
