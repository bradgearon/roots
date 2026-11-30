// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
// Coarse, deterministic acoustic descriptors for original synthetic voice design.
// No voiceprint matching, demographic inference, learned caption model or source recording.
using System.Buffers.Binary;

namespace Wds.Roots.Host;

internal static class AcousticVoiceDescription
{
    internal const int Rate = 16000;
    // Version identifier for the deterministic algorithm (not a model checkpoint).
    internal const string Revision = "b04dcb615e9e73e71c451f192d031dd28cbf5c9ce";
    internal static string Describe(ReadOnlySpan<byte> pcm, CancellationToken ct)
    {
        if (pcm.Length is < 160000 or > 480000 || (pcm.Length & 1) != 0)
            throw new InvalidDataException("Expected 5-15 seconds of 16 kHz mono PCM16.");
        const int downRate = 8000, window = 320, hop = 160;
        const int minLag = 20, maxLag = 133;
        var samples = new float[pcm.Length / 4];
        int clipped = 0;
        for (int i = 0; i < samples.Length; i++)
        {
            int a = BinaryPrimitives.ReadInt16LittleEndian(pcm.Slice(i * 4, 2));
            int b = BinaryPrimitives.ReadInt16LittleEndian(pcm.Slice(i * 4 + 2, 2));
            if (Math.Abs(a) >= 32735) clipped++;
            if (Math.Abs(b) >= 32735) clipped++;
            samples[i] = (a + b) / 65536f;
        }
        if (clipped > pcm.Length / 2 * .02) throw new InvalidDataException("Clipped voice sample.");
        var pitches = new List<double>();
        var levels = new List<double>();
        var variation = new double[maxLag + 1];
        var frame = new double[window];
        int total = 0;
        for (int at = 0; at + window <= samples.Length; at += hop)
        {
            ct.ThrowIfCancellationRequested();
            total++;
            double mean = 0;
            for (int j = 0; j < window; j++) mean += samples[at + j];
            mean /= window;
            double energy = 0;
            for (int j = 0; j < window; j++)
            {
                double x = samples[at + j] - mean;
                frame[j] = x;
                energy += x * x;
            }
            double rms = Math.Sqrt(energy / window);
            if (rms < .003) continue;
            levels.Add(rms);
            double best = 0;
            for (int lag = minLag; lag <= maxLag; lag++)
            {
                double cross = 0, x2 = 0, y2 = 0;
                for (int j = lag; j < window; j++)
                {
                    double x = frame[j], y = frame[j - lag];
                    cross += x * y;
                    x2 += x * x;
                    y2 += y * y;
                }
                double score = cross / Math.Sqrt(Math.Max(1e-15, x2 * y2));
                variation[lag] = score;
                best = Math.Max(best, score);
            }
            // Prefer the earliest strong local correlation peak to reduce
            // octave-down errors. Ignore unvoiced / noisy frames.
            if (best < .75) continue;
            for (int lag = minLag + 1; lag < maxLag; lag++)
            {
                double score = variation[lag];
                if (score >= Math.Max(.72, best * .90) &&
                    score >= variation[lag - 1] && score > variation[lag + 1])
                {
                    double left = variation[lag - 1], right = variation[lag + 1];
                    double curvature = left - 2 * score + right;
                    double adjustment = Math.Abs(curvature) > 1e-9
                        ? Math.Clamp(.5 * (left - right) / curvature, -.5, .5) : 0;
                    pitches.Add(downRate / (lag + adjustment));
                    break;
                }
            }
        }
        if (levels.Count < total * .35 || pitches.Count < 25)
            throw new InvalidDataException("Insufficient voiced material for acoustic description.");
        pitches.Sort();
        levels.Sort();
        static double Q(List<double> values, double percentile) =>
            values[(int)Math.Round((values.Count - 1) * percentile)];
        double median = Q(pitches, .5);
        double range = 12 * Math.Log2(Q(pitches, .9) / Q(pitches, .1));
        double dynamics = 20 * Math.Log10(Q(levels, .9) / Q(levels, .1));
        string pitch = median < 125 ? "low pitch" : median > 215 ? "high pitch" : "mid pitch";
        string inflection = range < 3 ? "steady pitch range" : range > 9 ? "varied pitch range" : "moderate pitch variation";
        string expression = dynamics < 8 ? "even vocal dynamics" : dynamics > 18 ? "varied vocal dynamics" : "moderate vocal dynamics";
        return pitch + ", " + inflection + ", " + expression + ", clear natural speaking voice";
    }
}
