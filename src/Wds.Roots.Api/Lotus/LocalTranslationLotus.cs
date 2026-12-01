// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Diagnostics;
using Wds.Roots.Api.Translation;

namespace Wds.Roots.Api.Lotus;

// A local, reusable service alias, not a public manifest or a compute grant.
// The host owns the existing PLaMo provider; the handle never disposes it.
public sealed class LocalTranslationLotus : ITranslationService
{
    public const string Address = "root://local/lotus/translation";
    public const string Capability = "language.translate";
    readonly ITranslationService provider;
    readonly int capacity;
    readonly AstroPerformanceIndex performance;
    readonly long[] latency = new long[10];
    static readonly int[] UpperMs = [1, 5, 10, 25, 50, 100, 250, 1000, 5000];
    int active;
    long completed, failed, cancelled, rejected, lastCompletedUnixMs;

    public LocalTranslationLotus(ITranslationService provider, int capacity = 16, AstroPerformanceIndex? performance = null)
    {
        ArgumentNullException.ThrowIfNull(provider);
        if (capacity is < 4 or > 64) throw new ArgumentOutOfRangeException(nameof(capacity));
        this.provider = provider;
        this.capacity = capacity;
        this.performance = performance ?? new();
    }

    // No queue, disk, discovery, new transport or global lock on the Surface path.
    // A lease represents one local in-flight operation, not a GPU memory reservation.
    bool TryAcquire()
    {
        int count;
        do
        {
            count = Volatile.Read(ref active);
            if (count >= capacity) return false;
        } while (Interlocked.CompareExchange(ref active, count + 1, count) != count);
        return true;
    }

    public async Task<TranslationResponse> TranslateAsync(TranslationRequest request, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (!TryAcquire())
        {
            Interlocked.Increment(ref rejected);
            throw new InvalidOperationException("Local Lotus capacity exhausted.");
        }
        long start = Stopwatch.GetTimestamp();
        try
        {
            var result = await provider.TranslateAsync(request, cancellationToken).ConfigureAwait(false);
            cancellationToken.ThrowIfCancellationRequested();
            double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            int bucket = 0;
            while (bucket < UpperMs.Length && ms > UpperMs[bucket]) bucket++;
            Interlocked.Increment(ref latency[bucket]);
            Interlocked.Exchange(ref lastCompletedUnixMs, DateTimeOffset.UtcNow.ToUnixTimeMilliseconds());
            performance.Observe(result.BackendTiming, DateTimeOffset.UtcNow.ToUnixTimeMilliseconds());
            Interlocked.Increment(ref completed);
            return result;
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            Interlocked.Increment(ref cancelled);
            throw;
        }
        catch
        {
            Interlocked.Increment(ref failed);
            throw;
        }
        finally { Interlocked.Decrement(ref active); }
    }

    // Approximate concurrent snapshot, cumulative for this process only.
    // No prompt, translation, identity, input size, or token inference is retained.
    public AstroPerformance Performance => performance.Snapshot;
    public LocalLotusStatus Status()
    {
        var buckets = new long[latency.Length];
        for (int i = 0; i < buckets.Length; i++) buckets[i] = Interlocked.Read(ref latency[i]);
        return new(Address, Capability, 1, "local", "persistent", Volatile.Read(ref active),
            capacity, Interlocked.Read(ref completed), Interlocked.Read(ref failed),
            Interlocked.Read(ref cancelled), Interlocked.Read(ref rejected),
            Interlocked.Read(ref lastCompletedUnixMs), (int[])UpperMs.Clone(), buckets);
    }
}

public sealed record LocalLotusStatus(string Address, string Capability, int SchemaVersion,
    string Scope, string Lifetime, int Active, int MaxInFlight, long Completed, long Failed,
    long Cancelled, long Rejected, long LastCompletedUnixMs, int[] LatencyUpperMs, long[] LatencyCounts);
