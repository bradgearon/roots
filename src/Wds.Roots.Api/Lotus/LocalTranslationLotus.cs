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
    readonly AstroOperationAdmission admission;
    readonly ITranslationService standard;
    readonly AstroPerformanceIndex performance;
    readonly long[] latency = new long[10];
    static readonly int[] UpperMs = [1, 5, 10, 25, 50, 100, 250, 1000, 5000];
    long completed, failed, cancelled, rejected, lastCompletedUnixMs;

    public LocalTranslationLotus(ITranslationService provider, int capacity = 16, AstroPerformanceIndex? performance = null)
    {
        ArgumentNullException.ThrowIfNull(provider);
        if (capacity is < 4 or > 64) throw new ArgumentOutOfRangeException(nameof(capacity));
        this.provider = provider;
        admission=new(capacity,Math.Min(4,capacity-1));
        standard=new StandardView(this);
        this.performance = performance ?? new();
    }

    public ITranslationService Standard => standard;
    public AstroOperationCapacity Capacity => admission.Snapshot();
    sealed class StandardView(LocalTranslationLotus owner):ITranslationService
    {
        public Task<TranslationResponse> TranslateAsync(TranslationRequest request,CancellationToken cancellationToken)=>
            owner.TranslateCoreAsync(request,AstroLane.Standard,cancellationToken,null);
    }
    // No queue, disk, discovery, new transport or global lock. Live callers
    // retain independent out-of-order completion. Ordinary callers can use
    // only the unreserved budget, and overload uses existing retry errors.
    public Task<TranslationResponse> TranslateAsync(TranslationRequest request,CancellationToken cancellationToken)=>
        TranslateCoreAsync(request,AstroLane.Live,cancellationToken,null);

    public Task<TranslationResponse> TranslateRemoteAsync(TranslationRequest request,Func<CancellationToken,Task> admitted,CancellationToken ct)=>
        TranslateCoreAsync(request,AstroLane.Remote,ct,admitted);

    // Other local Axon capabilities share ordinary admission without
    // polluting translation-specific token and latency measurements.
    public async Task<T> ExecuteStandardAsync<T>(Func<CancellationToken,Task<T>> operation,CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        if(!admission.TryAcquire(AstroLane.Standard))throw new InvalidOperationException("Local Lotus capacity exhausted.");
        try{return await operation(ct).ConfigureAwait(false);}
        finally{admission.Release(AstroLane.Standard);}
    }

    async Task<TranslationResponse> TranslateCoreAsync(TranslationRequest request,AstroLane lane,CancellationToken cancellationToken,Func<CancellationToken,Task>? admitted)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (!admission.TryAcquire(lane))
        {
            Interlocked.Increment(ref rejected);
            throw new InvalidOperationException("Local Lotus capacity exhausted.");
        }
        long start = Stopwatch.GetTimestamp();
        try
        {
            if(admitted!=null)await admitted(cancellationToken).ConfigureAwait(false);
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
        finally { admission.Release(lane); }
    }

    // Approximate concurrent snapshot, cumulative for this process only.
    // No prompt, translation, identity, input size, or token inference is retained.
    public AstroPerformance Performance => performance.Snapshot;
    public LocalLotusStatus Status()
    {
        var buckets = new long[latency.Length];
        for (int i = 0; i < buckets.Length; i++) buckets[i] = Interlocked.Read(ref latency[i]);
        var current=admission.Snapshot();
        return new(Address, Capability, 1, "local", "persistent", current.Active,
            current.Capacity, Interlocked.Read(ref completed), Interlocked.Read(ref failed),
            Interlocked.Read(ref cancelled), Interlocked.Read(ref rejected),
            Interlocked.Read(ref lastCompletedUnixMs), (int[])UpperMs.Clone(), buckets);
    }
}

public sealed record LocalLotusStatus(string Address, string Capability, int SchemaVersion,
    string Scope, string Lifetime, int Active, int MaxInFlight, long Completed, long Failed,
    long Cancelled, long Rejected, long LastCompletedUnixMs, int[] LatencyUpperMs, long[] LatencyCounts);
