// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using Wds.Roots.Api.Binary;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

internal sealed class AstroComputeRuntime
{
    readonly Func<AstroResourceObservation> sample;
    readonly Func<string?,AstroResourceObservation> nativeSample;
    readonly AstroPerformanceIndex performance;
    readonly Func<CancellationToken,Task>? refreshHardware;
    public LocalTranslationLotus Local {get;}
    public ReadOnlyMemory<byte> Profile {get;}
    public CancellationToken Stopping {get;}
    public AstroRemoteBudget Budget {get;}=new();
    internal AstroComputeRuntime(LocalTranslationLotus local,AstroLocalMonitor monitor,CancellationToken stopping):
        this(local,VerifiedProfile(monitor.Profile),()=>Observe(monitor),monitor.Index,stopping,id=>ObserveNative(monitor,id),monitor.RefreshHardwareAsync){}
    internal AstroComputeRuntime(LocalTranslationLotus local,ReadOnlyMemory<byte> profile,
        Func<AstroResourceObservation> sample,AstroPerformanceIndex performance,CancellationToken stopping,Func<string?,AstroResourceObservation>? nativeSample=null,Func<CancellationToken,Task>? refreshHardware=null)
    {
        Local=local;Profile=profile.ToArray();this.sample=sample;this.nativeSample=nativeSample??(_=>sample());this.performance=performance;Stopping=stopping;this.refreshHardware=refreshHardware;
    }
    static ReadOnlyMemory<byte> VerifiedProfile(AstroProfile p)=>
        p.Managed&&p.ModelSha256 is {Length:64} digest&&digest.All(Uri.IsHexDigit)&&
        p.BackendSlots is >=5&&p.ContextSize is >0&&(p.Backend=="cpu"||p.Backend=="cuda")
        ?LotusTranslationProtocol.Profile(digest):ReadOnlyMemory<byte>.Empty;
    static AstroResourceObservation Observe(AstroLocalMonitor monitor)
    {
        var h=monitor.Hardware;bool gpu=monitor.Profile.Backend!="cpu";
        return new(h?.ObservedUnixMs??0,h?.AvailableRamBytes/1048576,h?.CpuUtilizationPercent,gpu,
            h?.Gpus.Length>0?h.Gpus.Min(x=>x.FreeMiB):null,
            h?.Gpus.Length>0&&h.Gpus.All(x=>x.UtilizationPercent>=0)?h.Gpus.Max(x=>(double)x.UtilizationPercent):null,AstroHardwareReadings.Foreground());
    }
    static AstroResourceObservation ObserveNative(AstroLocalMonitor monitor,string? required)
    {
        var s=Observe(monitor);var h=monitor.Hardware;
        if(h==null)return s with{GpuFreeMiB=null,GpuPercent=null,GpuId=null};
        // The native backend runs a single device. Use that device's free
        // memory, not the smallest VRAM and largest utilization across GPUs.
        // Respect an existing CUDA visibility restriction instead of expanding it.
        var allowed=h.Gpus.AsEnumerable();
        string? visible=Environment.GetEnvironmentVariable("CUDA_VISIBLE_DEVICES");
        if(visible!=null){
            string first=visible.Split(',')[0].Trim();
            allowed=allowed.Where(g=>g.Uuid!=null&&first.StartsWith("GPU-",StringComparison.OrdinalIgnoreCase)&&g.Uuid.StartsWith(first,StringComparison.OrdinalIgnoreCase)||
                first==g.Index.ToString(System.Globalization.CultureInfo.InvariantCulture));
        }
        if(required!=null)allowed=allowed.Where(g=>g.Uuid==required);
        var gpu=allowed.Where(g=>g.Uuid!=null).OrderByDescending(g=>g.FreeMiB).ThenBy(g=>g.Index).FirstOrDefault();
        // Only one unambiguous GPU can be used without a UUID.
        if(gpu==null&&required==null&&h.Gpus.Length==1)gpu=allowed.SingleOrDefault();
        return s with{GpuFreeMiB=gpu?.FreeMiB,GpuPercent=gpu is {UtilizationPercent:>=0}?(double?)gpu.UtilizationPercent:null,GpuId=gpu?.Uuid};
    }
    internal AstroAccessDecision Access(AstroCapability capability,bool bound,long? permit,bool revoked=false,bool reciprocalEligible=false,bool paired=false)=>
        AstroCapabilityAccess.Evaluate(Stopping.IsCancellationRequested?null:Budget.Policy,capability,bound,permit,revoked,reciprocalEligible,paired);
    internal AstroRemoteCapacity Capacity()
    {
        var c=Budget.Snapshot(sample(),Now());
        if(Profile.Length!=32||Stopping.IsCancellationRequested)return c with{Available=0,Reason="unverified_provider"};
        int free=Math.Min(c.Available,Local.Capacity.RemoteAvailable);
        return c with{Available=free,Reason=free==0&&c.Reason==""?"operation_limit":c.Reason};
    }
    internal IDisposable? Reserve()=>Profile.Length==32&&!Stopping.IsCancellationRequested&&Local.Capacity.RemoteAvailable>0?
        Budget.TryReserve(sample(),Now()):null;
    internal IDisposable? ReserveExpression(bool paired=false)=>Stopping.IsCancellationRequested?null:
        Budget.TryReserve(sample() with{GpuRequired=false},Now(),paired);
    internal bool MayContinueExpression(bool paired=false)=>!Stopping.IsCancellationRequested&&
        Budget.MayContinue(sample() with{GpuRequired=false},Now(),paired);
    internal bool MayContinue()=>!Stopping.IsCancellationRequested&&Budget.MayContinue(sample(),Now());

    // Estimate weights + context/engine overhead; physical allocation is
    // ultimately made by llama.cpp, not by this estimate.
    internal sealed record NativeAdmission(AstroRemoteCapacity Capacity,string? GpuId,long? FreeMiB,long RequiredMiB)
    {
        internal string Detail(bool gpu,string model)=>FormattableString.Invariant(
            $"{model} · {(gpu?"GPU":"CPU RAM")} · {(FreeMiB.HasValue?$"{FreeMiB.Value:N0} MiB available":"memory reading unavailable")} · estimated {RequiredMiB:N0} MiB needed (including headroom).");
    }
    AstroResourceObservation NativeObservation(bool gpu,long modelBytes,string? gpuId,out AstroResourceObservation raw,out long needed)
    {
        needed=checked((modelBytes+1048575)/1048576+1024);
        raw=(gpu?nativeSample(gpuId):sample()) with{GpuRequired=gpu};
        return gpu?raw with{GpuFreeMiB=raw.GpuFreeMiB-needed}:raw with{RamFreeMiB=raw.RamFreeMiB-needed};
    }
    // After a controlled unload, a ten-second background reading can still
    // describe the previous allocation. Refresh immediately, then wait a
    // bounded interval for the driver to actually reclaim memory.
    internal async Task<NativeAdmission> InspectNativeFreshAsync(bool gpu,long modelBytes,bool paired,CancellationToken ct)
    {
        using var deadline=CancellationTokenSource.CreateLinkedTokenSource(ct,Stopping);
        deadline.CancelAfter(TimeSpan.FromSeconds(12));
        NativeAdmission? latest=null;
        try{
            do{
                deadline.Token.ThrowIfCancellationRequested();
                if(refreshHardware!=null)await refreshHardware(deadline.Token).ConfigureAwait(false);
                latest=InspectNative(gpu,modelBytes,paired);
                if(latest.Capacity.Available>0||refreshHardware==null||
                    latest.Capacity.Reason is not ("gpu_headroom" or "ram_headroom" or "gpu_memory_unknown" or "hardware_stale"))
                    return latest;
                await Task.Delay(500,deadline.Token).ConfigureAwait(false);
            }while(true);
        }catch(OperationCanceledException) when(!ct.IsCancellationRequested&&!Stopping.IsCancellationRequested){
            return latest??InspectNative(gpu,modelBytes,paired);
        }
    }
    internal NativeAdmission InspectNative(bool gpu,long modelBytes,bool paired=false,string? gpuId=null)
    {
        var observation=NativeObservation(gpu,Math.Max(1,modelBytes),gpuId,out var raw,out long needed);
        var capacity=Budget.Snapshot(observation,Now(),paired);
        if(Stopping.IsCancellationRequested||modelBytes<=0)capacity=capacity with{Available=0,Reason="unverified_provider"};
        long required=needed+(gpu?capacity.Policy.VramFloorMiB:capacity.Policy.RamFloorMiB)+256L*(capacity.Active+1);
        return new(capacity,raw.GpuId,gpu?raw.GpuFreeMiB:raw.RamFreeMiB,required);
    }
    internal AstroRemoteCapacity NativeCapacity(bool gpu,long modelBytes,bool paired=false)=>
        InspectNative(gpu,modelBytes,paired).Capacity;
    internal IDisposable? ReservePoetic(bool gpu,long modelBytes,bool paired=false,string? gpuId=null)=>
        Stopping.IsCancellationRequested||modelBytes<=0?null:Budget.TryReserve(NativeObservation(gpu,modelBytes,gpuId,out _,out _),Now(),paired);
    internal bool MayContinuePoetic(bool gpu,bool paired=false,string? gpuId=null)=>!Stopping.IsCancellationRequested&&
        Budget.MayContinue((gpu?nativeSample(gpuId):sample()) with{GpuRequired=gpu},Now(),paired);
    internal AstroRemoteCapacity ResidentCapacity(bool ownerAuthorized)=>
        Budget.ResidentCapacity(ownerAuthorized&&!Stopping.IsCancellationRequested);
    internal IDisposable? ReserveResident(bool ownerAuthorized)=>
        Budget.TryReserveResident(ownerAuthorized&&!Stopping.IsCancellationRequested);
    internal bool MayContinueResident(bool ownerAuthorized)=>
        Budget.MayContinueResident(ownerAuthorized&&!Stopping.IsCancellationRequested);
    internal AstroComputeOffer Offer(string owner,string recipient)
    {
        var c=Capacity();var p=performance.Snapshot;long now=Now();
        bool fresh=p.ObservedUnixMs>0&&p.ObservedUnixMs<=now+5000&&now-p.ObservedUnixMs<=86_400_000;
        return new(owner,recipient,Profile,now,now+30_000,fresh?p.PromptTokensPerSecond??0:0,
            fresh?p.OutputTokensPerSecond??0:0,c.Available);
    }
    static long Now()=>DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
}
