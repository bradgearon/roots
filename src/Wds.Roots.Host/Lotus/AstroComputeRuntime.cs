// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using Wds.Roots.Api.Binary;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

internal sealed class AstroComputeRuntime
{
    readonly Func<AstroResourceObservation> sample;
    readonly AstroPerformanceIndex performance;
    public LocalTranslationLotus Local {get;}
    public ReadOnlyMemory<byte> Profile {get;}
    public CancellationToken Stopping {get;}
    public AstroRemoteBudget Budget {get;}=new();
    internal AstroComputeRuntime(LocalTranslationLotus local,AstroLocalMonitor monitor,CancellationToken stopping):
        this(local,VerifiedProfile(monitor.Profile),()=>Observe(monitor),monitor.Index,stopping){}
    internal AstroComputeRuntime(LocalTranslationLotus local,ReadOnlyMemory<byte> profile,
        Func<AstroResourceObservation> sample,AstroPerformanceIndex performance,CancellationToken stopping)
    {
        Local=local;Profile=profile.ToArray();this.sample=sample;this.performance=performance;Stopping=stopping;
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
            h?.Gpus.Length>0?h.Gpus.Max(x=>(double)x.UtilizationPercent):null,AstroHardwareReadings.Foreground());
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
    internal bool MayContinue()=>!Stopping.IsCancellationRequested&&Budget.MayContinue(sample(),Now());

    // Same physical admission group as translation. Estimate model residency
    // conservatively; do not present it as a reserved GPU allocation.
    AstroResourceObservation NativeObservation(bool gpu,long modelBytes)
    {
        long needed=checked((modelBytes+1048575)/1048576+1024);
        var s=sample() with{GpuRequired=gpu};
        return gpu?s with{GpuFreeMiB=s.GpuFreeMiB-needed}:s with{RamFreeMiB=s.RamFreeMiB-needed};
    }
    internal AstroRemoteCapacity NativeCapacity(bool gpu,long modelBytes,bool paired=false)
    {
        if(Stopping.IsCancellationRequested||modelBytes<=0)return new(0,0,"unverified_provider",Budget.Policy);
        return Budget.Snapshot(NativeObservation(gpu,modelBytes),Now(),paired);
    }
    internal IDisposable? ReservePoetic(bool gpu,long modelBytes,bool paired=false)=>
        Stopping.IsCancellationRequested||modelBytes<=0?null:Budget.TryReserve(NativeObservation(gpu,modelBytes),Now(),paired);
    internal bool MayContinuePoetic(bool gpu,bool paired=false)=>!Stopping.IsCancellationRequested&&
        Budget.MayContinue(sample() with{GpuRequired=gpu},Now(),paired);
    internal AstroComputeOffer Offer(string owner,string recipient)
    {
        var c=Capacity();var p=performance.Snapshot;long now=Now();
        bool fresh=p.ObservedUnixMs>0&&p.ObservedUnixMs<=now+5000&&now-p.ObservedUnixMs<=86_400_000;
        return new(owner,recipient,Profile,now,now+30_000,fresh?p.PromptTokensPerSecond??0:0,
            fresh?p.OutputTokensPerSecond??0:0,c.Available);
    }
    static long Now()=>DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
}
