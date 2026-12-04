// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
namespace Wds.Roots.Api.Lotus;

public enum AstroForeground { Unknown=0, Clear=1, Busy=2 }
// Admission estimates, not an allocation of physical VRAM or a preemption promise.
public sealed record AstroSharePolicy(bool Enabled=false,bool AllowHeadless=false,int MaxOperations=2,
    int RamFloorMiB=2048,int VramFloorMiB=512,int MaxCpuPercent=75,int MaxGpuPercent=70,
    bool ReciprocalOnly=false,int StarterOperations=4,bool AllowBoundCognitive=false)
{
    public void Validate()
    {
        if(StarterOperations is <0 or >64||MaxOperations is <1 or >2||RamFloorMiB is <1024 or >65536||VramFloorMiB is <256 or >65536||
            MaxCpuPercent is <10 or >90||MaxGpuPercent is <10 or >90)throw new ArgumentException("Invalid remote resource policy.");
    }
}
public sealed record AstroResourceObservation(long AtUnixMs,long? RamFreeMiB,double? CpuPercent,
    bool GpuRequired,long? GpuFreeMiB,double? GpuPercent,AstroForeground Foreground,string? GpuId=null);
public sealed record AstroRemoteCapacity(int Active,int Available,string Reason,AstroSharePolicy Policy);

// One shared resource group for the existing provider. Every reservation
// accounts for the same underlying resource instead of summing model rates.
public sealed class AstroRemoteBudget
{
    const int PerOperationHeadroomMiB=256;
    readonly object gate=new();
    AstroSharePolicy policy=new();
    int active;
    public AstroSharePolicy Policy {get{lock(gate)return policy;}}
    public void SetPolicy(AstroSharePolicy value){value.Validate();lock(gate)policy=value;}
    public AstroSharePolicy UpdatePolicy(Func<AstroSharePolicy,AstroSharePolicy> update)
    {lock(gate){var next=update(policy);next.Validate();return policy=next;}}
    string Reason(AstroResourceObservation s,long now,bool continuation,bool paired)
    {
        if(!policy.Enabled&&!paired)return "sharing_off";
        if(s.Foreground==AstroForeground.Busy)return "foreground_busy";
        if(s.Foreground==AstroForeground.Unknown&&!policy.AllowHeadless&&!paired)return "foreground_unknown";
        if(s.AtUnixMs<=0||s.AtUnixMs>now+5000||now-s.AtUnixMs>25_000)return "hardware_stale";
        // Unknown or invalid measurements fail closed. Active work itself
        // contributes utilization, so the high-load cutoff is admission-only.
        long guard=continuation?0:(active+1L)*PerOperationHeadroomMiB;
        if(s.RamFreeMiB==null||s.RamFreeMiB<policy.RamFloorMiB+guard)return "ram_headroom";
        // Explicit owner pairing is ordinary scheduled work, not opportunistic
        // idle-compute sharing. Do not wait indefinitely on utilization alone.
        // Physical memory floors, valid readings, foreground protection and
        // operation caps remain in force.
        if(s.CpuPercent is not double cpu||!double.IsFinite(cpu)||cpu<0||cpu>100||
            !paired&&!continuation&&cpu>policy.MaxCpuPercent)return "cpu_headroom";
        if(s.GpuRequired){
            if(s.GpuFreeMiB==null)return "gpu_memory_unknown";
            if(s.GpuFreeMiB<policy.VramFloorMiB+guard)return "gpu_headroom";
            if(!paired&&!continuation&&(s.GpuPercent is not double gpu||!double.IsFinite(gpu)||gpu<0||gpu>policy.MaxGpuPercent))
                return "gpu_utilization";
        }
        if(continuation?active>policy.MaxOperations:active>=policy.MaxOperations)return "resource_limit";
        return "";
    }
    public AstroRemoteCapacity Snapshot(AstroResourceObservation s,long now,bool paired=false)
    {
        lock(gate)
        {
            string reason=Reason(s,now,false,paired);int available=0;
            if(reason=="")
            {
                long ram=Math.Max(0,(s.RamFreeMiB!.Value-policy.RamFloorMiB)/PerOperationHeadroomMiB-active);
                long gpu=s.GpuRequired?Math.Max(0,(s.GpuFreeMiB!.Value-policy.VramFloorMiB)/PerOperationHeadroomMiB-active):policy.MaxOperations;
                available=(int)Math.Min(policy.MaxOperations-active,Math.Min(ram,gpu));
            }
            return new(active,available,reason,policy);
        }
    }
    public IDisposable? TryReserve(AstroResourceObservation s,long now,bool paired=false)
    {
        lock(gate){if(Reason(s,now,false,paired)!="")return null;active++;return new Reservation(this);}
    }
    public bool MayContinue(AstroResourceObservation s,long now,bool paired=false)
    {lock(gate)return Reason(s,now,true,paired)=="";}
    // Already-running, owner-paired inference uses the model server's own
    // slot scheduler and allocations. Astro still counts the request in
    // the same shared operation budget. This is not public GPU admission.
    public AstroRemoteCapacity ResidentCapacity(bool ownerAuthorized)
    {
        lock(gate){
            string reason=!ownerAuthorized?"compute_not_granted":active>=policy.MaxOperations?"resource_limit":"";
            return new(active,reason==""?policy.MaxOperations-active:0,reason,policy);
        }
    }
    public IDisposable? TryReserveResident(bool ownerAuthorized)
    {
        lock(gate){if(!ownerAuthorized||active>=policy.MaxOperations)return null;active++;return new Reservation(this);}
    }
    public bool MayContinueResident(bool ownerAuthorized)
    {
        lock(gate)return ownerAuthorized&&active<=policy.MaxOperations;
    }
    sealed class Reservation(AstroRemoteBudget owner):IDisposable
    {
        AstroRemoteBudget? budget=owner;
        public void Dispose(){var b=Interlocked.Exchange(ref budget,null);if(b!=null)lock(b.gate)b.active--;}
    }
}
