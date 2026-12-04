// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Text.Json;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

internal sealed class AstroResidencyBlocked(string reason):IOException(reason){}

internal sealed class AstroBrainResidency:IDisposable
{
    readonly object gate=new();
    readonly string path;
    readonly Func<long> now;
    readonly CancellationToken stopping;
    AstroResidencySettings settings;
    Guid session;
    long seen,activation,lastUse,warmUntil,clearSince,pressureSince;
    bool wanted,recover,recovering,blocked,disposed;
    string state="unmanaged",reason="not_enrolled";
    long? free;
    int modelMiB,observedModelMiB,learned,active,waiters;
    long? beforeLoadMiB;
    CancellationTokenSource epoch=new();
    readonly List<(CancellationTokenSource Source,Task Cancellation)> retired=new();
    internal AstroBrainResidency(string path,CancellationToken stopping,Func<long>? clock=null)
    {
        this.path=path;this.stopping=stopping;now=clock??(()=>Environment.TickCount64);
        settings=new();
        try{
            if(File.Exists(path)&&new FileInfo(path).Length<=16384){
                var value=JsonSerializer.Deserialize<AstroResidencySettings>(File.ReadAllText(path),new JsonSerializerOptions(JsonSerializerDefaults.Web));
                if(value!=null){value.Validate();settings=value;}
            }
        }catch(Exception e) when(e is IOException or UnauthorizedAccessException or JsonException or ArgumentException){}
    }
    internal AstroResidencySettings Settings{get{lock(gate)return settings;}}
    internal bool Managed{get{lock(gate)return session!=Guid.Empty;}}
    internal bool Ready
    {
        get{lock(gate)return session==Guid.Empty||(!disposed&&Fresh(now())&&!blocked&&wanted&&state=="ready");}
    }
    bool Fresh(long t)=>t-seen<=5000;
    internal AstroResidencyStatus Status()
    {
        lock(gate)return new(session!=Guid.Empty,state,wanted?"resident":"unloaded",reason,active,free,modelMiB,settings,learned);
    }
    internal AstroResidencySettings SetPolicy(AstroResidencySettings value)
    {
        value.Validate();
        lock(gate){
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            PoeticProvider.Atomic(path,value);
            settings=value;return settings;
        }
    }
    void WarmLocked(long t){warmUntil=Math.Max(warmUntil,t+settings.IdleSeconds*1000L);lastUse=t;}
    internal AstroResidencyStatus Warm()
    {
        lock(gate){if(!disposed)WarmLocked(now());return Status();}
    }
    internal void HintPending()
    {
        lock(gate){if(session!=Guid.Empty&&!disposed&&!blocked)WarmLocked(now());}
    }
    internal AstroBrainDecision Exchange(AstroBrainReport report,AstroPressureReading sample)
    {
        if(report.Session==Guid.Empty||report.State is not ("unloaded" or "loading" or "ready" or "faulted" or "stopping")||
            report.ModelMiB is <1 or >262144||report.Pid<0||report.Activation<0)
            throw new ArgumentException("Invalid brain controller report.");
        lock(gate)
        {
            if(disposed||stopping.IsCancellationRequested)return new("hold","astro_stopping",false);
            long t=now();
            if(session!=report.Session){
                if(session!=Guid.Empty&&Fresh(t)&&state!="stopping")
                    return new("hold","controller_already_registered",false);
                if(active!=0)return new("hold","brain_draining",false);
                session=report.Session;activation=0;lastUse=t;warmUntil=0;
                wanted=report.State=="ready"||report.State=="loading";
                blocked=false;recover=false;recovering=false;clearSince=0;beforeLoadMiB=null;observedModelMiB=0;
                ResetEpoch();ReleaseRetired();
            }
            seen=t;free=sample.FreeMiB;learned=sample.Learned;
            // Measure the global allocation delta conservatively; concurrent
            // applications can inflate it, but underestimating risks reload loops.
            if(beforeLoadMiB is long before&&sample.FreeMiB is long current&&
                (report.State is "loading" or "ready")&&before>current)
                observedModelMiB=Math.Max(observedModelMiB,(int)Math.Min(262144,before-current));
            modelMiB=Math.Max(report.ModelMiB,observedModelMiB);
            if(report.Activation>activation){activation=report.Activation;WarmLocked(t);}
            if(report.State=="ready"&&state!="ready")lastUse=t;
            state=report.State;
            if(state=="stopping"){wanted=false;reason="controller_stopping";CancelEpoch();return new("hold",reason,false);}
            string? pressure=settings.Enabled?(settings.LearnApplications&&sample.LearnedRunning?"learned_gpu_application":
                settings.FullscreenPriority&&sample.Fullscreen?"fullscreen_application":
                sample.FreeMiB is long m&&m<settings.FreeVramMiB?"vram_pressure":null):null;
            if(pressure!=null)
            {
                if(!blocked){
                    recover|=wanted||state is "ready" or "loading";
                    if(pressure=="vram_pressure"&&(state is "ready" or "loading")&&beforeLoadMiB is long baseline&&sample.FreeMiB is long remaining)
                        observedModelMiB=Math.Max(observedModelMiB,(int)Math.Min(262144,Math.Max(0,baseline-remaining)+512));
                    pressureSince=t;CancelEpoch();
                }
                blocked=true;recovering=true;clearSince=0;wanted=false;reason=pressure;
                // Stop admitting new work immediately. In-flight streams receive
                // cancellation; after a short drain, release VRAM even if a
                // misbehaving caller is still holding its old lease.
                return new(active>0&&t-pressureSince<2000?"hold":"unload",reason,false);
            }
            if(blocked){blocked=false;clearSince=t;ResetEpoch();ReleaseRetired();}
            if(recovering&&settings.Enabled&&t-clearSince<settings.RecoverySeconds*1000L)
            {wanted=false;reason="recovery_delay";return new("unload",reason,false);}
            recovering=false;
            bool need=!settings.Enabled||active>0||waiters>0||t<warmUntil||recover||
                (state is "ready" or "loading")&&wanted&&t-lastUse<settings.IdleSeconds*1000L;
            if(!need){wanted=false;beforeLoadMiB=null;reason="idle";return new("unload",reason,false);}
            // Only assess the full cold allocation while unloaded. During a
            // load, memory has already begun moving into the CUDA context.
            if(settings.Enabled&&(state is "unloaded" or "faulted"))
            {
                if(sample.FreeMiB==null||sample.FreeMiB.Value<(long)modelMiB+settings.FreeVramMiB){
                    wanted=false;reason=sample.FreeMiB==null?"vram_unknown":"insufficient_reload_headroom";
                    return new("hold",reason,false);
                }
            }
            if(recover){recover=false;WarmLocked(t);}
            if(state is "unloaded" or "faulted")beforeLoadMiB=sample.FreeMiB;
            wanted=true;reason=state=="ready"?"resident":"demand";
            return new("load",reason,settings.Prefetch&&sample.RamMiB is long ram&&ram>modelMiB+4096);
        }
    }
    void CancelEpoch(){if(!epoch.IsCancellationRequested)_=epoch.CancelAsync();}
    void ResetEpoch(){var old=epoch;epoch=new();retired.Add((old,old.CancelAsync()));}
    void ReleaseRetired(){
        if(active!=0)return;
        foreach(var (source,cancellation) in retired)
            _=cancellation.ContinueWith(_=>source.Dispose(),TaskScheduler.Default);
        retired.Clear();
    }
    internal async Task<Lease?> AcquireAsync(bool wake,CancellationToken ct)
    {
        long until=now()+120000;
        lock(gate){
            if(session==Guid.Empty)return null; // existing non-managed installations
            if(disposed)throw new AstroResidencyBlocked("astro_stopping");
            if(wake){waiters++;WarmLocked(now());}
        }
        try{
            while(true){
                ct.ThrowIfCancellationRequested();
                lock(gate){
                    long t=now();
                    if(disposed||stopping.IsCancellationRequested||!Fresh(t))throw new AstroResidencyBlocked("brain_controller_unavailable");
                    if(blocked||recovering)throw new AstroResidencyBlocked(reason);
                    if(wanted&&state=="ready"){active++;lastUse=t;return new(this,epoch.Token);}
                    if(!wake||reason is "insufficient_reload_headroom" or "vram_unknown"||t>=until)
                        throw new AstroResidencyBlocked(reason);
                }
                await Task.Delay(100,ct);
            }
        }finally{if(wake)lock(gate)waiters--;}
    }
    internal sealed class Lease(AstroBrainResidency owner,CancellationToken token):IDisposable
    {
        AstroBrainResidency? current=owner;
        internal CancellationToken Token{get;}=token;
        public void Dispose(){
            var parent=Interlocked.Exchange(ref current,null);
            if(parent!=null)lock(parent.gate){parent.active--;parent.lastUse=parent.now();parent.ReleaseRetired();}
        }
    }
    public void Dispose(){lock(gate){disposed=true;retired.Add((epoch,epoch.CancelAsync()));ReleaseRetired();}}
}
internal sealed record AstroPressureReading(long? FreeMiB,long? RamMiB,bool Fullscreen,bool LearnedRunning,int Learned);
