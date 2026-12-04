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
    long activation,lastUse,warmUntil,clearSince,pressureSince,evaluation;
    bool wanted,recover,recovering,blocked,disposed,connected,nativeSwitch;
    internal bool NativeSwitchRequested{get{lock(gate)return nativeSwitch;}}
    string state="unmanaged",reason="not_enrolled";
    long? free;
    int modelMiB,observedModelMiB,learned,active,waiters;
    long? beforeLoadMiB;
    CancellationTokenSource epoch=new();
    TaskCompletionSource<bool> evaluated=new(TaskCreationOptions.RunContinuationsAsynchronously);
    TaskCompletionSource<bool> stateChanged=new(TaskCreationOptions.RunContinuationsAsynchronously);
    (Guid Session,bool Connected,bool Ready) previousState;
    long stateVersion;
    internal (bool Managed,bool Ready,long Version) Observation
    {
        get{lock(gate)return (session!=Guid.Empty,Ready,stateVersion);}
    }
    internal Task WaitForStateChangeAsync(long version,CancellationToken ct)
    {
        lock(gate)return stateVersion!=version?Task.CompletedTask:stateChanged.Task.WaitAsync(ct);
    }
    // Subscriber only enqueues a wake signal, never calls back into policy.
    internal event Action? WakeRequested;
    void Wake()=>WakeRequested?.Invoke();
    void Pulse(){
        evaluation++;
        var previous=evaluated;
        evaluated=new(TaskCreationOptions.RunContinuationsAsynchronously);
        previous.TrySetResult(true);
        var current=(session,connected,Ready);
        if(previousState!=current){
            previousState=current;stateVersion++;
            var changed=stateChanged;
            stateChanged=new(TaskCreationOptions.RunContinuationsAsynchronously);
            changed.TrySetResult(true);
        }
    }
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
        get{lock(gate)return session==Guid.Empty||(!disposed&&connected&&!nativeSwitch&&!blocked&&!recovering&&wanted&&state=="ready");}
    }
    // A live same-user pipe, not periodic reports, defines presence.
    internal void Disconnect(Guid id)
    {
        lock(gate){
            if(!connected||session!=id)return;
            connected=false;wanted=false;state="disconnected";reason="brain_controller_unavailable";
            CancelEpoch();Pulse();
        }
    }
    internal int? NextDeadlineMilliseconds()
    {
        lock(gate){
            if(!connected||disposed)return null;
            long t=now(),due=long.MaxValue;
            if(blocked&&active>0&&t-pressureSince<2000)due=pressureSince+2000;
            else if(recovering&&!blocked)due=clearSince+settings.RecoverySeconds*1000L;
            else if(!nativeSwitch&&!blocked&&settings.Enabled&&wanted&&active==0&&waiters==0&&(state is "ready" or "loading"))
                due=Math.Max(warmUntil,lastUse+settings.IdleSeconds*1000L);
            return due==long.MaxValue?null:(int)Math.Clamp(due-t,1,int.MaxValue);
        }
    }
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
            settings=value;Wake();return settings;
        }
    }
    void WarmLocked(long t){warmUntil=Math.Max(warmUntil,t+settings.IdleSeconds*1000L);lastUse=t;}
    internal AstroResidencyStatus Warm()
    {
        lock(gate){if(!disposed){WarmLocked(now());Wake();}return Status();}
    }
    internal void HintPending()
    {
        lock(gate){if(connected&&!disposed&&!nativeSwitch&&!blocked&&!recovering&&!wanted&&now()>=warmUntil){WarmLocked(now());Wake();}}
    }
    internal AstroBrainDecision Exchange(AstroBrainReport report,AstroPressureReading sample)
    {
        if(report.Session==Guid.Empty||report.State is not ("unloaded" or "loading" or "ready" or "faulted" or "stopping")||
            report.ModelMiB is <1 or >262144||report.Pid<0||report.Activation<0)
            throw new ArgumentException("Invalid brain controller report.");
        lock(gate)
        {
            if(disposed||stopping.IsCancellationRequested)return new("hold","astro_stopping",false);
            try{
            long t=now();
            if(!connected||session!=report.Session){
                if(connected&&session!=report.Session&&state!="stopping")
                    return new("hold","controller_already_registered",false);
                if(active!=0)return new("hold","brain_draining",false);
                bool sameController=session==report.Session;
                session=report.Session;connected=true;
                if(!sameController)activation=0;
                lastUse=t;
                if(warmUntil<t)warmUntil=0;
                wanted=report.State=="ready"||report.State=="loading";
                blocked=false;recover=false;recovering=false;clearSince=0;beforeLoadMiB=null;observedModelMiB=0;
                ResetEpoch();ReleaseRetired();
            }
            free=sample.FreeMiB;learned=sample.Learned;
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
            // Owner-requested native model switching is not game-pressure
            // cancellation. Drain the actual resident leases before unloading;
            // do not let idle warming or feed ratings reload during the switch.
            if(nativeSwitch){
                wanted=false;recover=false;beforeLoadMiB=null;reason="native_model_switch";
                return new(active>0?"hold":"unload",reason,false);
            }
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
            }finally{Pulse();}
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
    // Exclusive inhibition of the managed resident model. No arbitrary
    // process termination, and no cancellation of active resident leases.
    // The controller must explicitly report the unloaded lifecycle state.
    internal async Task<NativeSwitchLease?> AcquireNativeSwitchAsync(CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        NativeSwitchLease lease;
        lock(gate){
            if(session==Guid.Empty)return null; // no enrolled controller to command
            if(disposed||!connected||stopping.IsCancellationRequested)
                throw new AstroResidencyBlocked("brain_controller_unavailable");
            if(nativeSwitch)throw new AstroResidencyBlocked("native_model_switch_busy");
            nativeSwitch=true;wanted=false;warmUntil=0;recover=false;
            reason="native_model_switch";
            lease=new(this,session);Pulse();Wake();
        }
        using var deadline=CancellationTokenSource.CreateLinkedTokenSource(ct,stopping);
        deadline.CancelAfter(TimeSpan.FromSeconds(45));
        try{
            while(true){
                deadline.Token.ThrowIfCancellationRequested();
                Task changed;
                lock(gate){
                    if(disposed||!connected||session!=lease.Session)
                        throw new AstroResidencyBlocked("brain_controller_unavailable");
                    if(active==0&&state=="unloaded")return lease;
                    changed=evaluated.Task;
                }
                await changed.WaitAsync(deadline.Token).ConfigureAwait(false);
            }
        }catch(OperationCanceledException) when(!ct.IsCancellationRequested&&!stopping.IsCancellationRequested){
            lease.Dispose();throw new AstroResidencyBlocked("native_model_unload_timeout");
        }catch{lease.Dispose();throw;}
    }
    internal sealed class NativeSwitchLease(AstroBrainResidency owner,Guid session):IDisposable
    {
        AstroBrainResidency? current=owner;
        internal Guid Session{get;}=session;
        public void Dispose(){
            var parent=Interlocked.Exchange(ref current,null);
            if(parent==null)return;
            lock(parent.gate){
                parent.nativeSwitch=false;
                // Do not automatically restore an old idle allocation.
                // A new user activation or queued demand can warm it again.
                parent.Pulse();parent.Wake();
            }
        }
    }
    internal async Task<Lease?> AcquireAsync(bool wake,CancellationToken ct)
    {
        long initialEvaluation;
        lock(gate){
            if(session==Guid.Empty)return null; // existing non-managed installations
            if(disposed||!connected)throw new AstroResidencyBlocked("brain_controller_unavailable");
            if(nativeSwitch)throw new AstroResidencyBlocked("native_model_switch");
            if(blocked||recovering)throw new AstroResidencyBlocked(reason);
            initialEvaluation=evaluation;
            if(wake){waiters++;WarmLocked(now());Wake();}
        }
        using var deadline=CancellationTokenSource.CreateLinkedTokenSource(ct,stopping);
        deadline.CancelAfter(TimeSpan.FromSeconds(120));
        try{
            while(true){
                Task changed;
                deadline.Token.ThrowIfCancellationRequested();
                lock(gate){
                    if(disposed||!connected||stopping.IsCancellationRequested)
                        throw new AstroResidencyBlocked("brain_controller_unavailable");
                    if(nativeSwitch)throw new AstroResidencyBlocked("native_model_switch");
                    if(blocked||recovering)throw new AstroResidencyBlocked(reason);
                    if(wanted&&state=="ready"){active++;lastUse=now();Wake();return new(this,epoch.Token);}
                    if(!wake||(evaluation!=initialEvaluation&&reason is ("insufficient_reload_headroom" or "vram_unknown")))
                        throw new AstroResidencyBlocked(reason);
                    changed=evaluated.Task;
                }
                await changed.WaitAsync(deadline.Token).ConfigureAwait(false);
            }
        }
        catch(OperationCanceledException) when(!ct.IsCancellationRequested&&!stopping.IsCancellationRequested){
            throw new AstroResidencyBlocked("brain_load_timeout");
        }
        finally{if(wake)lock(gate){waiters--;Wake();}}
    }
    internal sealed class Lease(AstroBrainResidency owner,CancellationToken token):IDisposable
    {
        AstroBrainResidency? current=owner;
        internal CancellationToken Token{get;}=token;
        public void Dispose(){
            var parent=Interlocked.Exchange(ref current,null);
            if(parent!=null)lock(parent.gate){parent.active--;parent.lastUse=parent.now();parent.ReleaseRetired();parent.Pulse();parent.Wake();}
        }
    }
    public void Dispose(){lock(gate){disposed=true;connected=false;retired.Add((epoch,epoch.CancelAsync()));ReleaseRetired();Pulse();}}
}
internal sealed record AstroPressureReading(long? FreeMiB,long? RamMiB,bool Fullscreen,bool LearnedRunning,int Learned);
