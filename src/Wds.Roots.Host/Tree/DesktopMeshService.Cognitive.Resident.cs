// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

internal sealed partial class DesktopMeshService
{
    ResidentCognitiveBackend? residentCognitive;
    ResidentCognitiveBackend.Observation? residentObservation;
    Task? residentMonitor;
    bool residentCognitiveRunning;

    internal void StartResidentCognitive(ResidentCognitiveBackend? supplied=null)
    {
        if(residentCognitive!=null)throw new InvalidOperationException("Resident intelligence already started.");
        var backend=supplied??new ResidentCognitiveBackend();
        residentCognitive=backend;
        residentMonitor=Task.Run(async()=>{
            try{
                while(!_lifetime.IsCancellationRequested){
                    var residency=BrainResidency.Observation;
                    var observation=residency.Ready?await backend.ProbeAsync(_lifetime.Token):new ResidentCognitiveBackend.Observation(null,true);
                    var previous=Interlocked.Exchange(ref residentObservation,observation);
                    if(previous!=observation)KickCognitive();
                    // Managed controllers announce readiness and disconnect. Only
                    // legacy providers or an unsuccessful ready probe need retries.
                    using var next=CancellationTokenSource.CreateLinkedTokenSource(_lifetime.Token);
                    if(!residency.Managed||residency.Ready&&observation.Model==null)
                        next.CancelAfter(TimeSpan.FromSeconds(residency.Managed?2:5));
                    try{await BrainResidency.WaitForStateChangeAsync(residency.Version,next.Token);}
                    catch(OperationCanceledException) when(!_lifetime.IsCancellationRequested){}
                }
            }catch(OperationCanceledException) when(_lifetime.IsCancellationRequested){}
        });
    }
    async Task StopResidentCognitiveAsync()
    {
        if(residentMonitor!=null)await residentMonitor;
        await DrainEmotionAsync();
        residentCognitive?.Dispose();
    }
    bool MayUseResident(string actor)=>actor==_identity.Pin||CognitiveCreatorGrant(actor)==AstroCapabilityAccess.PairedCognitivePermit;

    async Task ExecuteResidentCognitiveAsync(CognitiveTurn turn,ResidentCognitiveBackend.Provider provider)
    {
        var backend=residentCognitive??throw new CognitiveCapacityChanged("Six Stars intelligence is unavailable.");
        AstroBrainResidency.Lease? lease;
        try{lease=await BrainResidency.AcquireAsync(false,_lifetime.Token);}
        catch(AstroResidencyBlocked){throw new CognitiveCapacityChanged("Astro is releasing or warming resident intelligence; retrying.");}
        using var brainLease=lease;
        string creator=turn.Info.Owner;
        AstroComputeRuntime? runtime;
        IDisposable? reservation;
        lock(_gate){
            if(!MayUseResident(creator))throw new IOException("Existing intelligence pairing withdrawn.");
            if(residentCognitiveRunning||poeticPreparing||poeticActive!=null)
                throw new CognitiveCapacityChanged("Local intelligence slot is busy; retrying.");
            runtime=compute;
            reservation=runtime?.ReserveResident(true);
            if(runtime!=null&&reservation==null||runtime==null&&creator!=_identity.Pin)
                throw new CognitiveCapacityChanged("Astro request capacity changed; retrying.");
            residentCognitiveRunning=true;
        }
        using var stop=CancellationTokenSource.CreateLinkedTokenSource(_lifetime.Token,lease?.Token??CancellationToken.None);
        stop.CancelAfter(TimeSpan.FromMinutes(5));
        var ct=stop.Token;
        void Require(){
            ct.ThrowIfCancellationRequested();
            if(!MayUseResident(creator)||!ReferenceEquals(runtime,Volatile.Read(ref compute))||
                runtime!=null&&!runtime.MayContinueResident(true))
                throw new IOException("Lotus creator grant or Astro resident request lease withdrawn.");
        }
        async Task Watch(){
            try{while(!ct.IsCancellationRequested){Require();await Task.Delay(250,ct);}}
            catch(OperationCanceledException) when(ct.IsCancellationRequested){}
            catch(IOException){stop.Cancel();}
        }
        void Stage(string text)=>CognitiveStore.Record(turn,"Stage",_identity.Pin,text);
        Task watch=Task.CompletedTask;
        try{
            Require();watch=Watch();
            var verified=await backend.ProbeAsync(ct);
            if(verified.Model!=provider)throw new CognitiveCapacityChanged("Six Stars is changing models or becoming ready; retrying.");
            Stage("Using already-loaded Six Stars "+ResidentCognitiveBackend.ModelFile+
                $" · {provider.Context:N0} token slot · no additional model load. Experimental page transfer not used for this turn.");
            var context=new CognitiveContext(turn);var folded=new HashSet<int>();int[] tokens;
            IReadOnlyDictionary<int,int>? scores=null;
            try{tokens=await backend.TemplateAsync(context.Build(folded),provider,ct);}
            catch(ResidentCognitiveBackend.ContextException){
                var order=context.FoldOrder();
                if(order.Length==0)throw new CognitiveContextLimit();
                folded.UnionWith(order);
                try{await backend.TemplateAsync(context.Build(folded),provider,ct);}
                catch(ResidentCognitiveBackend.ContextException){throw new CognitiveContextLimit();}
                scores=await backend.RankAsync(provider,turn,context.RankingCandidates(),ct);
                order=context.FoldOrder(scores);folded.Clear();
                int count=0;
                while(true){
                    try{tokens=await backend.TemplateAsync(context.Build(folded),provider,ct);break;}
                    catch(ResidentCognitiveBackend.ContextException) when(count<order.Length){
                        int next=Math.Min(order.Length,count+Math.Max(1,(order.Length-count)/4));
                        for(;count<next;count++)folded.Add(order[count]);
                    }
                    catch(ResidentCognitiveBackend.ContextException){throw new CognitiveContextLimit();}
                }
            }
            Stage($"Context compiled: objective, {context.PriorInstructions} prior instructions, {context.PriorOutputs-folded.Count}/{context.PriorOutputs} prior outputs, current instruction · {tokens.Length:N0} tokens. "+
                (folded.Count==0?"All prior outputs retained.":$"{folded.Count} older outputs folded; available for recall."));
            Require();
            if((await backend.ProbeAsync(ct)).Model!=provider)
                throw new CognitiveCapacityChanged("Six Stars model changed before generation; retrying.");
            var result=await backend.CompleteAsync(provider,tokens,ct);
            Require();
            CognitiveStore.Record(turn,"Output",_identity.Pin,result.Text,result.Metrics);
        }
        catch(OperationCanceledException) when(lease?.Token.IsCancellationRequested==true&&!_lifetime.IsCancellationRequested){
            throw new CognitiveCapacityChanged("Astro suspended resident intelligence for desktop GPU resources.");
        }
        catch(ResidentCognitiveBackend.BusyException){
            throw new CognitiveCapacityChanged("The already-loaded Six Stars model is busy; retrying.");
        }
        catch(HttpRequestException){
            throw new CognitiveCapacityChanged("Six Stars connection interrupted; retrying.");
        }
        finally{
            try{stop.Cancel();await watch;}finally{
                reservation?.Dispose();
                lock(_gate)residentCognitiveRunning=false;
            }
        }
    }
}
