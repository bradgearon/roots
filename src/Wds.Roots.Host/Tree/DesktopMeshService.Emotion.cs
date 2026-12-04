// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Text.Json.Nodes;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

// Ephemeral, bounded per-post jobs on the resident Gemma service. Each job
// takes its own Astro reservation; simultaneous work never starts another model.
internal sealed partial class DesktopMeshService
{
    const string EmotionOp="lotus.cognitive.emotion.v1";
    const int EmotionQueuePerActor=12,EmotionQueueTotal=48;
    sealed class EmotionJob(string actor,string id,bool encounter,long permit)
    {
        internal string Actor {get;}=actor;
        internal string Id {get;}=id;
        internal bool Encounter {get;}=encounter;
        internal long Permit {get;}=permit;
        internal DateTimeOffset Expires=DateTimeOffset.UtcNow.AddSeconds(90);
        internal string? Vector;
        internal string Status="queued";
        internal CancellationTokenSource? Stop;
        internal Task? Work;
        internal long Order;
    }
    readonly Dictionary<(string Actor,string Id),EmotionJob> emotionJobs=new();
    int emotionActive;
    long emotionOrder;
    DateTimeOffset emotionYieldUntil;
    bool EmotionAllowed(string member,bool encounter,long permit)=>
        (encounter?EncounterAllowed(member):PrivateAllowed(member))&&
        CognitiveCreatorGrant(member)==permit&&
        permit==AstroCapabilityAccess.PairedCognitivePermit;

    // Called inside the existing cognitive control gate and binding check.
    JsonObject HandleEmotion(string member,JsonObject request,bool encounter)
    {
        if(request["data"] is not JsonObject data)return Error("invalid_request");
        if(S(data,"schema")!=EmotionVector27.Schema||
            !Guid.TryParseExact(S(data,"id"),"D",out var id)||id==Guid.Empty)
            return Error("invalid_request");
        string jobId=id.ToString("D"),action=S(data,"action");
        var access=CognitiveAccess(member);
        if(!access.Allowed||access.Permit!=AstroCapabilityAccess.PairedCognitivePermit)
            return Error("lotus_compute_not_granted");
        var now=DateTimeOffset.UtcNow;
        foreach(var key in emotionJobs.Where(x=>x.Value.Expires<=now&&x.Value.Work?.IsCompleted==true).Select(x=>x.Key).ToArray())
            emotionJobs.Remove(key);
        var k=(member,jobId);
        if(emotionJobs.TryGetValue(k,out var existing)){
            if(existing.Encounter!=encounter||existing.Permit!=access.Permit)return Error("lotus_compute_not_granted");
            if(action=="cancel"){existing.Stop?.Cancel();return EmotionReply(existing);}
            if(action!="start"&&action!="poll")return Error("invalid_request");
            return EmotionReply(existing);
        }
        if(action!="start")return Error("emotion_job_expired");
        string post=S(data,"text");
        if(post.Length is <1 or >1100||string.IsNullOrWhiteSpace(post))return Error("invalid_request");
        if(_lifetime.IsCancellationRequested||emotionJobs.Count>=128||
            emotionJobs.Values.Count(j=>j.Status is "queued" or "running")>=EmotionQueueTotal||
            emotionJobs.Values.Count(j=>j.Actor==member&&j.Status is "queued" or "running")>=EmotionQueuePerActor)
            return Error("lotus_leader_busy");
        if(residentCognitive==null||compute==null)return Error("lotus_resident_waiting");
        var stop=CancellationTokenSource.CreateLinkedTokenSource(_lifetime.Token);
        stop.CancelAfter(TimeSpan.FromSeconds(85));
        var job=new EmotionJob(member,jobId,encounter,access.Permit.Value){Stop=stop,Order=++emotionOrder};
        emotionJobs.Add(k,job);
        job.Work=Task.Run(()=>ExecuteEmotionAsync(job,post,stop));
        return EmotionReply(job);
    }
    JsonObject EmotionReply(EmotionJob job)
    {
        var response=Message(EmotionOp);response["session"]=true;
        response["data"]=new JsonObject{
            ["id"]=job.Id,["schema"]=EmotionVector27.Schema,["status"]=job.Status,["vector"]=job.Vector};
        return response;
    }
    async Task DrainEmotionAsync()
    {
        Task[] pending;lock(_gate)pending=emotionJobs.Values.Select(j=>j.Work).OfType<Task>().ToArray();
        await Task.WhenAll(pending);
    }
    async Task ExecuteEmotionAsync(EmotionJob job,string post,CancellationTokenSource stop)
    {
        var ct=stop.Token;string status="failed";string? vector=null;
        AstroBrainResidency.Lease? brainLease=null;
        CancellationTokenSource? brainStop=null;
        ResidentCognitiveBackend? backend=null;
        ResidentCognitiveBackend.Provider? provider=null;
        AstroComputeRuntime? runtime=null;
        IDisposable? reservation=null;
        Task watch=Task.CompletedTask;
        bool Allowed()=>EmotionAllowed(job.Actor,job.Encounter,job.Permit)&&
            ReferenceEquals(runtime,Volatile.Read(ref compute))&&runtime?.MayContinueResident(true)==true;
        void Require(){ct.ThrowIfCancellationRequested();if(!Allowed())throw new IOException("Emotion lease withdrawn.");}
        async Task Watch(){
            try{while(!ct.IsCancellationRequested){if(!Allowed()){stop.Cancel();return;}await Task.Delay(250,ct);}}
            catch(OperationCanceledException) when(ct.IsCancellationRequested){}
        }
        try{
            if(!EmotionAllowed(job.Actor,job.Encounter,job.Permit))throw new IOException("Emotion grant withdrawn.");
            // A bound and compute-authorized feed rating is a real demand,
            // but may not override game/VRAM pressure. Retain the brain
            // until this job ends, including its bounded queue wait.
            brainLease=await BrainResidency.AcquireAsync(true,ct);
            brainStop=CancellationTokenSource.CreateLinkedTokenSource(ct,brainLease?.Token??CancellationToken.None);
            ct=brainStop.Token;
            // Queue instead of rejecting the other visible posts. Keep a
            // normal cognitive/native turn exclusive. Existing Astro policy
            // and the actual resident slot count bound parallel completions.
            while(reservation==null){
                ct.ThrowIfCancellationRequested();
                // Queued feed ratings may have a residency lease but have
                // not reserved a compute slot. Yield that lease rather than
                // deadlock a Development run waiting to switch models.
                if(BrainResidency.NativeSwitchRequested)
                    throw new AstroResidencyBlocked("native_model_switch");
                lock(_gate){
                    if(!EmotionAllowed(job.Actor,job.Encounter,job.Permit))throw new IOException("Emotion grant withdrawn.");
                    var first=emotionJobs.Values.Where(j=>j.Status=="queued"&&j.Stop?.IsCancellationRequested==false)
                        .OrderBy(j=>j.Order).FirstOrDefault();
                    var model=Volatile.Read(ref residentObservation)?.Model;
                    bool cognitiveWaiting=cognitiveStore?.HasPending()==true;
                    if(ReferenceEquals(first,job)&&!poeticPreparing&&poeticActive==null&&
                        (!residentCognitiveRunning||emotionActive>0)&&
                        !(cognitiveWaiting&&emotionActive>0)&&DateTimeOffset.UtcNow>=emotionYieldUntil&&
                        model!=null&&emotionActive<Math.Min(4,model.Slots)&&residentCognitive!=null&&compute!=null){
                        runtime=compute;reservation=runtime.ReserveResident(true);
                        if(reservation!=null){
                            provider=model;backend=residentCognitive;emotionActive++;
                            residentCognitiveRunning=true;job.Status="running";
                        }
                    }
                }
                if(reservation==null)await Task.Delay(150,ct);
            }
            Require();watch=Watch();
            if(Volatile.Read(ref residentObservation)?.Model!=provider)throw new IOException("Gemma provider changed.");
            var tokens=await backend!.TemplateAsync(EmotionVector27.Prompt(post),provider!,ct);
            Require();
            var result=await backend.CompleteAsync(provider!,tokens,ct,160,0,EmotionVector27.Grammar);
            Require();
            if(EmotionVector27.TryParse(result.Text,out var values)){
                vector=EmotionVector27.Canonical(values);status="ready";
            }else status="invalid_vector";
        }catch(Exception e) when(e is not OutOfMemoryException){status=ct.IsCancellationRequested?"cancelled":"failed";}
        finally{
            try{stop.Cancel();await watch;}
            finally{
                lock(_gate){
                    job.Status=status;job.Vector=vector;job.Expires=DateTimeOffset.UtcNow.AddSeconds(45);job.Stop=null;
                    if(reservation!=null){
                        reservation.Dispose();emotionActive--;
                        if(emotionActive==0){
                            residentCognitiveRunning=false;
                            // Yield briefly to the durable cognitive queue;
                            // blocked durable work cannot starve feed ratings.
                            if(cognitiveStore?.HasPending()==true)emotionYieldUntil=DateTimeOffset.UtcNow.AddMilliseconds(3200);
                        }
                    }
                }
                brainStop?.Dispose();
                brainLease?.Dispose();
                stop.Dispose();KickCognitive();
            }
        }
    }
}
