// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Text.Json.Nodes;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

// Ephemeral, bounded Axon job, using the resident Gemma slot and the existing
// cognitive admission lease. No raw prompt/result is written to Tree or logs.
// Submit/poll avoids holding an Encounter transport or the mesh lock through inference.
internal sealed partial class DesktopMeshService
{
    const string EmotionOp="lotus.cognitive.emotion.v1";
    sealed class EmotionJob(string actor,string id,bool encounter,long permit)
    {
        internal string Actor {get;}=actor;
        internal string Id {get;}=id;
        internal bool Encounter {get;}=encounter;
        internal long Permit {get;}=permit;
        internal DateTimeOffset Expires=DateTimeOffset.UtcNow.AddSeconds(55);
        internal string? Vector;
        internal string Status="running";
        internal CancellationTokenSource? Stop;
    }
    readonly Dictionary<(string Actor,string Id),EmotionJob> emotionJobs=new();
    Task? emotionExecution;
    bool EmotionAllowed(string member,bool encounter,long permit)=>
        (encounter?EncounterAllowed(member):PrivateAllowed(member))&&
        CognitiveCreatorGrant(member)==permit&&
        permit==AstroCapabilityAccess.PairedCognitivePermit;

    // Called inside HandleCognitiveControl's existing gate and binding check.
    JsonObject HandleEmotion(string member,JsonObject request,bool encounter)
    {
        if(request["data"] is not JsonObject data)return Error("invalid_request");
        if(S(data,"schema")!=EmotionVector27.Schema||
            !Guid.TryParseExact(S(data,"id"),"D",out var id)||id==Guid.Empty)
            return Error("invalid_request");
        string jobId=id.ToString("D"),action=S(data,"action");
        var access=CognitiveAccess(member);
        // Match the existing resident Gemma ownership/pairing policy; a public
        // knowledge binding or broad discovery alone is not an inference grant.
        if(!access.Allowed||access.Permit!=AstroCapabilityAccess.PairedCognitivePermit)
            return Error("lotus_compute_not_granted");
        var now=DateTimeOffset.UtcNow;
        foreach(var key in emotionJobs.Where(x=>x.Value.Expires<=now&&x.Value.Status!="running").Select(x=>x.Key).ToArray())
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
        if(_lifetime.IsCancellationRequested||emotionJobs.Count>=64||residentCognitiveRunning||poeticPreparing||poeticActive!=null||cognitiveStore?.HasPending()==true)
            return Error("lotus_leader_busy");
        var backend=residentCognitive;
        var provider=Volatile.Read(ref residentObservation)?.Model;
        var runtime=compute;
        if(backend==null||provider==null||runtime==null)return Error("lotus_resident_waiting");
        var reservation=runtime.ReserveResident(true);
        if(reservation==null)return Error("lotus_astro_resource_limit");
        var stop=CancellationTokenSource.CreateLinkedTokenSource(_lifetime.Token);
        stop.CancelAfter(TimeSpan.FromSeconds(45));
        var job=new EmotionJob(member,jobId,encounter,access.Permit.Value){Stop=stop};
        emotionJobs.Add(k,job);residentCognitiveRunning=true;
        emotionExecution=Task.Run(()=>ExecuteEmotionAsync(job,post,backend,provider,runtime,reservation,stop));
        return EmotionReply(job);
    }
    JsonObject EmotionReply(EmotionJob job)
    {
        var response=Message(EmotionOp);response["session"]=true;
        response["data"]=new JsonObject{
            ["id"]=job.Id,["schema"]=EmotionVector27.Schema,["status"]=job.Status,["vector"]=job.Vector};
        return response;
    }
    async Task ExecuteEmotionAsync(EmotionJob job,string post,ResidentCognitiveBackend backend,
        ResidentCognitiveBackend.Provider provider,AstroComputeRuntime runtime,IDisposable reservation,CancellationTokenSource stop)
    {
        var ct=stop.Token;string status="failed";string? vector=null;
        bool Allowed()=>EmotionAllowed(job.Actor,job.Encounter,job.Permit)&&
            ReferenceEquals(runtime,Volatile.Read(ref compute))&&runtime.MayContinueResident(true);
        void Require(){ct.ThrowIfCancellationRequested();if(!Allowed())throw new IOException("Emotion lease withdrawn.");}
        async Task Watch(){
            try{while(!ct.IsCancellationRequested){if(!Allowed()){stop.Cancel();return;}await Task.Delay(250,ct);}}
            catch(OperationCanceledException) when(ct.IsCancellationRequested){}
        }
        Task watch=Task.CompletedTask;
        try{
            Require();watch=Watch();
            if((await backend.ProbeAsync(ct)).Model!=provider)throw new IOException("Gemma provider changed.");
            var tokens=await backend.TemplateAsync(EmotionVector27.Prompt(post),provider,ct);
            Require();
            // 28 numbers fit well within this small completion budget.
            var result=await backend.CompleteAsync(provider,tokens,ct,160,0,EmotionVector27.Grammar);
            Require();
            if(EmotionVector27.TryParse(result.Text,out var values)){
                vector=EmotionVector27.Canonical(values);status="ready";
            }else status="invalid_vector";
        }catch(Exception e) when(e is not OutOfMemoryException){status=ct.IsCancellationRequested?"cancelled":"failed";}
        finally{
            try{stop.Cancel();await watch;}
            finally{
                lock(_gate){
                    job.Status=status;job.Vector=vector;job.Expires=DateTimeOffset.UtcNow.AddSeconds(30);
                    job.Stop=null;residentCognitiveRunning=false;reservation.Dispose();
                }
                stop.Dispose();KickCognitive();
            }
        }
    }
}
