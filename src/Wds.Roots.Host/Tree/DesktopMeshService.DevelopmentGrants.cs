// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Text.Json;
using System.Text.Json.Nodes;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

internal sealed partial class DesktopMeshService
{
    const string DevelopmentControlPrefix="lotus.cognitive.development.";
    internal static bool IsDevelopmentControl(string op)=>op is
        "lotus.cognitive.development.catalog.v1" or "lotus.cognitive.development.start.v1" or
        "lotus.cognitive.development.status.v1" or "lotus.cognitive.development.resume.v1" or
        "lotus.cognitive.development.cancel.v1";
    sealed record DevelopmentJob(Guid Run,Guid Grant,string Actor,string Objective,string GrantDigest,
        string Status,DateTimeOffset At,string? Detail=null,bool PublishOnCompletion=false,
        Guid? ParentRun=null,Guid? Session=null,string? ContinuationContext=null);
    string GrantFile=>Path.Combine(_directory,"development-grants.json");
    string JobDirectory=>Path.Combine(_directory,"DevelopmentJobs");
    Task? developmentJobTask;
    CancellationTokenSource? developmentJobStop;
    Guid developmentJobRun;
    string? developmentJobActor;
    Guid developmentJobGrant;

    DevelopmentWorkspaceGrant[] ReadGrants()
    {
        if(!File.Exists(GrantFile))return [];
        var grants=ReadDevelopmentFile<DevelopmentWorkspaceGrant[]>(GrantFile,256*1024);
        if(grants.Length>32||grants.Select(g=>g.Id).Distinct().Count()!=grants.Length)
            throw new InvalidDataException("Development grant catalog.");
        foreach(var g in grants)g.Validate();
        return grants;
    }
    static string GrantDigest(DevelopmentWorkspaceGrant grant)=>
        DevelopmentDigest(JsonSerializer.SerializeToUtf8Bytes(grant,DevelopmentJson));
    internal DevelopmentWorkspaceGrant[] ListDevelopmentGrants()
    {lock(_gate)return ReadGrants();}
    internal DevelopmentWorkspaceGrant SaveDevelopmentGrant(DevelopmentWorkspaceGrant grant)
    {
        grant.Validate();
        DevelopmentWorkspace.ValidateSourceGrant(grant.Workspace,grant.Scope);
        lock(_gate){
            if(grant.Peer!=null&&(!CognitiveBound(grant.Peer)||grant.Peer==_identity.Pin))
                throw new ArgumentException("Select a currently bound peer.");
            // Grants are immutable. Use a new ID to change scope or consent.
            var grants=ReadGrants();
            var existing=grants.SingleOrDefault(x=>x.Id==grant.Id);
            if(existing!=null){
                if(GrantDigest(existing)!=GrantDigest(grant))throw new ArgumentException("Grant ID already used.");
                return existing;
            }
            if(grants.Length>=32)throw new InvalidOperationException("Workspace grant limit.");
            PoeticProvider.Atomic(GrantFile,grants.Append(grant).ToArray());return grant;
        }
    }
    internal void RemoveDevelopmentGrant(Guid id)
    {
        lock(_gate){
            PoeticProvider.Atomic(GrantFile,ReadGrants().Where(x=>x.Id!=id).ToArray());
            if(developmentJobGrant==id)developmentJobStop?.Cancel();
        }
    }
    bool DevelopmentActorAllowed(string actor)=>actor==_identity.Pin||CognitiveAccess(actor).Allowed;
    DevelopmentWorkspaceGrant RequireDevelopmentGrant(Guid id,string actor)
    {
        var g=ReadGrants().SingleOrDefault(x=>x.Id==id);
        if(g==null||actor!=_identity.Pin&&(g.Peer!=actor||!DevelopmentActorAllowed(actor)))
            throw new ArgumentException("Workspace grant unavailable.");
        return g;
    }
    string JobPath(Guid run)
    {
        if(run==Guid.Empty)throw new ArgumentException("Development run ID.");
        return Path.Combine(JobDirectory,run.ToString("N")+".json");
    }
    DevelopmentJob ReadJob(Guid run)
    {
        var job=ReadDevelopmentFile<DevelopmentJob>(JobPath(run),64*1024);
        if(job.Run!=run||job.Grant==Guid.Empty||!PoeticCache.IsDigest(job.GrantDigest))
            throw new InvalidDataException("Development job identity.");
        return job;
    }
    void WriteJob(DevelopmentJob job)
    {PoeticProvider.EnsurePrivate(JobDirectory);PoeticProvider.Atomic(JobPath(job.Run),job);}
    DevelopmentJob AuthorizedJob(Guid run,string actor)
    {
        var job=ReadJob(run);
        if(actor!=_identity.Pin&&job.Actor!=actor)throw new ArgumentException("Run unavailable.");
        if(actor!=_identity.Pin){
            var grant=RequireDevelopmentGrant(job.Grant,actor);
            if(job.GrantDigest!=GrantDigest(grant))throw new IOException("Workspace grant changed.");
        }
        return job;
    }
    DevelopmentJobView JobView(DevelopmentJob job)
    {
        string status=job.Status,stage="",detail=job.Detail??"";
        string[] operations=[],completed=[];int changes=0;
        string path=Path.Combine(DevelopmentDirectory(job.Run),"result.json");
        if(File.Exists(path)){
            var result=ReadDevelopmentFile<DevelopmentResult>(path,8*1024*1024);
            if(result.Run!=job.Run)throw new InvalidDataException("Development result correlation.");
            status=result.Status;
            operations=result.Operations;
            completed=result.Operations.Where(result.Outcomes.ContainsKey).ToArray();
            changes=result.Changes.Length;
            stage=result.Persistence?.Cursor?.Operation??result.Events.LastOrDefault()?.Operation??"";
            // The remote projection intentionally contains no raw evidence,
            // absolute paths, source text, diagnostics, or model output.
            detail=result.Events.LastOrDefault()?.Kind??"";
        }
        string? publication=null;
        string receiptPath=Path.Combine(DevelopmentDirectory(job.Run),"apply.json");
        if(File.Exists(receiptPath))
            publication=ReadDevelopmentFile<DevelopmentApplyReceipt>(receiptPath,8*1024*1024).Status;
        else if(status=="Completed")publication=changes==0?"NoChanges":
            job.Detail?.StartsWith("Publication",StringComparison.Ordinal)==true?"Blocked":"Staged";
        if(job.Detail?.StartsWith("Publication",StringComparison.Ordinal)==true)detail=job.Detail;
        if(developmentJobRun==job.Run)status="Running";
        else if(status is "Queued" or "Running")status="Interrupted";
        return new(job.Run,job.Grant,status,operations,completed,changes,stage,detail,
            job.Session??job.Run,job.ParentRun,publication);
    }
    internal DevelopmentGrantCatalog DevelopmentCatalog(string? actor=null)
    {
        actor??=_identity.Pin;
        lock(_gate){
            if(!DevelopmentActorAllowed(actor))throw new ArgumentException("Development control unavailable.");
            var grants=ReadGrants().Where(g=>actor==_identity.Pin||g.Peer==actor).ToArray();
            var ids=grants.Select(g=>g.Id).ToHashSet();
            var jobs=new List<DevelopmentJob>();
            if(Directory.Exists(JobDirectory)){
                foreach(string file in Directory.EnumerateFiles(JobDirectory,"*.json").Take(257)){
                    if(jobs.Count>=256)throw new IOException("Development job catalog limit.");
                    if(!Guid.TryParseExact(Path.GetFileNameWithoutExtension(file),"N",out Guid run))continue;
                    var job=ReadJob(run);
                    if(actor==_identity.Pin||job.Actor==actor&&ids.Contains(job.Grant))jobs.Add(job);
                }
            }
            return new(grants.Select(g=>new DevelopmentGrantView(g.Id,g.Label,g.Implement,g.ValidationProfile!=null)).ToArray(),
                jobs.OrderByDescending(j=>j.At).Take(32).Select(JobView).ToArray());
        }
    }
    internal DevelopmentJobView DevelopmentJobStatus(Guid run,string? actor=null)
    {lock(_gate)return JobView(AuthorizedJob(run,actor??_identity.Pin));}

    // Owner-only conversation lineage. Each turn has a new transactional
    // snapshot, but the stable session identity and previous messages remain.
    // Never accept context or source supplied by an untrusted caller.
    List<DevelopmentJob> ConversationChain(DevelopmentJob last)
    {
        var chain=new List<DevelopmentJob>();var seen=new HashSet<Guid>();
        for(var item=last;;){
            if(!seen.Add(item.Run)||chain.Count>=256||item.Grant!=last.Grant||
                item.Actor!=_identity.Pin||(item.Session??item.Run)!=(last.Session??last.Run))
                throw new InvalidDataException("Development conversation lineage.");
            chain.Add(item);
            if(item.ParentRun is not Guid parent)break;
            item=ReadJob(parent);
        }
        chain.Reverse();return chain;
    }
    string? TurnSummary(DevelopmentJob job)
    {
        string path=Path.Combine(DevelopmentDirectory(job.Run),"result.json");
        if(!File.Exists(path))return null;
        var result=ReadDevelopmentFile<DevelopmentResult>(path,8*1024*1024);
        if(result.Run!=job.Run)throw new InvalidDataException("Conversation result identity.");
        return result.Outcomes.GetValueOrDefault(DevelopmentOperations.Implement)??
            result.Outcomes.GetValueOrDefault(DevelopmentOperations.Architecture)??
            result.Outcomes.GetValueOrDefault(DevelopmentOperations.Understand);
    }
    static string BoundConversation(string text,int max)=>text.Length<=max?text:
        text[..(char.IsHighSurrogate(text[max-1])?max-1:max)]+" [excerpt]";
    string BuildContinuation(DevelopmentJob parent)
    {
        var chain=ConversationChain(parent);
        var text=new System.Text.StringBuilder("Original project request:\n")
            .Append(BoundConversation(chain[0].Objective,700));
        foreach(var turn in chain.TakeLast(2)){
            text.Append("\nPrevious request: ").Append(BoundConversation(turn.Objective,450))
                .Append("\nPrevious outcome: ").Append(BoundConversation(TurnSummary(turn)??"No summary.",550));
        }
        return BoundConversation(text.ToString(),3100);
    }
    internal DevelopmentConversation DevelopmentConversationHistory(Guid run)
    {
        lock(_gate){
            var job=AuthorizedJob(run,_identity.Pin);
            var chain=ConversationChain(job);
            return new(job.Session??job.Run,chain.TakeLast(32).Select(turn=>{
                var view=JobView(turn);
                return new DevelopmentConversationTurn(turn.Run,turn.Objective,view.Status,
                    TurnSummary(turn),view.Publication);
            }).ToArray());
        }
    }
    internal DevelopmentJobView StartDevelopmentGrant(DevelopmentGrantStart start,string? actor=null)
    {
        actor??=_identity.Pin;
        lock(_gate){
            var grant=RequireDevelopmentGrant(start.Grant,actor);
            if((start.PublishOnCompletion||start.ParentRun!=null)&&
                (actor!=_identity.Pin||grant.Peer!=null||!grant.Implement))
                throw new ArgumentException("Publishing and conversation continuation require a local implementation grant.");
            var request=grant.Request(start.Run,start.Objective);request.Validate();
            string fingerprint=GrantDigest(grant);
            if(File.Exists(JobPath(start.Run))){
                var existing=AuthorizedJob(start.Run,actor);
                if(existing.Grant!=grant.Id||existing.Objective!=start.Objective||existing.Actor!=actor||
                    existing.ParentRun!=start.ParentRun||existing.PublishOnCompletion!=start.PublishOnCompletion)
                    throw new ArgumentException("Run ID already used.");
                return JobView(existing);
            }
            if(Directory.Exists(DevelopmentDirectory(start.Run)))throw new ArgumentException("Run ID already used.");
            if(Directory.Exists(JobDirectory)&&Directory.EnumerateFiles(JobDirectory,"*.json").Take(256).Count()>=256)
                throw new InvalidOperationException("Development job catalog limit.");
            RequireJobCapacity();
            Guid session=start.Run;string? context=null;
            if(start.ParentRun is Guid parentId){
                var parent=AuthorizedJob(parentId,actor);var view=JobView(parent);
                if(parent.Grant!=grant.Id||parent.Actor!=actor||parent.GrantDigest!=fingerprint||view.Status!="Completed")
                    throw new InvalidOperationException("Continue a completed turn with the same unchanged local project grant.");
                if(view.Changes>0&&view.Publication!="Committed")
                    throw new InvalidOperationException("Publish the previous turn before continuing so the fresh snapshot includes its files.");
                session=parent.Session??parent.Run;context=BuildContinuation(parent);
                request=request with{ContinuationContext=context};request.Validate();
            }
            var job=new DevelopmentJob(start.Run,grant.Id,actor,start.Objective,fingerprint,"Queued",DateTimeOffset.UtcNow,
                PublishOnCompletion:start.PublishOnCompletion,ParentRun:start.ParentRun,Session:session,ContinuationContext:context);
            WriteJob(job);LaunchDevelopmentJob(job,request,false);return JobView(job);
        }
    }
    internal DevelopmentJobView ResumeDevelopmentGrant(Guid run,string? actor=null)
    {
        actor??=_identity.Pin;
        lock(_gate){
            var job=AuthorizedJob(run,actor);
            var view=JobView(job);
            if(developmentJobRun==run)return view;
            if(view.Status is not ("Interrupted" or "Failed"))throw new ArgumentException("Run is not resumable.");
            RequireJobCapacity();
            var grant=RequireDevelopmentGrant(job.Grant,actor);
            if(job.GrantDigest!=GrantDigest(grant))throw new IOException("Workspace grant changed.");
            string directory=DevelopmentDirectory(run);
            bool resume=Directory.Exists(directory);
            if(resume&&!File.Exists(Path.Combine(directory,"result.json")))
                throw new IOException("Inspect incomplete workspace creation before resuming.");
            job=job with{Status="Queued",Detail=null,At=DateTimeOffset.UtcNow};WriteJob(job);
            LaunchDevelopmentJob(job,grant.Request(run,job.Objective) with{ContinuationContext=job.ContinuationContext},resume);return JobView(job);
        }
    }
    internal DevelopmentJobView CancelDevelopmentGrant(Guid run,string? actor=null)
    {
        lock(_gate){
            var job=AuthorizedJob(run,actor??_identity.Pin);
            if(developmentJobRun==run)developmentJobStop?.Cancel();
            return JobView(job);
        }
    }
    void RequireJobCapacity()
    {
        if(_lifetime.IsCancellationRequested||developmentJobTask is {IsCompleted:false}||
            poeticActive!=null||poeticPreparing||residentCognitiveRunning||developmentApplying)
            throw new InvalidOperationException("Development host busy.");
    }
    void LaunchDevelopmentJob(DevelopmentJob job,DevelopmentRequest request,bool resume)
    {
        var stop=CancellationTokenSource.CreateLinkedTokenSource(_lifetime.Token);
        developmentJobStop=stop;developmentJobRun=job.Run;developmentJobGrant=job.Grant;developmentJobActor=job.Actor;
        developmentJobTask=Task.Run(async ()=>{
            async Task Monitor(){
                try{
                    while(!stop.IsCancellationRequested){
                        lock(_gate){
                            var grant=RequireDevelopmentGrant(job.Grant,job.Actor);
                            if(GrantDigest(grant)!=job.GrantDigest)throw new IOException("Workspace grant changed.");
                        }
                        await Task.Delay(500,stop.Token);
                    }
                }catch(OperationCanceledException) when(stop.IsCancellationRequested){}
                catch(Exception e) when(e is not OutOfMemoryException){
                    new DevelopmentDiagnostics(_directory,job.Run).Error("grant-monitor",e);stop.Cancel();
                }
            }
            var monitor=Monitor();
            string status="Failed",detail="Run failed before execution.";
            try{
                var result=await RunDevelopmentCoreAsync(request,resume,stop.Token,managedJob:true);
                status=result.Status;detail=result.Events.LastOrDefault()?.Kind??"";
                if(job.PublishOnCompletion&&result.Status=="Completed"&&result.Changes.Length>0){
                    // Still inside the exclusive job, after native lease
                    // cleanup. No second job/apply can race this transaction.
                    try{
                        lock(_gate){
                            var grant=RequireDevelopmentGrant(job.Grant,job.Actor);
                            if(job.Actor!=_identity.Pin||grant.Peer!=null||GrantDigest(grant)!=job.GrantDigest)
                                throw new IOException("Local publish permission changed.");
                            stop.Token.ThrowIfCancellationRequested();
                            var open=OpenDevelopmentForApply(job.Run,stop.Token);
                            var preview=DevelopmentApplyTransaction.Preview(open.Saved.Request,open.Result,open.Workspace,open.ReceiptPath);
                            if(!preview.CanApply)throw new IOException("Publication conflicts or validation gate; staged files retained.");
                            var receipt=DevelopmentApplyTransaction.Apply(new(job.Run,preview.Revision),
                                open.Saved.Request,open.Result,open.Workspace,open.ReceiptPath,stop.Token);
                            detail="Publication "+receipt.Status;
                            new DevelopmentDiagnostics(_directory,job.Run).Write("publish",detail+" · "+preview.Workspace);
                        }
                    }catch(Exception e) when(e is not OutOfMemoryException){
                        detail="Publication blocked: "+DevelopmentDiagnostics.Summary(e);
                        new DevelopmentDiagnostics(_directory,job.Run).Error("publish",e);
                    }
                }
            }catch(OperationCanceledException){status="Interrupted";detail="Cancelled or grant withdrawn.";}
            catch(Exception e) when(e is not OutOfMemoryException){detail=e.GetType().Name;}
            finally{
                try{stop.Cancel();await monitor;}
                finally{
                    lock(_gate){
                        try{WriteJob(job with{Status=status,Detail=detail,At=DateTimeOffset.UtcNow});}
                        finally{
                            developmentJobStop=null;developmentJobRun=Guid.Empty;developmentJobGrant=Guid.Empty;
                            developmentJobActor=null;stop.Dispose();
                        }
                    }
                }
            }
        });
    }
    async Task DrainDevelopmentJobAsync()
    {
        Task? task;
        lock(_gate){developmentJobStop?.Cancel();task=developmentJobTask;}
        if(task!=null)try{await task;}catch(Exception e) when(e is not OutOfMemoryException){
            Console.Error.WriteLine("Development job shutdown: "+e.GetType().Name);
        }
    }

    object DevelopmentControl(string member,string op,JsonNode? data)
    {
        if(!DevelopmentActorAllowed(member))throw new ArgumentException("Development compute grant unavailable.");
        if(op==DevelopmentControlPrefix+"catalog.v1")return DevelopmentCatalog(member);
        if(op==DevelopmentControlPrefix+"start.v1")return StartDevelopmentGrant(
            data?.Deserialize<DevelopmentGrantStart>(WireOptions)??throw new ArgumentException("Development start request."),member);
        var request=data?.Deserialize<DevelopmentJobRequest>(WireOptions)??throw new ArgumentException("Development job request.");
        return op switch{
            DevelopmentControlPrefix+"status.v1"=>DevelopmentJobStatus(request.Run,member),
            DevelopmentControlPrefix+"resume.v1"=>ResumeDevelopmentGrant(request.Run,member),
            DevelopmentControlPrefix+"cancel.v1"=>CancelDevelopmentGrant(request.Run,member),
            _=>throw new ArgumentException("Unsupported development control.")
        };
    }
}
