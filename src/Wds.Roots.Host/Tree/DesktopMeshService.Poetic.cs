// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Net.Security;
using System.Text.Json;
using System.Text.Json.Nodes;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

internal sealed partial class DesktopMeshService
{
    const string PoeticOp="lotus.poetic.state.v4";
    PoeticPrepared? poeticProvider;
    string? poeticArmed;
    DateTimeOffset poeticArmUntil;
    bool poeticPreparing;
    long poeticPermit;
    PoeticLease? poeticActive;

    sealed class PoeticLease(PoeticPrepared provider,Guid run,string peer,bool incoming,
        AstroComputeRuntime? runtime,IDisposable? reservation,CancellationTokenSource stop)
    {
        internal PoeticPrepared Provider {get;}=provider;
        internal Guid Run {get;}=run;
        internal string Peer {get;}=peer;
        internal bool Incoming {get;}=incoming;
        internal AstroComputeRuntime? Runtime {get;}=runtime;
        internal IDisposable? Reservation {get;}=reservation;
        internal CancellationTokenSource Stop {get;}=stop;
        internal CancellationToken Token=>Stop.Token;
        internal TaskCompletionSource Done {get;}=new(TaskCreationOptions.RunContinuationsAsynchronously);
    }

    internal object PoeticStatus()
    {
        lock(_gate)return new {
            ready=poeticProvider!=null,preparing=poeticPreparing,busy=poeticActive!=null||residentCognitiveRunning,
            model=poeticProvider?.ModelName,profile=poeticProvider?.Profile,localPin=_identity.Pin,
            peers=_peers.Select(p=>new {pin=p.Pin,host=p.Host}).ToArray(),
            listening=_enabled&&_lan&&_listener!=null,
            armedPeer=poeticArmUntil>DateTimeOffset.UtcNow?poeticArmed:null,armUntil=poeticArmUntil,
            activeRun=poeticActive?.Run,receiving=poeticActive?.Incoming,
            astroSharing=compute?.Budget.Policy.Enabled??false,reciprocalOnly=compute?.Budget.Policy.ReciprocalOnly??false
        };
    }

    internal async Task<object> PreparePoeticAsync(PoeticPrepare request,CancellationToken ct,PoeticProvider? selected=null)
    {
        string? peer=string.IsNullOrWhiteSpace(request.ArmPeer)?null:request.ArmPeer;
        long permit;
        lock(_gate){
            if(residentCognitiveRunning||poeticPreparing||poeticActive!=null||_lifetime.IsCancellationRequested)
                throw new InvalidOperationException("A Poetic operation is already active.");
            if(peer!=null&&(!PoeticCache.IsDigest(peer)||!PrivateAllowed(peer)))
                throw new ArgumentException("Arm one currently bound private Axon.");
            if(peer!=null&&compute?.Budget.Policy is not {Enabled:true})
                throw new InvalidOperationException("Enable Astro remote sharing first. Native worker authorization is separate from translation credit.");
            poeticPreparing=true;poeticProvider=null;poeticArmed=null;poeticArmUntil=default;
            permit=++poeticPermit;
        }
        using var deadline=CancellationTokenSource.CreateLinkedTokenSource(ct,_lifetime.Token);
        deadline.CancelAfter(TimeSpan.FromMinutes(5));
        try{
            var settings=selected??PoeticProvider.Read();
            Console.WriteLine($"Preparing native Lotus engine: {settings.EnginePath}; model: {settings.ModelPath}; GPU layers: {settings.GpuLayers}");
            var p=await PoeticPrepared.PrepareAsync(settings,deadline.Token);
            lock(_gate){
                deadline.Token.ThrowIfCancellationRequested();
                if(permit!=poeticPermit||peer!=null&&!PrivateAllowed(peer))
                    throw new OperationCanceledException("Poetic permission withdrawn.");
                poeticProvider=p;poeticArmed=peer;
                poeticArmUntil=peer==null?default:DateTimeOffset.UtcNow.AddMinutes(15);
            }
        }catch(OperationCanceledException) when(!ct.IsCancellationRequested&&!_lifetime.IsCancellationRequested&&deadline.IsCancellationRequested){
            Console.Error.WriteLine("Native Lotus preparation timed out.");
            throw new NativePreparationException("Native model preparation timed out while validating and fingerprinting local assets.");
        }catch(Exception e) when(e is not OutOfMemoryException){
            Console.Error.WriteLine("Native Lotus preparation failed: "+e);
            throw;
        }finally{lock(_gate)poeticPreparing=false;}
        KickCognitive();
        return PoeticStatus();
    }

    internal object StopPoetic()
    {
        PoeticLease? active;
        lock(_gate){++poeticPermit;poeticArmed=null;poeticArmUntil=default;active=poeticActive;}
        if(active!=null)try{active.Stop.Cancel();}catch(ObjectDisposedException){}
        return PoeticStatus();
    }

    PoeticLease? BeginPoetic(Guid run,string peer,string? profile,bool incoming,CancellationToken ct)
    {
        lock(_gate){
            var p=poeticProvider;
            if(run==Guid.Empty||residentCognitiveRunning||poeticPreparing||poeticActive!=null||p==null||
                _lifetime.IsCancellationRequested||!PrivateAllowed(peer))return null;
            if(profile!=null&&!string.Equals(p.Profile,profile,StringComparison.Ordinal))return null;
            AstroComputeRuntime? runtime=null;IDisposable? reservation=null;
            if(incoming){
                if(poeticArmed!=peer||poeticArmUntil<=DateTimeOffset.UtcNow)return null;
                runtime=compute;
                if(runtime==null)return null;
                reservation=runtime.ReservePoetic(p.Gpu,p.ModelBytes);
                if(reservation==null)return null;
                poeticArmed=null;poeticArmUntil=default;
            }
            var stop=CancellationTokenSource.CreateLinkedTokenSource(ct,_lifetime.Token);
            stop.CancelAfter(TimeSpan.FromMinutes(10));
            var lease=new PoeticLease(p,run,peer,incoming,runtime,reservation,stop);
            poeticActive=lease;return lease;
        }
    }

    void RequirePoetic(PoeticLease lease)
    {
        lease.Token.ThrowIfCancellationRequested();
        if(!PrivateAllowed(lease.Peer)||
            lease.Incoming&&(lease.Runtime==null||!ReferenceEquals(Volatile.Read(ref compute),lease.Runtime)||
                !lease.Runtime.MayContinuePoetic(lease.Provider.Gpu)))
            throw new IOException("Poetic Axon authorization or Astro headroom withdrawn.");
    }

    async Task WatchPoeticAsync(PoeticLease lease)
    {
        try{
            while(!lease.Token.IsCancellationRequested){
                RequirePoetic(lease);await Task.Delay(250,lease.Token);
            }
        }catch(OperationCanceledException) when(lease.Token.IsCancellationRequested){}
        catch(IOException){lease.Stop.Cancel();}
    }

    async Task FinishPoeticAsync(PoeticLease lease,Task watch)
    {
        try{lease.Stop.Cancel();await watch;}
        finally{
            lease.Reservation?.Dispose();
            lock(_gate){if(ReferenceEquals(poeticActive,lease))poeticActive=null;}
            lease.Stop.Dispose();lease.Done.TrySetResult();
            KickCognitive();
        }
    }

    async Task DrainPoeticAsync()
    {
        PoeticLease? current;
        lock(_gate)current=poeticActive;
        if(current!=null){try{current.Stop.Cancel();}catch(ObjectDisposedException){}await current.Done.Task;}
    }

    static PoeticWire PoeticWireFor(SslStream tls,Action require)=>new(
        async (max,ct)=>{require();return await ReadBinaryAsync(tls,max,ct);},
        async (frame,ct)=>{require();await WriteBinaryAsync(tls,frame,ct);});

    static JsonObject PoeticMessage(string op,Guid run)
    {
        var o=Message(op);o["run"]=run.ToString("N");return o;
    }
    static void CheckPoetic(JsonObject o,string op,Guid run)
    {
        Check(o);if(S(o,"op")!=op||S(o,"run")!=run.ToString("N"))
            throw new InvalidDataException("Poetic control correlation.");
    }

    static JsonObject ReadyCheckpoint(PoeticIndex i,PoeticTransfer t)
    {
        var o=PoeticMessage("poetic.checkpoint.ready.v1",i.Manifest.Run);
        o["revision"]=i.Manifest.Revision;o["digest"]=i.Manifest.Digest;o["tokens"]=i.Manifest.Tokens;
        o["payload_bytes"]=t.PayloadBytes;o["state_bytes"]=t.StateBytes;o["framed_bytes"]=t.FramedBytes;
        o["sent_blocks"]=t.SentBlocks;o["reused_bytes"]=t.ReusedBytes;o["compression_saved_bytes"]=t.CompressionSavedBytes;return o;
    }
    static void VerifyCheckpointAck(JsonObject ack,PoeticIndex i,PoeticTransfer t)
    {
        CheckPoetic(ack,"poetic.checkpoint.ready.v1",i.Manifest.Run);
        if(N(ack,"revision")!=i.Manifest.Revision||S(ack,"digest")!=i.Manifest.Digest||
            N(ack,"tokens")!=i.Manifest.Tokens||ack["payload_bytes"]?.GetValue<long>()!=t.PayloadBytes||
            ack["state_bytes"]?.GetValue<long>()!=t.StateBytes||ack["framed_bytes"]?.GetValue<long>()!=t.FramedBytes||
            N(ack,"sent_blocks")!=t.SentBlocks||ack["reused_bytes"]?.GetValue<long>()!=t.ReusedBytes||
            ack["compression_saved_bytes"]?.GetValue<long>()!=t.CompressionSavedBytes)throw new InvalidDataException("Peer checkpoint receipt mismatch.");
    }

    async Task AcceptPoeticAsync(SslStream tls,string member,string grant,bool enroll,JsonObject request,
        CancellationToken handshake,CancellationToken ct)
    {
        if(!B(request,"session")||!Guid.TryParseExact(S(request,"run"),"N",out var run)||
            !PoeticCache.IsDigest(S(request,"profile"))){
            await WriteAsync(tls,Error("invalid_poetic_request"),handshake);return;
        }
        var lease=BeginPoetic(run,member,S(request,"profile"),true,ct);
        if(lease==null){await WriteAsync(tls,Error("poetic_not_armed_profile_mismatch_or_astro_busy"),handshake);return;}
        var watch=WatchPoeticAsync(lease);
        try{
            RequirePoetic(lease);
            var ready=PoeticMessage(PoeticOp,run);ready["session"]=true;ready["profile"]=lease.Provider.Profile;
            bool retain=lease.Provider.Settings.PagedValues&&lease.Provider.Settings.RetainPages&&B(request,"retain_pages");
            ready["retain_pages"]=retain;
            if(enroll)ready["member_token"]=grant;
            await WriteAsync(tls,ready,handshake);
            await ServePoeticAsync(tls,lease,retain);
        }catch(Exception e) when(e is not OutOfMemoryException){
            // Never inject JSON into an unfinished binary frame or echo peer data.
            Console.Error.WriteLine("Poetic worker stopped: "+e.GetType().Name);
        }finally{await FinishPoeticAsync(lease,watch);}
    }

    async Task ServePoeticAsync(SslStream tls,PoeticLease lease,bool retain,bool cognitive=false)
    {
        var ct=lease.Token;var wire=PoeticWireFor(tls,()=>RequirePoetic(lease));
        await using var engine=await PoeticBackend.StartAsync(lease.Provider,ct,worker:true);
        var initial=await PoeticCache.ReceiveAsync(wire,engine.FileFor(1),lease.Run,1,null,ct);
        ValuePageReceiver? basePages=null;
        var retention=retain?new PoeticPageRetention(PoeticPageRetention.Root,lease.Provider.Profile,lease.Peer):null;
        int[] baseTokens;
        var initialAck=ReadyCheckpoint(initial.Index,initial.Transfer);
        if(lease.Provider.Settings.PagedValues){
            basePages=await ValuePageReceiver.ReceiveAsync(wire,tls,initial.Index,null,ct,retention);
            baseTokens=PoeticCache.ReadSlotTokens(initial.Index.FilePath);
            if(baseTokens.Length!=initial.Index.Manifest.Tokens)throw new InvalidDataException("Initial core token count.");
            await basePages.SeedAsync(ct);basePages.Attach(initialAck);
        }else baseTokens=await engine.RestoreAsync(initial.Index,ct);
        RequirePoetic(lease);await WriteAsync(tls,initialAck,ct);
        var updated=await PoeticCache.ReceiveAsync(wire,engine.FileFor(2),lease.Run,2,initial.Index,ct);
        if(CommonPrefix(baseTokens,PoeticCache.ReadSlotTokens(updated.Index.FilePath))<Math.Max(1,baseTokens.Length-16))
            throw new InvalidDataException("The new state does not preserve the shared prefix.");
        if(basePages!=null){
            var pages=await ValuePageReceiver.ReceiveAsync(wire,tls,updated.Index,basePages,ct,retention,lease.Provider.PairedGpu);
            // The native restore reads resident keys and structural metadata.
            // Only the final value page per layer is materialized here.
            int[] pagedTokens=await pages.WithBrokerAsync(()=>engine.RestoreAsync(updated.Index,ct),lease);
            var ready=ReadyCheckpoint(updated.Index,updated.Transfer);pages.Attach(ready);
            RequirePoetic(lease);await WriteAsync(tls,ready,ct);
            var generated=await pages.WithBrokerAsync(()=>engine.CompleteAsync(pagedTokens,cognitive?PoeticBackend.CognitiveGenerationBudget(pagedTokens.Length):PoeticBackend.WriteTokens,ct),lease);
            RequirePoetic(lease);
            var result=PoeticMessage("poetic.result.v1",lease.Run);
            result["digest"]=updated.Index.Manifest.Digest;result["text"]=generated.Text;
            result["metrics"]=JsonSerializer.SerializeToNode(generated.Metrics,WireOptions);pages.Attach(result);
            await WriteAsync(tls,result,ct);
            var accepted=await ReadAsync(tls,ct);CheckPoetic(accepted,"poetic.result.accepted.v1",lease.Run);
            if(S(accepted,"digest")!=updated.Index.Manifest.Digest||S(accepted,"pages_digest")!=pages.Digest)
                throw new InvalidDataException("Paged result receipt.");
            return;
        }
        int[] continuation=await engine.RestoreAsync(updated.Index,ct);
        RequirePoetic(lease);await WriteAsync(tls,ReadyCheckpoint(updated.Index,updated.Transfer),ct);

        // The owner may disconnect while the model is running. Observe that
        // independently so generation cannot outlive the authorized session.
        Task<JsonObject> acknowledgement=ReadAsync(tls,ct);
        Task<(string Text,PoeticMetrics Metrics)> inference=engine.CompleteAsync(continuation,cognitive?PoeticBackend.CognitiveGenerationBudget(continuation.Length):PoeticBackend.WriteTokens,ct);
        try{
            if(await Task.WhenAny(inference,acknowledgement)!=inference){
                lease.Stop.Cancel();throw new IOException("Poetic owner disconnected or acknowledged early.");
            }
            var generated=await inference;
            RequirePoetic(lease);
            var answer=PoeticMessage("poetic.result.v1",lease.Run);
            answer["digest"]=updated.Index.Manifest.Digest;answer["text"]=generated.Text;
            answer["metrics"]=JsonSerializer.SerializeToNode(generated.Metrics,WireOptions);
            await WriteAsync(tls,answer,ct);
            var receipt=await acknowledgement;CheckPoetic(receipt,"poetic.result.accepted.v1",lease.Run);
            if(S(receipt,"digest")!=updated.Index.Manifest.Digest)throw new InvalidDataException("Poetic result receipt.");
        }finally{
            lease.Stop.Cancel();
            try{await inference;}catch{}
            try{await acknowledgement;}catch{}
        }
    }

    static int CommonPrefix(int[] a,int[] b)
    {
        int n=0;while(n<a.Length&&n<b.Length&&a[n]==b[n])n++;return n;
    }

    static PoeticContextReport ContextReport(PoeticContextPlan plan)=>new(plan.Scored,
        plan.Importance.Count(x=>x.Active),plan.FoldedCount,plan.ActiveText.Length,plan.Importance);

    static string Objective(PoeticRunRequest request,string activeNotes)=>
        "You are the opening author in a two-author poetic Lotus. Both authors share exactly the same background. "+
        "Compose the first half of a short poetic story, approximately 120-160 words. Respect every relevant detail in the notes. "+
        "Write only literary prose, without analysis or headings. Leave a natural transition for the other author, not a conclusion.\n"+
        "Title: "+request.Title+"\nShared background and notes:\n"+activeNotes;

    internal async Task RunPoeticAsync(PoeticRunRequest request,Func<PoeticEvent,Task> publish,CancellationToken caller)
    {
        request.Validate();
        var lease=BeginPoetic(request.Run,request.Peer,null,false,caller)
            ??throw new InvalidOperationException("Prepare a local model, enable private Mesh, and select one bound peer.");
        var watch=WatchPoeticAsync(lease);
        PoeticJournal? journal=null;string stage="Preparing";
        async Task Emit(PoeticEvent e)
        {
            journal!.Record(e);stage=e.Stage;await publish(e);
        }
        try{
            journal=new PoeticJournal(request,lease.Provider.Profile);
            await Emit(new("Preparing","Starting isolated, pinned native inference on this device."));
            var ct=lease.Token;
            await using var local=await PoeticBackend.StartAsync(lease.Provider,ct);
            var notes=PoeticContext.Parse(request.Notes);
            int[]? scores=request.OptionalContextPercent==100?null:await local.RankAsync(request.Title,notes,null,ct);
            var plan=PoeticContext.Initial(notes,scores,request.OptionalContextPercent);
            await Emit(new("ContextCompiled",request.OptionalContextPercent==100?"Exact context baseline.":
                plan.Scored?"Model-scored context; required notes retained, optional notes selected under character budget.":
                "No valid model scores; retaining all notes.",Context:ContextReport(plan)));
            var objective=Objective(request,plan.ActiveText);
            PoeticBackend.Chat[] opening=[new("user",objective)];
            int[] initialTokens=await local.TemplateAsync(opening,ct);
            var prefill=await local.CompleteAsync(initialTokens,0,ct);
            var first=await local.SaveAsync(request.Run,1,initialTokens,PoeticCache.EmptyDigest,ct);
            await Emit(new("BackgroundPrepared","Prefilled shared notes and saved real native state.",Metrics:prefill.Metrics));

            RequirePoetic(lease);
            var requestHeader=PoeticMessage(PoeticOp,request.Run);requestHeader["profile"]=lease.Provider.Profile;requestHeader["retain_pages"]=lease.Provider.Settings.RetainPages;
            var connected=await OpenAxonAsync(request.Peer,AxonCapability.NativeState,requestHeader,ct);
            using var session=connected.Item1;
            CheckPoetic(connected.Item2,PoeticOp,request.Run);
            if(S(connected.Item2,"profile")!=lease.Provider.Profile)throw new IOException("Native model state profile mismatch.");
            var wire=PoeticWireFor(session.Tls,()=>RequirePoetic(lease));
            await Emit(new("SharingBackground","Selected peer authorized. Sending initial state inventory and requested binary blocks."));
            var baseTransfer=await PoeticCache.SendAsync(wire,first,ct);
            var firstPages=lease.Provider.Settings.PagedValues?await SendValueInventoryAsync(wire,first,ct):null;
            var initialAck=await ReadWithValuePagesAsync(session.Tls,wire,firstPages,ct);
            VerifyCheckpointAck(initialAck,first,baseTransfer);
            var baseStats=firstPages?.Verify(initialAck);
            await Emit(new(firstPages==null?"BackgroundRestored":"BackgroundSeeded",firstPages==null?
                "Peer restored the initial token sequence and native state.":
                "Peer retained the numerical core, page inventory and first/last pages.",baseTransfer,PageStats:baseStats));

            var a=await local.CompleteAsync(initialTokens,PoeticBackend.WriteTokens,ct);
            await Emit(new("OpeningWritten","Local writer completed the opening.",Metrics:a.Metrics,Text:a.Text));
            string recalled="";
            if(plan.FoldedCount>0){
                var nextScores=await local.RankAsync(request.Title,notes,a.Text,ct);
                var updatedPlan=PoeticContext.Reactivate(plan,nextScores);
                recalled=updatedPlan.ReactivatedText(plan);
                // Ranking changed the native slot. Restore the exact shared
                // prefix before prefilling the continuation and recalled notes.
                await local.RestoreAsync(first,ct);
                await Emit(new("ContextReactivated",updatedPlan.Scored?
                    "Continuation query rescored optional notes; newly active notes append to the immutable prefix.":
                    "No valid continuation scores; recovering all folded notes.",Context:ContextReport(updatedPlan)));
            }
            PoeticBackend.Chat[] next=[new("user",objective),new("assistant",a.Text),
                new("user","You are the second author in the same poetic Lotus. Continue the preceding opening as its second half. "+
                    "Use the same shared notes, characters, imagery and established events. Do not repeat the opening. "+
                    "Write only the continuation in approximately 120-160 words and give it a satisfying ending."+
                    (recalled.Length==0?"":"\nAdditional relevant shared background:\n"+recalled))];
            int[] tokens=await local.TemplateAsync(next,ct);
            if(CommonPrefix(initialTokens,tokens)<Math.Max(1,initialTokens.Length-16))
                throw new InvalidDataException("The model chat template rewrote the shared prefix.");
            var extended=await local.CompleteAsync(tokens,0,ct);
            var second=await local.SaveAsync(request.Run,2,tokens,first.Manifest.Digest,ct);
            await Emit(new("SharingDelta","Publishing revision 2; peer requests missing content hashes only.",Metrics:extended.Metrics));
            var delta=await PoeticCache.SendAsync(wire,second,ct,first);
            var secondPages=lease.Provider.Settings.PagedValues?await SendValueInventoryAsync(wire,second,ct):null;
            var deltaAck=await ReadWithValuePagesAsync(session.Tls,wire,secondPages,ct);
            VerifyCheckpointAck(deltaAck,second,delta);
            var restoredStats=secondPages?.Verify(deltaAck);
            await Emit(new("DeltaRestored",secondPages==null?"Peer reconstructed and restored the verified revised state.":
                "Peer restored the numerical core; remaining pages can fault in on live attention.",delta,PageStats:restoredStats));

            var answer=await ReadWithValuePagesAsync(session.Tls,wire,secondPages,ct);CheckPoetic(answer,"poetic.result.v1",request.Run);
            RequirePoetic(lease);
            string continuation=S(answer,"text");
            var m=answer["metrics"]?.Deserialize<PoeticMetrics>(WireOptions);
            if(S(answer,"digest")!=second.Manifest.Digest||string.IsNullOrWhiteSpace(continuation)||continuation.Length>12000||
                m==null||m.CachedTokens<0||m.CachedTokens>tokens.Length||m.PromptTokens<0||m.PromptTokens>tokens.Length||
                m.GeneratedTokens is <1 or >PoeticBackend.WriteTokens+4||
                m.GpuPageUploads<0||m.GpuPageHits<0||m.GpuPageEvictions<0||m.GpuPoolBytes<0||m.GpuPoolBytes>256L*1024*1024||m.PredictedPages<0||m.PredictionHits<0||m.PredictionHits>m.PredictedPages||
                m.QuestEvents<0||m.QuestSelectedPages<0||m.QuestEligiblePages<0||m.QuestSelectedPages>m.QuestEligiblePages||
                m.QuestEvents>0&&(m.QuestSelectedPages==0||m.QuestSelectedPages==m.QuestEligiblePages)||
                !double.IsFinite(m.PromptMs)||m.PromptMs<0||!double.IsFinite(m.GenerationMs)||m.GenerationMs<0)
                throw new InvalidDataException("Poetic continuation receipt invalid.");
            var finalStats=secondPages?.Verify(answer);
            await Emit(new("ContinuationWritten","Remote writer completed the second half.",Metrics:m,Text:continuation,PageStats:finalStats));
            var receipt=PoeticMessage("poetic.result.accepted.v1",request.Run);receipt["digest"]=second.Manifest.Digest;
            if(secondPages!=null)receipt["pages_digest"]=secondPages.Digest;
            await WriteAsync(session.Tls,receipt,ct);
            if(lease.Provider.PairedGpu&&m.GpuPageUploads==0){
                await Emit(new("Unqualified","No actual CUDA K/V page uploads were reported; GPU paging is not qualified."));return;
            }
            if(lease.Provider.Settings.QuestPages>0&&m.QuestEvents==0){
                await Emit(new("Unqualified","Both halves retained, but no actual native Quest pruning was observed on the worker. Try a longer context or lower page budget."));
                return;
            }
            if(finalStats!=null&&(m.CachedTokens<tokens.Length-1||finalStats.RequestedPages+finalStats.ReusedPages<=restoredStats!.ResidentPages)){
                await Emit(new("Unqualified","Paged run did not demonstrate full-prefix native reuse and additional value-page hydration during inference."));
                return;
            }
            await Emit(m.CachedTokens>0&&(delta.ReusedBytes+delta.CompressionSavedBytes+(finalStats==null?0:finalStats.InventoryBytes-finalStats.RequestedBytes))>0
                ?new("Completed","Both halves retained; native cache reuse and binary transfer savings reported. Review continuity.")
                :new("Unqualified","Both halves retained, but native cache reuse or binary transfer savings was zero."));
        }
        catch(Exception e) when(e is not OutOfMemoryException){
            var failure=new PoeticEvent(lease.Token.IsCancellationRequested?"Interrupted":"Blocked",stage+": "+e.GetType().Name);
            if(journal!=null){
                try{journal.Record(failure);}catch(IOException){}
                try{if(!caller.IsCancellationRequested)await publish(failure);}catch(IOException){}
            }else throw;
        }finally{await FinishPoeticAsync(lease,watch);}
    }
}
