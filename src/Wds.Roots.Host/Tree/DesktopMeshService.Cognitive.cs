// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Net.Security;
using System.Text.Json;
using System.Text.Json.Nodes;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

internal sealed partial class DesktopMeshService
{
    const string CognitiveOpenOp="lotus.cognitive.open.v1",CognitiveInstructionOp="lotus.cognitive.instruction.v1",
        CognitiveCreateOp="lotus.cognitive.create.v1",CognitiveCatalogOp="lotus.cognitive.catalog.v1",
        CognitiveJoinOp="lotus.cognitive.join.v1",CognitiveDecideOp="lotus.cognitive.join-decision.v1",
        CognitiveWorkerOp="lotus.cognitive.worker.v3",CognitiveWorkerPrepareOp="lotus.cognitive.worker.prepare.v1";
    CognitiveLotusStore? cognitiveStore;
    readonly Dictionary<string,long> cognitiveEncounterGrants=new(StringComparer.Ordinal);
    readonly HashSet<string> cognitiveRevoked=new(StringComparer.Ordinal);
    string? EncounterLeader
    {
        get{
            if(_public!=null)return _public.Identity;
            string marker=Path.Combine(_directory,"External","identity.id");
            if(!File.Exists(marker))return null;
            string id=File.ReadAllText(marker).Trim();
            return PoeticCache.IsDigest(id)?id:null;
        }
    }
    bool LocalCognitiveLeader(string id)=>id==_identity.Pin||id==EncounterLeader;
    bool EncounterAllowed(string id)=>_lan&&_public?.IsBound(id)==true&&!_lifetime.IsCancellationRequested;
    bool CognitiveBound(string id)=>PrivateAllowed(id)||EncounterAllowed(id);
    CognitivePeer[] EncounterPeers(string? exclude=null)=>_public?.Peers().Where(p=>!p.Blocked&&p.Pin!=exclude).OrderBy(p=>p.Pin,StringComparer.Ordinal)
        .Take(64).Select(p=>new CognitivePeer(p.Pin,"Encounter · "+p.Host,false)).ToArray()??[];
    CognitivePairingAuthority? cognitivePairing;
    internal void AttachCognitivePairing(Func<string[]> credentials)
    {
        lock(_gate)cognitivePairing=new(Path.Combine(_directory,"paired-cognitive"),credentials);
    }
    bool PairedCognitive(string actor)=>EncounterAllowed(actor)&&EncounterLeader is string leader&&cognitivePairing?.Allows(leader,actor)==true;
    Task? cognitiveQueue;
    string? cognitiveArmedOwner;
    DateTimeOffset cognitiveArmUntil;
    CognitiveLotusStore CognitiveStore
    {
        get{lock(_gate)return cognitiveStore??=new(Path.Combine(_directory,"Lotuses"),_identity.Pin,EncounterLeader);}
    }
    internal CognitiveStatus CognitiveStatus()
    {
        lock(_gate)return new(_identity.Pin,poeticProvider!=null,residentCognitiveRunning||poeticActive!=null||poeticPreparing,
            poeticProvider?.ModelName,poeticProvider?.Profile,_peers.Select(p=>new CognitivePeer(p.Pin,p.Host)).Concat(EncounterPeers()).DistinctBy(p=>p.Pin).ToArray(),
            cognitiveArmUntil>DateTimeOffset.UtcNow?cognitiveArmedOwner:null,cognitiveArmUntil,compute?.Budget.Policy.Enabled??false,
            _public?.Identity,_public?.CognitivePort??0);
    }
    internal CognitiveStatus ArmCognitive(CognitiveArm request)
    {
        lock(_gate)
        {
            if(request.Owner!=null&&(!PrivateAllowed(request.Owner)||
                compute?.Budget.Policy is not {Enabled:true}))
                throw new ArgumentException("Enable Astro sharing and select a bound owner. The worker loads its mapped model on demand.");
            cognitiveArmedOwner=request.Owner;
            cognitiveArmUntil=request.Owner==null?default:DateTimeOffset.UtcNow.AddHours(1);
            return CognitiveStatus();
        }
    }
    // Compute permission applies to the bound identity, not the Lotus.
    AstroAccessDecision CognitiveAccess(string actor)
    {
        lock(_gate){
            bool bound=CognitiveBound(actor);
            long? permit=null;
            if(PrivateAllowed(actor)&&computeGrants.TryGetValue(actor,out long epoch))permit=epoch;
            if(EncounterAllowed(actor)&&cognitiveEncounterGrants.TryGetValue(actor,out epoch))permit=epoch;
            return compute?.Access(AstroCapability.Cognitive,bound,permit,cognitiveRevoked.Contains(actor),paired:PairedCognitive(actor))
                ??AstroCapabilityAccess.Evaluate(null,AstroCapability.Cognitive,bound,permit);
        }
    }
    long? CognitiveCreatorGrant(string actor)=>CognitiveAccess(actor).Permit;
    // A knowledge-only binding does not authorize compute. Existing owner
    // pairing authority is sufficient; the host resolves its native provider.
    string IntelligenceMappingPath=>Path.Combine(_directory,"intelligence-models.json");
    IntelligenceMappings? intelligenceMappings;
    DateTimeOffset intelligenceMappingsUntil;
    readonly Dictionary<string,(IntelligenceModelMapping Mapping,CognitiveNativeProvider.Selection Selection,DateTimeOffset Until)> nativeSelections=new(StringComparer.Ordinal);
    internal IntelligenceMappings GetIntelligenceMappings()
    {
        lock(_gate){
            if(intelligenceMappings==null||intelligenceMappingsUntil<=DateTimeOffset.UtcNow){
                intelligenceMappings=IntelligenceMappings.Read(IntelligenceMappingPath);
                intelligenceMappingsUntil=DateTimeOffset.UtcNow.AddSeconds(5);
            }
            return intelligenceMappings;
        }
    }
    internal IntelligenceMappings SetIntelligenceMappings(IntelligenceMappings mappings)
    {
        lock(_gate){
            mappings.Save(IntelligenceMappingPath);
            intelligenceMappings=mappings;intelligenceMappingsUntil=default;nativeSelections.Clear();
        }
        KickCognitive();return mappings;
    }
    internal void InitializeIntelligenceMappings()
    {
        // A local configuration file is optional, but expose editable defaults
        // for each independent node. An invalid file never prevents Mesh startup.
        if(File.Exists(IntelligenceMappingPath))return;
        try{IntelligenceMappings.Defaults().Save(IntelligenceMappingPath);}
        catch(Exception e) when(e is IOException or UnauthorizedAccessException){Console.Error.WriteLine("Intelligence mapping initialization: "+e.GetType().Name);}
    }
    IntelligenceModelMapping? ResolveIntelligenceNeed(string need)=>GetIntelligenceMappings().Resolve(need);
    CognitiveNativeProvider.Selection ResolveCognitiveProvider(string need=IntelligenceNeeds.Cognitive)
    {
        try{
            var mapping=ResolveIntelligenceNeed(need);
            if(mapping==null||mapping.Backend!=IntelligenceModelMapping.Native)return new(null,"lotus_intelligence_need_unmapped");
            if(nativeSelections.TryGetValue(need,out var cached)&&cached.Mapping==mapping&&cached.Until>DateTimeOffset.UtcNow)return cached.Selection;
            var selection=CognitiveNativeProvider.Resolve(mapping);
            nativeSelections[need]=(mapping,selection,DateTimeOffset.UtcNow.AddSeconds(10));
            return selection;
        }catch(Exception e) when(e is IOException or UnauthorizedAccessException or ArgumentException or InvalidOperationException or JsonException){
            return new(null,"lotus_intelligence_mapping_invalid");
        }
    }
    sealed record CognitiveExecutionPlan(PoeticProvider? Settings,string? Block,string? Detail=null,string? GpuId=null,bool CpuFallback=false,
        ResidentCognitiveBackend.Provider? Resident=null)
    {
        internal bool CanRun=>Block==null&&(Settings!=null||Resident!=null);
    }
    CognitiveExecutionPlan PlanCognitive(string owner,string? worker=null)
    {
        lock(_gate)
        {
            bool paired=false;
            if(owner!=_identity.Pin){
                var admission=CognitiveAccess(owner);
                if(!admission.Allowed)return new(null,admission.Reason=="binding_required"?"lotus_private_binding_required":"lotus_"+admission.Reason);
                paired=admission.Permit==AstroCapabilityAccess.PairedCognitivePermit;
            }
            if(residentCognitiveRunning||poeticPreparing||poeticActive!=null)return new(null,"lotus_leader_busy");
            IntelligenceModelMapping? mapping;
            try{mapping=ResolveIntelligenceNeed(IntelligenceNeeds.Cognitive);}
            catch(Exception e) when(e is IOException or UnauthorizedAccessException or ArgumentException or InvalidOperationException or JsonException){
                return new(null,"lotus_intelligence_mapping_invalid");
            }
            if(mapping==null)return new(null,"lotus_intelligence_need_unmapped");
            if(mapping.Backend==IntelligenceModelMapping.Resident){
                if(worker!=null)return new(null,"lotus_native_worker_requires_kv");
                if(!(paired||owner==_identity.Pin)||residentCognitive==null)return new(null,"lotus_resident_unavailable");
                if(!BrainResidency.Ready)return new(null,"lotus_resident_asleep","Astro is managing the resident model; waiting for available GPU resources.");
                var observed=Volatile.Read(ref residentObservation);
                if(observed==null||observed.Waiting)
                    return new(null,"lotus_resident_waiting","Checking the already-running Six Stars intelligence service; no duplicate model is being launched.");
                if(observed.Model is {} model){
                    string detail=ResidentCognitiveBackend.ModelFile+" · existing Six Stars model · "+model.Context+" token slot";
                    if(compute!=null&&compute.ResidentCapacity(true).Available==0)
                        return new(null,"lotus_astro_resource_limit",detail);
                    return new(null,null,detail,Resident:model);
                }
                return new(null,"lotus_resident_waiting","The configured Six Stars provider is not running or does not report the expected model.");
            }
            var selection=ResolveCognitiveProvider();
            var settings=selection.Settings;
            if(settings==null)return new(null,selection.Block??"lotus_experimental_provider_invalid");
            if(worker!=null&&!PrivateAllowed(worker))return new(null,"lotus_worker_unbound");
            if(worker!=null&&settings.StateProfile==null)return new(null,"lotus_state_profile_required","Set the same operator-declared stateProfile on both nodes for numerical state exchange.");
            if(owner!=_identity.Pin&&compute!=null){
                try{
                    long bytes=new FileInfo(settings.ModelPath).Length;
                    string model=Path.GetFileName(settings.ModelPath);
                    var admission=compute.InspectNative(settings.GpuLayers!=0,bytes,paired);
                    string detail=admission.Detail(settings.GpuLayers!=0,model);
                    if(admission.Capacity.Available>0)return new(settings,null,detail,admission.GpuId);
                    // Preserve GPU-first execution and remote worker profile.
                    // A leader-only, explicitly paired request may use the
                    // SAME experimental engine/model on CPU when GPU memory
                    // cannot fit. Never substitute a different chat service.
                    if(mapping.AllowCpuFallback&&paired&&worker==null&&settings.GpuLayers!=0&&(admission.Capacity.Reason is "gpu_headroom" or "gpu_memory_unknown")){
                        var cpu=compute.InspectNative(false,bytes,paired);
                        if(cpu.Capacity.Available>0)
                            return new(settings with{GpuLayers=0,PagingSchema=1},null,
                                "GPU fallback: "+detail+" "+cpu.Detail(false,model),CpuFallback:true);
                        detail+=" CPU fallback: "+cpu.Detail(false,model)+" ("+cpu.Capacity.Reason+").";
                    }
                    return new(null,"lotus_astro_"+(admission.Capacity.Reason==""?"resource_limit":admission.Capacity.Reason),detail);
                }catch(Exception e) when(e is IOException or ArgumentException or InvalidOperationException or JsonException or UnauthorizedAccessException){
                    return new(null,"lotus_model_not_configured");
                }
            }
            return new(settings,null);
        }
    }
    CognitiveSummary DescribeCognitive(CognitiveSummary summary)
    {
        if(summary.Status!="Queued")return summary;
        var plan=PlanCognitive(summary.Info.Owner,summary.Info.Worker);
        return plan.Block==null?summary with{ExecutionDetail=plan.Detail}:summary with{Status="Waiting",ExecutionBlock=plan.Block,ExecutionDetail=plan.Detail};
    }
    CognitiveView OpenCognitiveFor(CognitiveOpen request,string actor)
    {
        lock(_gate){
            var view=CognitiveStore.Open(request,actor);
            if(view.Summary.Status=="Queued")KickCognitive();
            return view with{Summary=DescribeCognitive(view.Summary)};
        }
    }
    CognitiveCatalogPage CatalogCognitive(CognitiveCatalog request,string actor)
    {
        lock(_gate)
        {
            bool canCreate=PrivateAllowed(actor);
            var page=CognitiveStore.Catalog(actor,request.After,DescribeCognitive,_identity.Pin);
            var plan=PlanCognitive(actor);
            return new(_identity.Pin,canCreate,plan.Resident!=null||ResolveCognitiveProvider().Settings!=null,plan.Resident!=null||poeticProvider!=null,
                canCreate?(plan.Resident!=null?ResidentCognitiveBackend.ModelFile:poeticProvider?.ModelName??Path.GetFileName(ResolveCognitiveProvider().Settings?.ModelPath)):null,
                canCreate?_peers.Where(p=>p.Pin!=actor).Select(p=>new CognitivePeer(p.Pin,p.Host)).ToArray():[],
                page.Items,page.Next,plan.Block,plan.Detail);
        }
    }
    CognitiveSummary CreateCognitiveFor(CognitiveCreate request,string actor)
    {
        lock(_gate)
        {
            if(!PrivateAllowed(actor))throw new ArgumentException("Private Axon required.");
            ValidateCognitiveParticipants(request);
            var result=CognitiveStore.Create(request,actor);KickCognitive();return DescribeCognitive(result);
        }
    }
    void ValidateCognitiveParticipants(CognitiveCreate request)
    {
        if(request.Worker!=null&&!PrivateAllowed(request.Worker))throw new ArgumentException("Select a bound private worker.");
        if(request.Participants is {Length:>8}||(request.Participants??[]).Any(p=>p!=_identity.Pin&&!PrivateAllowed(p)))
            throw new ArgumentException("All participants must be bound on the leader.");
    }
    CognitiveJoinReceipt JoinCognitiveFor(CognitiveJoin request,string actor)
    {
        lock(_gate){
            if(actor!=_identity.Pin&&!PrivateAllowed(actor))throw new ArgumentException("Private Axon required.");
            if(request.Nodes==null||request.Nodes.Length>8||request.Nodes.Any(p=>!LocalCognitiveLeader(p)&&!(CognitiveLotusAddress.Parse(request.Address).Primary==EncounterLeader?EncounterAllowed(p):PrivateAllowed(p))))
                throw new ArgumentException("Selected nodes must also be bound on the leader.");
            return CognitiveStore.Join(request,actor);
        }
    }
    CognitiveJoinReceipt DecideCognitiveFor(CognitiveJoinDecision request,string actor)
    {
        lock(_gate){
            if(actor!=_identity.Pin&&!PrivateAllowed(actor))throw new ArgumentException("Private Axon required.");
            return CognitiveStore.Decide(request,actor,p=>LocalCognitiveLeader(p)||(CognitiveLotusAddress.Parse(request.Address).Primary==EncounterLeader?EncounterAllowed(p):PrivateAllowed(p)));
        }
    }
    internal async Task<CognitiveJoinReceipt> JoinCognitiveAsync(CognitiveJoin request,CancellationToken ct)
    {
        var address=CognitiveLotusAddress.Parse(request.Address);
        if(LocalCognitiveLeader(address.Primary))return JoinCognitiveFor(request,_identity.Pin);
        var receipt=await RouteCognitiveAsync<CognitiveJoinReceipt>(address,CognitiveJoinOp,request,ct);
        if(receipt.Address!=request.Address||receipt.RequestId==Guid.Empty||receipt.Status is not ("Pending" or "Approved" or "Declined"))
            throw new InvalidDataException("Lotus join receipt correlation.");
        return receipt;
    }
    internal async Task<CognitiveJoinReceipt> DecideCognitiveAsync(CognitiveJoinDecision request,CancellationToken ct)
    {
        var address=CognitiveLotusAddress.Parse(request.Address);
        if(LocalCognitiveLeader(address.Primary))return DecideCognitiveFor(request,_identity.Pin);
        var receipt=await RouteCognitiveAsync<CognitiveJoinReceipt>(address,CognitiveDecideOp,request,ct);
        if(receipt.Address!=request.Address||receipt.RequestId!=request.RequestId||receipt.Status is not ("Approved" or "Declined"))
            throw new InvalidDataException("Lotus decision receipt correlation.");
        return receipt;
    }
    internal CognitiveSummary[] ListCognitive()
    {
        lock(_gate)return CognitiveStore.List().Select(DescribeCognitive).ToArray();
    }
    internal CognitiveSummary CreateCognitive(CognitiveCreate request)
    {
        lock(_gate){
            ValidateCognitiveParticipants(request);
            var result=CognitiveStore.Create(request);KickCognitive();return DescribeCognitive(result);
        }
    }
    internal async Task<CognitiveSummary> CreateCognitiveOnAsync(string leader,CognitiveCreate request,CancellationToken ct)
    {
        if(leader==_identity.Pin)return CreateCognitive(request);
        var address=new CognitiveLotusAddress(leader,request.Id);
        var result=await RouteCognitiveAsync<CognitiveSummary>(address,CognitiveCreateOp,request,ct);
        if(result.Info.Address!=address.ToString()||result.Info.Owner!=_identity.Pin||
            result.Info.Title!=request.Title||result.Info.Objective!=request.Objective||result.Info.Worker!=request.Worker||
            (request.Participants??[]).Any(p=>!result.Info.Contains(p)))
            throw new InvalidDataException("Lotus creation receipt correlation.");
        return result;
    }
    internal async Task<CognitiveView> OpenCognitiveAsync(CognitiveOpen request,CancellationToken ct)
    {
        var address=CognitiveLotusAddress.Parse(request.Address);
        if(LocalCognitiveLeader(address.Primary))return OpenCognitiveFor(request,_identity.Pin);
        var view=await RouteCognitiveAsync<CognitiveView>(address,CognitiveOpenOp,request,ct);
        if(view.Summary.Info.Address!=request.Address||view.Summary.Info.Primary!=address.Primary||
            view.Events.Length>2||view.Events.Where((e,i)=>e.Sequence!=request.After+i+1).Any())
            throw new InvalidDataException("Lotus stream correlation.");
        return view;
    }
    internal async Task<CognitiveEvent> InstructCognitiveAsync(CognitiveInstruction request,CancellationToken ct)
    {
        var address=CognitiveLotusAddress.Parse(request.Address);
        if(LocalCognitiveLeader(address.Primary))
        {
            var result=CognitiveStore.Instruct(request,_identity.Pin);KickCognitive();return result;
        }
        var receipt=await RouteCognitiveAsync<CognitiveEvent>(address,CognitiveInstructionOp,request,ct);
        if(receipt.Kind!="Instruction"||receipt.RequestId!=request.RequestId||receipt.Actor!=_identity.Pin||
            receipt.Text!=request.Text)throw new InvalidDataException("Lotus instruction receipt correlation.");
        return receipt;
    }
    async Task<T> RouteCognitiveAsync<T>(CognitiveLotusAddress address,string op,object payload,CancellationToken ct) where T:class
    {
        if(!PrivateAllowed(address.Primary))throw new IOException("Lotus primary is not a bound private Axon.");
        var message=Message(op);message["data"]=JsonSerializer.SerializeToNode(payload,WireOptions);
        var connected=await OpenAxonAsync(address.Primary,AxonCapability.Cognitive,message,ct);
        using var session=connected.Item1;
        if(!PrivateAllowed(address.Primary)||S(connected.Item2,"op")!=op)throw new IOException("Lotus primary route withdrawn.");
        return connected.Item2["data"]?.Deserialize<T>(WireOptions)??throw new InvalidDataException("Missing Lotus response.");
    }
    // Both authenticated transports dispatch into one scoped capability.
    // The transport supplies the caller identity and security domain.
    JsonObject HandleCognitiveControl(string member,JsonObject request,bool encounter)
    {
        lock(_gate){
            bool Allowed(string p)=>encounter?EncounterAllowed(p):PrivateAllowed(p);
            string? leader=encounter?_public?.Identity:_identity.Pin;
            string denied=encounter?"lotus_encounter_binding_required":"lotus_private_binding_required";
            if(leader==null||!Allowed(member))return Error(denied);
            if(N(request,"version")!=1)return Error("unsupported_version");
            string op=S(request,"op");
            try{
                if(op==EmotionOp)return HandleEmotion(member,request,encounter);
                object result;
                if(op.StartsWith("lotus.cognitive.room.",StringComparison.Ordinal))result=LiveRoomControl(leader,member,op,request["data"] as JsonObject);
                else if(IsDevelopmentControl(op))result=DevelopmentControl(member,op,request["data"]);
                else if(op==CognitiveCatalogOp){
                    var input=request["data"]?.Deserialize<CognitiveCatalog>(WireOptions)??new();
                    var page=CognitiveStore.Catalog(member,input.After,DescribeCognitive,leader);
                    var plan=PlanCognitive(member);
                    result=new CognitiveCatalogPage(leader,true,plan.Resident!=null||ResolveCognitiveProvider().Settings!=null,plan.Resident!=null||poeticProvider!=null,
                        plan.Resident!=null?ResidentCognitiveBackend.ModelFile:poeticProvider?.ModelName??Path.GetFileName(ResolveCognitiveProvider().Settings?.ModelPath),encounter?EncounterPeers(member):_peers.Where(p=>p.Pin!=member)
                            .Select(p=>new CognitivePeer(p.Pin,p.Host)).ToArray(),page.Items,page.Next,plan.Block,plan.Detail);
                }else if(op==CognitiveCreateOp){
                    var input=request["data"]?.Deserialize<CognitiveCreate>(WireOptions)??throw new ArgumentException("Missing creation.");
                    if(input.Worker!=null&&(encounter||!PrivateAllowed(input.Worker)))return Error("lotus_worker_unbound");
                    if(input.Participants is {Length:>8}||(input.Participants??[]).Any(p=>p!=leader&&!Allowed(p)))
                        return Error("lotus_participant_unbound");
                    try{
                        var created=CognitiveStore.Create(input,member,leader);KickCognitive();result=DescribeCognitive(created);
                    }catch(ArgumentException){return Error("lotus_invalid_creation");}
                    catch(InvalidOperationException){return Error("lotus_creation_capacity");}
                }else{
                    var payload=request["data"]??throw new ArgumentException("Missing request.");
                    string address=payload["address"]?.GetValue<string>()??"";
                    if(CognitiveLotusAddress.Parse(address).Primary!=leader)return Error("lotus_unavailable_or_not_authorized");
                    if(op==CognitiveOpenOp)result=OpenCognitiveFor(payload.Deserialize<CognitiveOpen>(WireOptions)!,member);
                    else if(op==CognitiveInstructionOp){
                        result=CognitiveStore.Instruct(payload.Deserialize<CognitiveInstruction>(WireOptions)!,member);KickCognitive();
                    }else if(op==CognitiveJoinOp){
                        var input=payload.Deserialize<CognitiveJoin>(WireOptions)!;
                        if(input.Nodes==null||input.Nodes.Length>8||input.Nodes.Any(p=>p!=leader&&!Allowed(p)))
                            return Error("lotus_participant_unbound");
                        result=CognitiveStore.Join(input,member);
                    }else if(op==CognitiveDecideOp){
                        result=CognitiveStore.Decide(payload.Deserialize<CognitiveJoinDecision>(WireOptions)!,member,
                            p=>p==leader||Allowed(p));
                    }else return Error("unsupported_operation");
                }
                if(!Allowed(member))return Error(denied);
                var response=Message(op);response["session"]=true;response["data"]=JsonSerializer.SerializeToNode(result,WireOptions);
                return response;
            }catch(Exception e) when(e is ArgumentException or InvalidOperationException or JsonException or IOException){
                return Error("lotus_unavailable_or_not_authorized");
            }
        }
    }
    JsonObject AcceptEncounterCognitive(string member,string binding,JsonObject request)
    {
        if(S(request,"op")==ExpressionComposeOp)return AcceptEncounterExpression(member,binding,request);
        lock(_gate){
            if(N(request,"version")==1&&EncounterAllowed(member)&&!cognitiveRevoked.Contains(member)&&
                EncounterLeader is string leader&&S(request,"op").StartsWith("lotus.cognitive.",StringComparison.Ordinal)&&
                cognitivePairing?.Enroll(leader,member,binding,S(request,"op"),request["pairing_proofs"])==true)KickCognitive();
            return HandleCognitiveControl(member,request,true);
        }
    }
    async Task AcceptCognitiveControlAsync(SslStream tls,string member,string grant,bool enroll,JsonObject request,CancellationToken ct)
    {
        var response=B(request,"session")?HandleCognitiveControl(member,request,false):Error("lotus_private_binding_required");
        if(enroll&&!response.ContainsKey("error"))response["member_token"]=grant;
        await WriteAsync(tls,response,ct);
    }
    void KickCognitive()
    {
        lock(_gate)
        {
            if(!_lifetime.IsCancellationRequested&&(cognitiveQueue==null||cognitiveQueue.IsCompleted))
                cognitiveQueue=Task.Run(RunCognitiveQueueAsync);
        }
    }
    async Task DrainCognitiveAsync()
    {
        Task? running;lock(_gate)running=cognitiveQueue;
        if(running!=null)await running;
    }
    async Task RunCognitiveQueueAsync()
    {
        try
        {
            while(!_lifetime.IsCancellationRequested)
            {
                CognitiveTurn? turn;
                CognitiveExecutionPlan? execution=null;
                lock(_gate)
                {
                    // Capture the plan again for the actual selected turn;
                    // another task may have changed resource availability.
                    turn=CognitiveStore.StartNext(info=>{
                        // Only actual pending, authorized resident turns may
                        // request a warm model, not status/catalog polling.
                        try{
                            if(info.Worker==null&&MayUseResident(info.Owner)&&
                                ResolveIntelligenceNeed(IntelligenceNeeds.Cognitive)?.Backend==IntelligenceModelMapping.Resident)
                                BrainResidency.HintPending();
                        }catch(Exception e) when(e is IOException or UnauthorizedAccessException or ArgumentException or InvalidOperationException or JsonException){}
                        return PlanCognitive(info.Owner,info.Worker).CanRun;
                    });
                    if(turn!=null)execution=PlanCognitive(turn.Info.Owner,turn.Info.Worker);
                    if(turn==null&&!CognitiveStore.HasPending()){cognitiveQueue=null;return;}
                }
                if(turn==null){
                    try{await Task.Delay(TimeSpan.FromSeconds(3),_lifetime.Token);}
                    catch(OperationCanceledException) when(_lifetime.IsCancellationRequested){return;}
                    continue;
                }
                var diagnostic=new CognitiveExecutionDiagnostic();
                try{
                    if(execution?.CanRun!=true){CognitiveStore.Record(turn,"Deferred",_identity.Pin,execution?.Detail??"Waiting for Astro admission.");await Task.Delay(3000,_lifetime.Token);continue;}
                    await ExecuteCognitiveAsync(turn,execution,diagnostic);
                }
                catch(CognitiveCapacityChanged e){
                    CognitiveStore.Record(turn,"Deferred",_identity.Pin,e.Message);await Task.Delay(3000,_lifetime.Token);
                }
                catch(CognitiveContextLimit e){CognitiveStore.Record(turn,"Failed",_identity.Pin,e.Message+" No required instruction was silently discarded.");}
                catch(Exception e) when(e is not OutOfMemoryException)
                {
                    CognitiveStore.Record(turn,_lifetime.IsCancellationRequested?"Interrupted":"Failed",_identity.Pin,
                        diagnostic.Report(e,turn.Instruction.RequestId));
                }
            }
        }
        catch(Exception e) when(e is not OutOfMemoryException){Console.Error.WriteLine("Lotus queue stopped: "+e.GetType().Name);}
    }
    // Share the existing single native slot ownership and Astro reservations,
    // rather than starting an unaccounted second inference process.
    PoeticLease? BeginCognitive(Guid transfer,string peer,string? profile,bool incoming,CancellationToken caller)
    {
        lock(_gate)
        {
            var p=poeticProvider;
            if(p==null||residentCognitiveRunning||poeticPreparing||poeticActive!=null||_lifetime.IsCancellationRequested||
                profile!=null&&p.Profile!=profile||peer!=_identity.Pin&&(!PrivateAllowed(peer)||!p.CanShare))return null;
            AstroComputeRuntime? runtime=null;IDisposable? reservation=null;
            if(incoming)
            {
                if(!CognitiveWorkerAllowed(peer)||ResolveCognitiveProvider(IntelligenceNeeds.NativeState).Settings!=p.Settings)return null;
                runtime=compute;reservation=runtime?.ReservePoetic(p.Gpu,p.ModelBytes);
                if(reservation==null)return null;
            }
            var stop=CancellationTokenSource.CreateLinkedTokenSource(caller,_lifetime.Token);
            stop.CancelAfter(TimeSpan.FromMinutes(10));
            return poeticActive=new PoeticLease(p,transfer,peer,incoming,runtime,reservation,stop);
        }
    }
    void RequireCognitive(PoeticLease lease)
    {
        lease.Token.ThrowIfCancellationRequested();
        if(lease.Peer!=_identity.Pin)RequirePoetic(lease);
        if(lease.Incoming)
            lock(_gate)if(!CognitiveWorkerAllowed(lease.Peer))
                throw new IOException("Lotus worker authorization withdrawn.");
    }
    async Task WatchCognitiveAsync(PoeticLease lease,Action? requireTurn=null)
    {
        try{while(!lease.Token.IsCancellationRequested){RequireCognitive(lease);requireTurn?.Invoke();await Task.Delay(250,lease.Token);}}
        catch(OperationCanceledException) when(lease.Token.IsCancellationRequested){}
        catch(IOException){lease.Stop.Cancel();}
    }
    async Task AcceptCognitiveWorkerAsync(SslStream tls,string member,string grant,bool enroll,JsonObject request,
        CancellationToken handshake,CancellationToken ct)
    {
        if(!B(request,"session")||!Guid.TryParseExact(S(request,"run"),"N",out var run)||run==Guid.Empty||
            !PoeticCache.IsDigest(S(request,"profile")))
        {await WriteAsync(tls,Error("invalid_lotus_worker_request"),handshake);return;}
        var lease=BeginCognitive(run,member,S(request,"profile"),true,ct);
        if(lease==null){await WriteAsync(tls,Error("lotus_worker_not_armed_profile_mismatch_or_busy"),handshake);return;}
        var watch=WatchCognitiveAsync(lease);
        try
        {
            RequireCognitive(lease);
            var ready=PoeticMessage(CognitiveWorkerOp,run);ready["session"]=true;ready["profile"]=lease.Provider.Profile;
            bool retain=lease.Provider.Cache.UsesPages&&lease.Provider.Settings.RetainPages&&B(request,"retain_pages");
            ready["retain_pages"]=retain;
            if(enroll)ready["member_token"]=grant;
            await WriteAsync(tls,ready,handshake);
            // This existing worker restores real native checkpoints and runs
            // the resulting token sequence. It does not contain poetic prompts.
            await ServePoeticAsync(tls,lease,retain,cognitive:true);
        }
        catch(Exception e) when(e is not OutOfMemoryException){Console.Error.WriteLine("Lotus worker stopped: "+e.GetType().Name);}
        finally{await FinishPoeticAsync(lease,watch);}
    }
    sealed class CognitiveCapacityChanged(string message):IOException(message){}
    sealed class CognitiveContextLimit():IOException("Required objective and instructions exceed the native context window."){}
    async Task ExecuteCognitiveAsync(CognitiveTurn turn,CognitiveExecutionPlan execution,CognitiveExecutionDiagnostic diagnostic)
    {
        if(execution.Resident!=null){diagnostic.Stage="Resident Six Stars inference";await ExecuteResidentCognitiveAsync(turn,execution.Resident);return;}
        var peer=turn.Info.Worker??_identity.Pin;
        string creator=turn.Info.Owner;
        bool remoteCreator=creator!=_identity.Pin;
        long? creatorEpoch=remoteCreator?CognitiveCreatorGrant(creator):null;
        bool pairedCreator=creatorEpoch==AstroCapabilityAccess.PairedCognitivePermit;
        if(remoteCreator&&creatorEpoch==null)throw new IOException("Lotus creator compute permission withdrawn.");
        diagnostic.Stage="Mapped engine/model selection";
        var settings=execution.Settings??throw new InvalidOperationException("Experimental native provider unavailable.");
        if(!PreparedFor(settings))
        {
            CognitiveStore.Record(turn,"Stage",_identity.Pin,"Selecting the configured local engine and model.");
            await PreparePoeticAsync(new PoeticPrepare(null),_lifetime.Token,settings);
        }
        string profile;
        lock(_gate)profile=poeticProvider?.Settings==settings?poeticProvider.Profile:throw new CognitiveCapacityChanged("Mapped native provider changed; retrying.");
        diagnostic.Stage="Worker preparation";
        if(turn.Info.Worker!=null)await CheckMappedWorkerAsync(peer,profile,_lifetime.Token);
        diagnostic.Stage="Astro native lease";
        var lease=BeginCognitive(Guid.NewGuid(),peer,profile,false,_lifetime.Token)
            ??throw new CognitiveCapacityChanged("Native slot changed before admission; retrying.");
        AstroComputeRuntime? creatorRuntime=remoteCreator?Volatile.Read(ref compute):null;
        IDisposable? creatorReservation=null;
        void RequireCreator()
        {
            if(remoteCreator&&(CognitiveCreatorGrant(creator)!=creatorEpoch||creatorRuntime==null||
                !ReferenceEquals(creatorRuntime,Volatile.Read(ref compute))||!creatorRuntime.MayContinuePoetic(lease.Provider.Gpu,pairedCreator,execution.GpuId)))
                throw new IOException("Lotus creator grant or Astro budget withdrawn.");
        }
        void RequireTurn(){RequireCognitive(lease);RequireCreator();}
        Task watch=Task.CompletedTask;
        void Stage(string text,PoeticMetrics? metrics=null,PoeticTransfer? transfer=null,PoeticPageStats? pages=null)=>
            CognitiveStore.Record(turn,"Stage",_identity.Pin,text,metrics,transfer,pages);
        try
        {
            if(remoteCreator)
                creatorReservation=creatorRuntime?.ReservePoetic(lease.Provider.Gpu,lease.Provider.ModelBytes,pairedCreator,execution.GpuId)
                    ??throw new CognitiveCapacityChanged("Astro resources changed before reservation; retrying.");
            RequireTurn();watch=WatchCognitiveAsync(lease,RequireCreator);
            var ct=lease.Token;
            if(execution.Detail!=null)Stage(execution.Detail);
            Stage((execution.CpuFallback?"Experimental CPU fallback. ":"")+"Starting "+lease.Provider.ModelName+" on the "+(lease.Provider.Gpu?"GPU":"CPU")+".");
            diagnostic.Stage="Native model startup";
            var cache=lease.Provider.Cache;
            Stage("Cache adapter: "+cache.Architecture+" · "+cache.Topology+" · "+cache.Format+". "+
                (cache.MayShareLayerStorage?"Native engine manages shared and sliding-window state; sparse paging disabled.":"Model-specific numerical state."));
            bool localPaged=turn.Info.Worker==null&&cache.UsesPages;
            await using var engine=await PoeticBackend.StartAsync(lease.Provider,ct,worker:localPaged,gpuId:execution.GpuId,localPaging:localPaged);
            diagnostic.Stage="Context compilation";
            var context=new CognitiveContext(turn);
            var folded=new HashSet<int>();
            int[] tokens;
            IReadOnlyDictionary<int,int>? scores=null;
            PoeticBackend.Chat[] Messages(bool current)=>[new("user",context.Build(folded,current))];
            try{tokens=await engine.TemplateAsync(Messages(true),ct,cognitive:true);}
            catch(InvalidDataException){
                // First prove required input fits. Never silently drop a
                // participant instruction just to squeeze the context.
                var order=context.FoldOrder();
                if(order.Length==0)throw new CognitiveContextLimit();
                folded.UnionWith(order);
                try{await engine.TemplateAsync(Messages(true),ct,cognitive:true);}
                catch(InvalidDataException){throw new CognitiveContextLimit();}
                scores=await engine.RankCognitiveContextAsync(turn,context.RankingCandidates(),ct);
                order=context.FoldOrder(scores);folded.Clear();
                int count=0;
                while(true){
                    try{tokens=await engine.TemplateAsync(Messages(true),ct,cognitive:true);break;}
                    catch(InvalidDataException) when(count<order.Length){
                        int next=Math.Min(order.Length,count+Math.Max(1,(order.Length-count)/4));
                        for(;count<next;count++)folded.Add(order[count]);
                    }
                    catch(InvalidDataException){throw new CognitiveContextLimit();}
                }
            }
            Stage($"Context compiled: objective, {context.PriorInstructions} prior instructions, {context.PriorOutputs-folded.Count}/{context.PriorOutputs} prior outputs, current instruction · {tokens.Length:N0} tokens. "+
                (folded.Count==0?"All prior outputs retained.":$"{folded.Count} older outputs folded; available for recall. "+(scores==null?"Lexical relevance ranking.":"Native model relevance ranking.")));
            RequireTurn();
            if(turn.Info.Worker==null)
            {
                var kvStore=new CognitiveKvStore(Path.Combine(_directory,"Lotuses","NativeKv"));
                // Keep the local model-specific layout separate from the
                // retained paged checkpoint store. Exact/windowed native
                // caches must never be interpreted as sparse page state.
                string? checkpointProfile=localPaged?lease.Provider.LocalCheckpointProfile():null;
                PoeticIndex? retainedCore=null;
                PoeticValueManifest? retainedPages=null;
                int nativePrefix=0;
                diagnostic.Stage="Native KV prefill";
                if(localPaged&&checkpointProfile!=null){
                    // Tokenize a synthetic suffix to locate a stable prefix.
                    // The probe itself is never evaluated by the model.
                    int stable=0;
                    try{
                        var probe=await engine.TemplateAsync([new("user",context.Build(folded,true,continuationProbe:true))],ct,cognitive:true);
                        stable=CommonPrefix(tokens,probe);
                    }catch(InvalidDataException){}
                    bool canRetain=stable>=PoeticValuePages.PageTokens;
                    var target=canRetain?tokens[..stable]:tokens;
                    var staged=await kvStore.TryStageAsync(turn,checkpointProfile,lease.Run,target,engine.FileFor(1),ct);
                    PoeticValueManifest? importedPages=null;
                    if(staged.Index is {} imported){
                        diagnostic.Stage="Retained native KV restore";
                        try{
                            // Index only the verified page files before native
                            // restore adds process-local GPU metadata.
                            importedPages=await PoeticValuePages.IndexAsync(imported,ct);
                            await engine.RestoreAsync(imported,ct);
                            RequireTurn();
                        }catch(Exception e) when(!ct.IsCancellationRequested&&(e is IOException or InvalidDataException or InvalidOperationException or JsonException or HttpRequestException)){
                            kvStore.Discard(turn.Info.Address);
                            throw new CognitiveCapacityChanged("Retained native checkpoint rejected; restarting the same instruction with a fresh prefill.");
                        }
                        nativePrefix=staged.Tokens;
                        Stage($"Retained KV restored from the prior completed turn: {staged.Tokens:N0} exact-prefix tokens, {staged.Bytes:N0} verified bytes.");
                    }else Stage("KV cache miss: "+staged.Reason);
                    if(staged.Index==null||staged.Tokens<target.Length){
                        diagnostic.Stage="Native KV prefix extension";
                        (string Text,PoeticMetrics Metrics) prefill;
                        try{
                            prefill=await engine.CompleteAsync(target,0,ct,appendPrefix:nativePrefix);
                        }catch(Exception e) when(nativePrefix>0&&!ct.IsCancellationRequested&&(e is IOException or InvalidDataException or InvalidOperationException or JsonException or HttpRequestException)){
                            kvStore.Discard(turn.Info.Address);
                            throw new CognitiveCapacityChanged("Retained prefix extension rejected; retrying with fresh prefill.");
                        }
                        if(engine.SupportsNativeAppend&&nativePrefix>0)
                            Stage($"Native append: sent {target.Length-nativePrefix:N0} new token IDs; reused {nativePrefix:N0} slot tokens.");
                        nativePrefix=target.Length;
                        Stage($"Native prefix prefilled: backend reports {prefill.Metrics.CachedTokens:N0} cached tokens and {prefill.Metrics.PromptTokens:N0} evaluated tokens; any sampled next token was discarded.",prefill.Metrics);
                        if(canRetain||staged.Index==null){
                            diagnostic.Stage="Native KV export";
                            int revision=staged.Index==null?1:2;
                            PoeticIndex checkpoint;
                            PoeticValueManifest inventory;
                            try{
                                checkpoint=await engine.SaveAsync(lease.Run,revision,target,staged.Index?.Manifest.Digest??PoeticCache.EmptyDigest,ct);
                                inventory=await PoeticValuePages.IndexAsync(checkpoint,ct);
                            }catch(Exception e) when(staged.Index!=null&&!ct.IsCancellationRequested&&(e is IOException or InvalidDataException or InvalidOperationException or JsonException or HttpRequestException)){
                                kvStore.Discard(turn.Info.Address);
                                throw new CognitiveCapacityChanged("Extended checkpoint export rejected; retrying this instruction with a fresh prefill.");
                            }
                            if(staged.Index==null){
                                diagnostic.Stage="Native KV restore";
                                await engine.RestoreAsync(checkpoint,ct);
                                Stage($"Experimental local KV restored: {inventory.Pages.Length:N0} pages, {inventory.Bytes:N0} page bytes.");
                            }
                            // Never restore state-2 in this same process: the
                            // imported CUDA registry remains bound to state-1.
                            // Verify actual imported bytes instead of scanning
                            // the engine DLL for the new exporter marker.
                            if(canRetain){
                                if(importedPages==null||PoeticBackend.PreservesImportedPages(importedPages,inventory)){
                                    retainedCore=checkpoint;retainedPages=inventory;
                                }else Stage("Extended KV export did not preserve imported pages. Keeping the previous checkpoint; rebuild with build-poetic-quest.cmd.");
                            }
                        }
                    }
                    RequireTurn();
                }else{
                    var prefill=await engine.CompleteAsync(tokens,0,ct);
                    Stage("Native KV prefilled; any sampled next token was discarded.",prefill.Metrics);
                    if(localPaged){
                        diagnostic.Stage="Native KV export";
                        var checkpoint=await engine.SaveAsync(lease.Run,1,tokens,PoeticCache.EmptyDigest,ct);
                        var inventory=await PoeticValuePages.IndexAsync(checkpoint,ct);
                        RequireTurn();
                        diagnostic.Stage="Native KV restore";
                        tokens=await engine.RestoreAsync(checkpoint,ct);
                        nativePrefix=tokens.Length;
                        Stage($"Experimental local KV restored: {inventory.Pages.Length} pages, {inventory.Bytes:N0} bytes. Local checkpoint identity unavailable; cross-turn retention skipped.");
                    }else if(cache.RequiresExactLocalRestore){
                        // Preserve HEAD's exact restore for Gemma/global and
                        // sliding-window state. It has no sparse page inventory.
                        diagnostic.Stage="Exact native KV export";
                        var checkpoint=await engine.SaveAsync(lease.Run,1,tokens,PoeticCache.EmptyDigest,ct);
                        RequireTurn();
                        diagnostic.Stage="Exact native KV restore";
                        await engine.ClearSlotAsync(ct);
                        tokens=await engine.RestoreAsync(checkpoint,ct);
                        Stage($"Exact native slot restored: {checkpoint.Manifest.Bytes:N0} bytes. Native global/windowed cache; no sparse pages or network transfer.");
                    }
                }
                int generation=PoeticBackend.CognitiveGenerationBudget(tokens.Length);
                Stage($"Native generation uses the remaining {generation:N0} tokens in the actual context window (no fixed answer token cap).");
                diagnostic.Stage="Native generation";
                var result=await engine.CompleteAsync(tokens,generation,ct,appendPrefix:nativePrefix);
                if(engine.SupportsNativeAppend&&nativePrefix>0)
                    Stage($"Native generation append: sent {tokens.Length-nativePrefix:N0} new token IDs, not the retained prefix.");
                if(result.Metrics.GeneratedTokens>=generation)Stage("Generation reached the native context boundary; submit a continuation if needed.");
                RequireTurn();
                CognitiveStore.Record(turn,"Output",_identity.Pin,result.Text,result.Metrics);
                // The answer is durable. Retention is optional and must not
                // mark a successful answer failed. Recheck the file generation
                // fence before publishing an extended checkpoint.
                if(retainedCore!=null&&retainedPages!=null&&checkpointProfile!=null){
                    try{
                        if(lease.Provider.LocalCheckpointProfile()!=checkpointProfile)
                            throw new InvalidDataException("Local model/engine files changed during this turn.");
                        var saved=await kvStore.PublishAsync(turn,checkpointProfile,retainedCore,retainedPages,ct);
                        CognitiveStore.Record(turn,"Cache",_identity.Pin,$"Retained native KV for the next instruction: {saved.Tokens:N0} prefix tokens, {saved.Pages:N0} pages, {saved.Bytes:N0} logical bytes. Wrote {saved.WrittenBytes:N0} new bytes ({saved.WrittenBlobs:N0} blobs); reused {saved.ReusedBytes:N0} bytes ({saved.ReusedBlobs:N0} blobs).");
                    }catch(Exception e) when(e is not OutOfMemoryException){
                        Console.Error.WriteLine("Optional Lotus KV retention: "+e.GetType().Name);
                    }
                }
                return;
            }

            diagnostic.Stage="Distributed KV prefix preparation";
            int[] previous=await engine.TemplateAsync(Messages(false),ct,cognitive:true);
            // Export only an exact prefix of the revised model token sequence.
            // A chat template may rewrite the generation suffix on new turns.
            int shared=CommonPrefix(previous,tokens);
            if(shared<1)shared=Math.Max(1,tokens.Length/2);
            var prefix=tokens[..shared];
            var prepared=await engine.CompleteAsync(prefix,0,ct);
            var first=await engine.SaveAsync(lease.Run,1,prefix,PoeticCache.EmptyDigest,ct);
            Stage("Native shared prefix saved.",prepared.Metrics);
            RequireTurn();
            var header=PoeticMessage(CognitiveWorkerOp,lease.Run);header["profile"]=lease.Provider.Profile;
            header["retain_pages"]=lease.Provider.Settings.RetainPages;
            diagnostic.Stage="Distributed KV transfer and worker inference";
            var connected=await OpenAxonAsync(peer,AxonCapability.NativeState,header,ct);
            using var session=connected.Item1;
            CheckPoetic(connected.Item2,CognitiveWorkerOp,lease.Run);
            if(S(connected.Item2,"profile")!=lease.Provider.Profile)throw new IOException("Native model state profile mismatch.");
            var wire=PoeticWireFor(session.Tls,RequireTurn);
            var initial=await PoeticCache.SendAsync(wire,first,ct);
            var firstPages=lease.Provider.Cache.UsesPages?await SendValueInventoryAsync(wire,first,ct):null;
            var ack=await ReadWithValuePagesAsync(session.Tls,wire,firstPages,ct);
            VerifyCheckpointAck(ack,first,initial);var initialStats=firstPages?.Verify(ack);
            Stage("Worker received the shared native state.",transfer:initial,pages:initialStats);
            var prefillNew=await engine.CompleteAsync(tokens,0,ct);
            var second=await engine.SaveAsync(lease.Run,2,tokens,first.Manifest.Digest,ct);
            var delta=await PoeticCache.SendAsync(wire,second,ct,first);
            var secondPages=lease.Provider.Cache.UsesPages?await SendValueInventoryAsync(wire,second,ct):null;
            ack=await ReadWithValuePagesAsync(session.Tls,wire,secondPages,ct);
            VerifyCheckpointAck(ack,second,delta);var updatedStats=secondPages?.Verify(ack);
            Stage("Worker restored the updated instruction state.",prefillNew.Metrics,delta,updatedStats);
            var answer=await ReadWithValuePagesAsync(session.Tls,wire,secondPages,ct);
            CheckPoetic(answer,"poetic.result.v1",lease.Run);RequireTurn();
            var metrics=answer["metrics"]?.Deserialize<PoeticMetrics>(WireOptions);
            string text=S(answer,"text");
            if(S(answer,"digest")!=second.Manifest.Digest||string.IsNullOrWhiteSpace(text)||text.Length>CognitiveLotusStore.MaxOutputCharacters||
                metrics==null||metrics.CachedTokens<0||metrics.CachedTokens>tokens.Length||
                metrics.PromptTokens<0||metrics.PromptTokens>tokens.Length||
                metrics.GeneratedTokens<1||metrics.GeneratedTokens>PoeticBackend.CognitiveGenerationBudget(tokens.Length)+4||
                !double.IsFinite(metrics.PromptMs)||metrics.PromptMs<0||!double.IsFinite(metrics.GenerationMs)||metrics.GenerationMs<0)
                throw new InvalidDataException("Invalid Lotus worker result.");
            var finalStats=secondPages?.Verify(answer);
            if(lease.Provider.PairedGpu&&metrics.GpuPageUploads==0)
                throw new InvalidDataException("CUDA worker did not report native page execution.");
            if(metrics.GpuPageUploads<0||metrics.GpuPageHits<0||metrics.GpuPageEvictions<0||
                metrics.GpuPoolBytes<0||metrics.GpuPoolBytes>256L*1024*1024||
                metrics.PredictedPages<0||metrics.PredictionHits<0||metrics.PredictionHits>metrics.PredictedPages)
                throw new InvalidDataException("Invalid CUDA worker telemetry.");
            // The primary durably accepts the result before acknowledging it.
            CognitiveStore.Record(turn,"Output",peer,text,metrics,pageStats:finalStats);
            var receipt=PoeticMessage("poetic.result.accepted.v1",lease.Run);receipt["digest"]=second.Manifest.Digest;
            if(secondPages!=null)receipt["pages_digest"]=secondPages.Digest;
            try{await WriteAsync(session.Tls,receipt,ct);}
            catch(IOException){Console.Error.WriteLine("Lotus output retained; worker receipt disconnected.");}
            catch(OperationCanceledException){Console.Error.WriteLine("Lotus output retained; worker receipt cancelled.");}
        }
        finally{try{await FinishPoeticAsync(lease,watch);}finally{creatorReservation?.Dispose();}}
    }
}
