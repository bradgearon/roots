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
        CognitiveWorkerOp="lotus.cognitive.worker.v2";
    CognitiveLotusStore? cognitiveStore;
    readonly Dictionary<string,long> cognitiveEncounterGrants=new(StringComparer.Ordinal);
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
    Task? cognitiveQueue;
    string? cognitiveArmedOwner;
    DateTimeOffset cognitiveArmUntil;
    CognitiveLotusStore CognitiveStore
    {
        get{lock(_gate)return cognitiveStore??=new(Path.Combine(_directory,"Lotuses"),_identity.Pin,EncounterLeader);}
    }
    internal CognitiveStatus CognitiveStatus()
    {
        lock(_gate)return new(_identity.Pin,poeticProvider!=null,poeticActive!=null||poeticPreparing,
            poeticProvider?.ModelName,poeticProvider?.Profile,_peers.Select(p=>new CognitivePeer(p.Pin,p.Host)).Concat(EncounterPeers()).DistinctBy(p=>p.Pin).ToArray(),
            cognitiveArmUntil>DateTimeOffset.UtcNow?cognitiveArmedOwner:null,cognitiveArmUntil,compute?.Budget.Policy.Enabled??false,
            _public?.Identity,_public?.CognitivePort??0,CognitiveModelChoices(_identity.Pin));
    }
    internal CognitiveStatus ArmCognitive(CognitiveArm request)
    {
        lock(_gate)
        {
            if(request.Owner!=null&&(!PrivateAllowed(request.Owner)||poeticProvider==null||
                compute?.Budget.Policy is not {Enabled:true,ReciprocalOnly:false}))
                throw new ArgumentException("Prepare the model, enable Astro sharing and select a bound owner.");
            cognitiveArmedOwner=request.Owner;
            cognitiveArmUntil=request.Owner==null?default:DateTimeOffset.UtcNow.AddHours(1);
            return CognitiveStatus();
        }
    }
    // Mobile creator consent uses the existing private Axon compute grant.
    long? CognitiveCreatorGrant(string actor)
    {
        lock(_gate){
            if(compute?.Budget.Policy is not {Enabled:true,ReciprocalOnly:false}||_lifetime.IsCancellationRequested)return null;
            if(PrivateAllowed(actor)&&computeGrants.TryGetValue(actor,out long epoch))return epoch;
            if(EncounterAllowed(actor)&&cognitiveEncounterGrants.TryGetValue(actor,out epoch))return epoch;
            return null;
        }
    }
    // A private binding authorizes bounded journal creation; it does not
    // authorize GPU execution. Keep the queued objective while the leader
    // awaits the separate compute grant or a locally configured model.
    string? CognitiveExecutionBlock(string owner,string? worker=null,string? modelId=null)
    {
        lock(_gate)
        {
            if(owner!=_identity.Pin){
                if(!CognitiveBound(owner))return "lotus_private_binding_required";
                if(compute==null)return "lotus_astro_unavailable";
                if(!compute.Budget.Policy.Enabled)return "lotus_astro_disabled";
                if(compute.Budget.Policy.ReciprocalOnly)return "lotus_astro_reciprocal_only";
                if(CognitiveCreatorGrant(owner)==null)return "lotus_compute_not_granted";
            }
            if(modelId==CognitiveModels.Gemma)
            {
                if(worker!=null)return "lotus_worker_unbound";
                if(!HostedCognitiveModel.Configured)return "lotus_model_not_configured";
                return null;
            }
            if(poeticProvider==null&&!File.Exists(PoeticProvider.SettingsPath))return "lotus_model_not_configured";
            if(worker!=null&&!PrivateAllowed(worker))return "lotus_worker_unbound";
            if(poeticPreparing||poeticActive!=null)return "lotus_leader_busy";
            return null;
        }
    }
    CognitiveSummary DescribeCognitive(CognitiveSummary summary)
    {
        if(summary.Status!="Queued")return summary;
        string? block=CognitiveExecutionBlock(summary.Info.Owner,summary.Info.Worker,summary.Info.ModelId);
        return block==null?summary:summary with{Status="Waiting",ExecutionBlock=block};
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
            bool canCreate=actor==_identity.Pin||PrivateAllowed(actor);
            var page=CognitiveStore.Catalog(actor,request.After,DescribeCognitive,_identity.Pin);
            return new(_identity.Pin,canCreate,File.Exists(PoeticProvider.SettingsPath),poeticProvider!=null,
                canCreate?poeticProvider?.ModelName:null,
                canCreate?_peers.Where(p=>p.Pin!=actor).Select(p=>new CognitivePeer(p.Pin,p.Host)).ToArray():[],
                page.Items,page.Next,CognitiveExecutionBlock(actor),canCreate?CognitiveModelChoices(actor):[]);
        }
    }
    CognitiveModelChoice[] CognitiveModelChoices(string actor)=>[
        new(CognitiveModels.Gemma,"Gemma · Six Stars service (GPU)",HostedCognitiveModel.Configured,CognitiveExecutionBlock(actor,null,CognitiveModels.Gemma)),
        new(CognitiveModels.Native,"Native KV · compatible model",poeticProvider!=null||File.Exists(PoeticProvider.SettingsPath),CognitiveExecutionBlock(actor,null,CognitiveModels.Native))
    ];
    internal async Task<CognitiveCatalogPage> CatalogCognitiveOnAsync(CognitiveCatalogOn request,CancellationToken ct)
    {
        if(request.Leader==_identity.Pin)return CatalogCognitive(new(request.After),_identity.Pin);
        if(!PoeticCache.IsDigest(request.Leader))throw new ArgumentException("Invalid Lotus leader.");
        var result=await RouteCognitiveAsync<CognitiveCatalogPage>(new(request.Leader,Guid.NewGuid()),CognitiveCatalogOp,new CognitiveCatalog(request.After),ct);
        if(result.Primary!=request.Leader||result.Items.Length>24||result.Items.Any(i=>CognitiveLotusAddress.Parse(i.Address).Primary!=request.Leader))
            throw new InvalidDataException("Lotus catalog correlation.");
        return result;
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
            result.Info.ModelId!=request.ModelId||result.Info.KnowledgeTopic!=request.KnowledgeTopic||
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
        var connected=await ConnectAsync(Current(address.Primary),message,ct);
        using var session=connected.Item1;
        if(!PrivateAllowed(address.Primary)||S(connected.Item2,"op")!=op)throw new IOException("Lotus primary route withdrawn.");
        return connected.Item2["data"]?.Deserialize<T>(WireOptions)??throw new InvalidDataException("Missing Lotus response.");
    }
    // The REP channel has already proven the exact persistent Encounter key.
    // It is deliberately scoped to Lotus control: no general private grant.
    JsonObject AcceptEncounterCognitive(string member,JsonObject request)
    {
        lock(_gate){
            if(!EncounterAllowed(member)||_public==null)return Error("lotus_encounter_binding_required");
            string leader=_public.Identity;
            string op=S(request,"op");
            if(N(request,"version")!=1)return Error("unsupported_version");
            try{
                object result;
                if(op==CognitiveCatalogOp){
                    var input=request["data"]?.Deserialize<CognitiveCatalog>(WireOptions)??new();
                    var page=CognitiveStore.Catalog(member,input.After,DescribeCognitive,leader);
                    result=new CognitiveCatalogPage(leader,true,File.Exists(PoeticProvider.SettingsPath),poeticProvider!=null,
                        poeticProvider?.ModelName,EncounterPeers(member),page.Items,page.Next,CognitiveExecutionBlock(member),CognitiveModelChoices(member));
                }else if(op==CognitiveCreateOp){
                    var input=request["data"]?.Deserialize<CognitiveCreate>(WireOptions)??throw new ArgumentException("Missing creation.");
                    // Encounter identities can participate in the journal;
                    // native worker transfer still requires private worker consent.
                    if(input.Worker!=null)return Error("lotus_worker_unbound");
                    if(input.Participants is {Length:>8}||(input.Participants??[]).Any(p=>p!=leader&&!EncounterAllowed(p)))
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
                        if(input.Nodes==null||input.Nodes.Length>8||input.Nodes.Any(p=>p!=leader&&!EncounterAllowed(p)))
                            return Error("lotus_participant_unbound");
                        result=CognitiveStore.Join(input,member);
                    }else if(op==CognitiveDecideOp){
                        result=CognitiveStore.Decide(payload.Deserialize<CognitiveJoinDecision>(WireOptions)!,member,
                            p=>p==leader||EncounterAllowed(p));
                    }else return Error("unsupported_operation");
                }
                if(!EncounterAllowed(member))return Error("lotus_encounter_binding_required");
                var response=Message(op);response["session"]=true;response["data"]=JsonSerializer.SerializeToNode(result,WireOptions);
                return response;
            }catch(Exception e) when(e is ArgumentException or InvalidOperationException or JsonException or IOException){
                return Error("lotus_unavailable_or_not_authorized");
            }
        }
    }
    async Task AcceptCognitiveControlAsync(SslStream tls,string member,string grant,bool enroll,JsonObject request,CancellationToken ct)
    {
        try
        {
            if(!PrivateAllowed(member)||!B(request,"session")){
                await WriteAsync(tls,Error("lotus_private_binding_required"),ct);return;
            }
            string op=S(request,"op");object result;
            if(op==CognitiveCatalogOp)
                result=CatalogCognitive(request["data"]?.Deserialize<CognitiveCatalog>(WireOptions)??new(),member);
            else if(op==CognitiveCreateOp)
            {
                var input=request["data"]?.Deserialize<CognitiveCreate>(WireOptions)??throw new ArgumentException("Missing creation.");
                try{result=CreateCognitiveFor(input,member);}
                catch(ArgumentException){await WriteAsync(tls,Error("lotus_invalid_creation"),ct);return;}
                catch(InvalidOperationException){await WriteAsync(tls,Error("lotus_creation_capacity"),ct);return;}
            }
            else if(op==CognitiveJoinOp)
            {
                var input=request["data"]?.Deserialize<CognitiveJoin>(WireOptions)??throw new ArgumentException("Missing join request.");
                result=JoinCognitiveFor(input,member);
            }
            else if(op==CognitiveDecideOp)
            {
                var input=request["data"]?.Deserialize<CognitiveJoinDecision>(WireOptions)??throw new ArgumentException("Missing join decision.");
                result=DecideCognitiveFor(input,member);
            }
            else if(op==CognitiveOpenOp)
            {
                var input=request["data"]?.Deserialize<CognitiveOpen>(WireOptions)??throw new ArgumentException("Missing address.");
                result=OpenCognitiveFor(input,member);
            }
            else if(op==CognitiveInstructionOp)
            {
                var input=request["data"]?.Deserialize<CognitiveInstruction>(WireOptions)??throw new ArgumentException("Missing instruction.");
                lock(_gate)
                {
                    if(!PrivateAllowed(member))throw new IOException("Private Axon withdrawn.");
                    result=CognitiveStore.Instruct(input,member);KickCognitive();
                }
            }
            else throw new ArgumentException("Unknown Lotus control operation.");
            if(!PrivateAllowed(member))throw new IOException("Private Axon withdrawn.");
            var response=Message(op);response["session"]=true;response["data"]=JsonSerializer.SerializeToNode(result,WireOptions);
            if(enroll)response["member_token"]=grant;
            await WriteAsync(tls,response,ct);
        }
        catch(Exception e) when(e is ArgumentException or InvalidOperationException or JsonException or IOException)
        {
            await WriteAsync(tls,Error("lotus_unavailable_or_not_authorized"),ct);
        }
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
                lock(_gate)
                {
                    turn=CognitiveStore.StartNext(info=>CognitiveExecutionBlock(info.Owner,info.Worker,info.ModelId)==null);
                    if(turn==null){cognitiveQueue=null;return;}
                }
                try{await ExecuteCognitiveAsync(turn);}
                catch(Exception e) when(e is not OutOfMemoryException)
                {
                    CognitiveStore.Record(turn,_lifetime.IsCancellationRequested?"Interrupted":"Failed",_identity.Pin,
                        "Execution stopped: "+e.GetType().Name+". "+(e is InvalidOperationException?"Check model preparation and worker availability.":"Review the host and worker status."));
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
            if(p==null||poeticPreparing||poeticActive!=null||_lifetime.IsCancellationRequested||
                profile!=null&&p.Profile!=profile||peer!=_identity.Pin&&!PrivateAllowed(peer))return null;
            AstroComputeRuntime? runtime=null;IDisposable? reservation=null;
            if(incoming)
            {
                if(cognitiveArmedOwner!=peer||cognitiveArmUntil<=DateTimeOffset.UtcNow)return null;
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
            lock(_gate)if(cognitiveArmedOwner!=lease.Peer||cognitiveArmUntil<=DateTimeOffset.UtcNow)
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
            bool retain=lease.Provider.Settings.PagedValues&&lease.Provider.Settings.RetainPages&&B(request,"retain_pages");
            ready["retain_pages"]=retain;
            if(enroll)ready["member_token"]=grant;
            await WriteAsync(tls,ready,handshake);
            // This existing worker restores real native checkpoints and runs
            // the resulting token sequence. It does not contain poetic prompts.
            await ServePoeticAsync(tls,lease,retain);
        }
        catch(Exception e) when(e is not OutOfMemoryException){Console.Error.WriteLine("Lotus worker stopped: "+e.GetType().Name);}
        finally{await FinishPoeticAsync(lease,watch);}
    }
    static PoeticBackend.Chat[] CognitiveMessages(CognitiveTurn turn,int skip,bool includeCurrent)
    {
        var successful=turn.History.Where(e=>e.Kind=="Instruction").Select(e=>(Instruction:e,
            Answer:turn.History.FirstOrDefault(a=>a.Kind=="Output"&&a.RequestId==e.RequestId)))
            .Where(x=>x.Answer!=null).Skip(skip).ToArray();
        var messages=new List<PoeticBackend.Chat>();
        string objective="Persistent Lotus objective:\n"+turn.Info.Objective+"\n\n";
        foreach(var item in successful)
        {
            messages.Add(new("user",(messages.Count==0?objective:"")+item.Instruction.Text));
            messages.Add(new("assistant",item.Answer!.Text));
        }
        if(includeCurrent)messages.Add(new("user",(messages.Count==0?objective:"")+turn.Instruction.Text));
        else if(messages.Count==0)messages.Add(new("user",objective));
        else messages.RemoveAt(messages.Count-1); // previous generation prefix
        return messages.ToArray();
    }
    async Task ExecuteCognitiveAsync(CognitiveTurn turn)
    {
        if(turn.Info.ModelId==CognitiveModels.Gemma){await ExecuteHostedCognitiveAsync(turn);return;}
        var peer=turn.Info.Worker??_identity.Pin;
        string creator=turn.Info.Owner;
        bool remoteCreator=creator!=_identity.Pin;
        long? creatorEpoch=remoteCreator?CognitiveCreatorGrant(creator):null;
        if(remoteCreator&&creatorEpoch==null)throw new IOException("Lotus creator compute permission withdrawn.");
        if(poeticProvider==null)
        {
            CognitiveStore.Record(turn,"Stage",_identity.Pin,"Preparing the configured primary model.");
            await PreparePoeticAsync(new PoeticPrepare(null),_lifetime.Token);
        }
        var lease=BeginCognitive(Guid.NewGuid(),peer,null,false,_lifetime.Token)
            ??throw new InvalidOperationException("Prepare a compatible local model; the native slot or private route may be unavailable.");
        AstroComputeRuntime? creatorRuntime=remoteCreator?Volatile.Read(ref compute):null;
        IDisposable? creatorReservation=null;
        void RequireCreator()
        {
            if(remoteCreator&&(CognitiveCreatorGrant(creator)!=creatorEpoch||creatorRuntime==null||
                !ReferenceEquals(creatorRuntime,Volatile.Read(ref compute))||!creatorRuntime.MayContinuePoetic(lease.Provider.Gpu)))
                throw new IOException("Lotus creator grant or Astro budget withdrawn.");
        }
        void RequireTurn(){RequireCognitive(lease);RequireCreator();}
        Task watch=Task.CompletedTask;
        void Stage(string text,PoeticMetrics? metrics=null,PoeticTransfer? transfer=null,PoeticPageStats? pages=null)=>
            CognitiveStore.Record(turn,"Stage",_identity.Pin,text,metrics,transfer,pages);
        try
        {
            if(remoteCreator)
                creatorReservation=creatorRuntime?.ReservePoetic(lease.Provider.Gpu,lease.Provider.ModelBytes)
                    ??throw new InvalidOperationException("Primary Astro budget does not admit this Lotus.");
            RequireTurn();watch=WatchCognitiveAsync(lease,RequireCreator);
            var ct=lease.Token;
            Stage("Starting "+lease.Provider.ModelName+" on the "+(lease.Provider.Gpu?"GPU":"CPU")+".");
            await using var engine=await PoeticBackend.StartAsync(lease.Provider,ct);
            int skip=0;int[] tokens;
            int exchanges=turn.History.Count(e=>e.Kind=="Output");
            while(true)
            {
                try{tokens=await engine.TemplateAsync(CognitiveMessages(turn,skip,true),ct);break;}
                catch(InvalidDataException) when(skip<exchanges){skip++;}
            }
            if(skip>0)Stage("Context window: retained objective and newest exchanges; "+skip+" older exchanges remain in the journal, outside this native prompt.");
            RequireTurn();
            if(turn.Info.Worker==null)
            {
                var prefill=await engine.CompleteAsync(tokens,0,ct);
                Stage("Native KV prefilled.",prefill.Metrics);
                var result=await engine.CompleteAsync(tokens,PoeticBackend.WriteTokens,ct);
                RequireTurn();
                CognitiveStore.Record(turn,"Output",_identity.Pin,result.Text,result.Metrics);
                return;
            }

            int[] previous=await engine.TemplateAsync(CognitiveMessages(turn,skip,false),ct);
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
            var connected=await ConnectAsync(Current(peer),header,ct);
            using var session=connected.Item1;
            CheckPoetic(connected.Item2,CognitiveWorkerOp,lease.Run);
            if(S(connected.Item2,"profile")!=lease.Provider.Profile)throw new IOException("Native model state profile mismatch.");
            var wire=PoeticWireFor(session.Tls,RequireTurn);
            var initial=await PoeticCache.SendAsync(wire,first,ct);
            var firstPages=lease.Provider.Settings.PagedValues?await SendValueInventoryAsync(wire,first,ct):null;
            var ack=await ReadWithValuePagesAsync(session.Tls,wire,firstPages,ct);
            VerifyCheckpointAck(ack,first,initial);var initialStats=firstPages?.Verify(ack);
            Stage("Worker received the shared native state.",transfer:initial,pages:initialStats);
            var prefillNew=await engine.CompleteAsync(tokens,0,ct);
            var second=await engine.SaveAsync(lease.Run,2,tokens,first.Manifest.Digest,ct);
            var delta=await PoeticCache.SendAsync(wire,second,ct,first);
            var secondPages=lease.Provider.Settings.PagedValues?await SendValueInventoryAsync(wire,second,ct):null;
            ack=await ReadWithValuePagesAsync(session.Tls,wire,secondPages,ct);
            VerifyCheckpointAck(ack,second,delta);var updatedStats=secondPages?.Verify(ack);
            Stage("Worker restored the updated instruction state.",prefillNew.Metrics,delta,updatedStats);
            var answer=await ReadWithValuePagesAsync(session.Tls,wire,secondPages,ct);
            CheckPoetic(answer,"poetic.result.v1",lease.Run);RequireTurn();
            var metrics=answer["metrics"]?.Deserialize<PoeticMetrics>(WireOptions);
            string text=S(answer,"text");
            if(S(answer,"digest")!=second.Manifest.Digest||string.IsNullOrWhiteSpace(text)||text.Length>12000||
                metrics==null||metrics.CachedTokens<0||metrics.CachedTokens>tokens.Length||
                metrics.PromptTokens<0||metrics.PromptTokens>tokens.Length||
                metrics.GeneratedTokens is <1 or >PoeticBackend.WriteTokens+4||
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
