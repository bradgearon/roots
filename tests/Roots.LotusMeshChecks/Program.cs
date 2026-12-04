// Model-free test of the actual private TCP listener, pinned TLS, member
// proof, alternate-port routing, persisted Lotus membership and instructions.
using System.Net;
using System.Net.Sockets;
using System.Net.Security;
using System.Security.Authentication;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using Wds.Roots.Api.Lotus;
using Wds.Roots.Host;

static void Check(bool value,string message){if(!value)throw new Exception(message);}
static async Task Reject(Func<Task> f)
{
    try{await f();}
    catch(Exception e) when(e is IOException or ArgumentException or InvalidOperationException){return;}
    throw new Exception("Expected rejection from private Mesh.");
}
IntelligenceMappingChecks.Run();
ChatAxonChecks.Run();
SpeechAxonChecks.Run();
await AstroResidencyChecks.RunAsync();
await AstroEventPipeChecks.RunAsync();
await ResidentCognitiveChecks.RunAsync();
string dir=Path.Combine(Path.GetTempPath(),"roots-lotus-mesh-"+Guid.NewGuid().ToString("N"));
using var deadline=new CancellationTokenSource(TimeSpan.FromSeconds(45));
MeshNetworkProfile Network()=>new(IPAddress.Loopback,0,
    peer=>new IPEndPoint(IPAddress.Parse(peer.Host),peer.Port),
    (remote,local)=>IPAddress.IsLoopback(remote)&&(local==null||IPAddress.IsLoopback(local)));
try{
    await using var a=new DesktopMeshService(null!,Path.Combine(dir,"a"),true,networkProfile:Network());
    await using var b=new DesktopMeshService(null!,Path.Combine(dir,"b"),true,networkProfile:Network());
    await using var c=new DesktopMeshService(null!,Path.Combine(dir,"c"),true,networkProfile:Network());
    a.Enable(true);b.Enable(true);c.Enable(true);
    var ai=MeshInvitation.Parse(a.Invitations().Single());
    var bi=MeshInvitation.Parse(b.Invitations().Single());
    var ci=MeshInvitation.Parse(c.Invitations().Single());
    Check(ai.Pin!=bi.Pin&&bi.Pin!=ci.Pin&&ci.Pin!=ai.Pin,"Independent identities.");
    Check(ai.Port!=bi.Port&&bi.Port!=ci.Port&&ci.Port!=ai.Port,"Independent TCP ports.");
    Check(ai.Host==bi.Host&&bi.Host==ci.Host,"Same physical network address.");
    a.Bind(bi.Uri);b.Bind(ai.Uri);a.Bind(ci.Uri);c.Bind(ai.Uri);
    var remoteCreated=await b.CreateCognitiveOnAsync(ai.Pin,new(Guid.NewGuid(),"Phone-created Lotus","Create before GPU setup"),deadline.Token);
    Check(remoteCreated.Info.Owner==bi.Pin&&remoteCreated.Status=="Waiting"&&remoteCreated.ExecutionBlock=="lotus_astro_unavailable",
        "Authenticated remote creator receives a durable address before model/compute setup.");
    var remoteView=await b.OpenCognitiveAsync(new(remoteCreated.Info.Address),deadline.Token);
    Check(remoteView.Summary.Pending==1&&remoteView.Events[0].Kind=="Instruction","Initial work remains queued without authorization.");
    var queuedInput=await b.InstructCognitiveAsync(new(remoteCreated.Info.Address,Guid.NewGuid(),"Add context while waiting"),deadline.Token);
    Check(queuedInput.Actor==bi.Pin,"Authorized member can add input without executing GPU work.");
    var created=a.CreateCognitive(new(Guid.NewGuid(),"Same-host Lotus","Model-free Mesh checks",Participants:[bi.Pin]));
    string address=created.Info.Address;
    var opened=await b.OpenCognitiveAsync(new(address),deadline.Token);
    Check(opened.Summary.Info.Contains(bi.Pin),"Bound participant opens the leader's actual journal.");
    await Reject(async()=>{await c.OpenCognitiveAsync(new(address),deadline.Token);});
    var join=new CognitiveJoin(address,Guid.NewGuid(),[]);
    var pending=await c.JoinCognitiveAsync(join,deadline.Token);
    Check(pending.Status=="Pending","Join routes over private TLS.");
    await Reject(async()=>{await b.DecideCognitiveAsync(new(address,pending.RequestId,true),deadline.Token);});
    var approval=await a.DecideCognitiveAsync(new(address,pending.RequestId,true),deadline.Token);
    Check(approval.Status=="Approved","Leader admission.");
    Check((await c.JoinCognitiveAsync(join,deadline.Token)).Status=="Approved","Requester sees approval.");
    var text=new CognitiveInstruction(address,Guid.NewGuid(),"Hello from another local node");
    var instruction=await c.InstructCognitiveAsync(text,deadline.Token);
    Check(instruction.Actor==ci.Pin&&instruction.Text==text.Text,"Leader records authenticated sender.");
    a.Unbind(ci.Pin);
    await Reject(async()=>{await c.OpenCognitiveAsync(new(address),deadline.Token);});
    Console.WriteLine("Same-address independent identity, TLS ports, membership and input passed.");
    // Reproduce the phone screenshot: the peer has only an Encounter
    // subscription, no private invitation or private compute grant.
    using var phone=ECDsa.Create(ECCurve.NamedCurves.nistP256);
    using var participant=ECDsa.Create(ECCurve.NamedCurves.nistP256);
    using var outsider=ECDsa.Create(ECCurve.NamedCurves.nistP256);
    using var newcomer=ECDsa.Create(ECCurve.NamedCurves.nistP256);
    string phoneId=DesktopRepChannel.Fingerprint(phone);
    string participantId=DesktopRepChannel.Fingerprint(participant);
    string outsiderId=DesktopRepChannel.Fingerprint(outsider);
    string newcomerId=DesktopRepChannel.Fingerprint(newcomer);
    string leaderDirectory=Path.Combine(dir,"encounter-leader");
    string subscriptions=Path.Combine(leaderDirectory,"External","subscriptions");
    Directory.CreateDirectory(subscriptions);
    foreach(string id in new[]{phoneId,participantId,newcomerId})
        File.WriteAllText(Path.Combine(subscriptions,id+".axon"),JsonSerializer.Serialize(new{
            Id=id,Root="",After="",Received=0L,Blocked=false,Host="127.0.0.1",Via="IP",Status="Bound",LastSeen=1L
        }));
    await using var leader=new DesktopMeshService(null!,leaderDirectory,true,networkProfile:Network(),encounterNetworkProfile:Network());
    var leaderStatus=leader.CognitiveStatus();
    string encounterId=leaderStatus.EncounterPin??throw new Exception("Missing Encounter identity.");
    Check(encounterId!=leaderStatus.LocalPin&&leaderStatus.EncounterPort>0,"Use real Encounter identity and listener.");
    Check(leaderStatus.Peers.Any(p=>p.Pin==phoneId&&!p.CanWork),"Existing Encounter appears without a private invitation.");
    var json=new JsonSerializerOptions(JsonSerializerDefaults.Web);
    string pairedCredential=new string('a',64)+":"+new string('b',64);
    string[] currentKeys=[pairedCredential];
    leader.AttachCognitivePairing(()=>currentKeys);
    var receipts=new CognitivePairingAuthority(Path.Combine(leaderDirectory,"paired-cognitive"),()=>currentKeys);
    async Task<JsonObject> Call(ECDsa key,string op,object payload,bool paired=false){
        using var client=new TcpClient(AddressFamily.InterNetwork);
        await client.ConnectAsync(IPAddress.Loopback,leaderStatus.EncounterPort,deadline.Token);
        using var tls=new SslStream(client.GetStream(),false,(_,certificate,_,_)=>certificate!=null);
        await tls.AuthenticateAsClientAsync(new SslClientAuthenticationOptions{
            TargetHost="localhost",EnabledSslProtocols=SslProtocols.Tls12|SslProtocols.Tls13},deadline.Token);
        using var channel=await DesktopRepChannel.OpenOverTlsAsync(tls,key,true,encounterId,deadline.Token);
        string operation=op=="presence"?"axon.presence.v1":"lotus.cognitive."+op+".v1";
        var request=new JsonObject{["version"]=1,["op"]=operation,["data"]=JsonSerializer.SerializeToNode(payload,json)};
        if(paired)request["pairing_proofs"]=new JsonArray(JsonValue.Create(CognitivePairingAuthority.Proof(pairedCredential,
            encounterId,DesktopRepChannel.Fingerprint(key),channel.ChannelBinding,operation)));
        await channel.SendAsync(request,deadline.Token);
        return await channel.ReadAsync(deadline.Token);
    }
    T Data<T>(JsonObject reply)=>reply["data"]!.Deserialize<T>(json)!;
    string presenceNonce=Guid.NewGuid().ToString("N");
    var presence=await Call(phone,"presence",new{nonce=presenceNonce});
    Check(presence["op"]?.GetValue<string>()=="axon.presence.v1"&&
        presence["data"]?["identity"]?.GetValue<string>()==encounterId&&
        presence["data"]?["nonce"]?.GetValue<string>()==presenceNonce,"Presence is authenticated and correlated.");
    Check((await Call(outsider,"presence",new{nonce=presenceNonce})).ContainsKey("error"),"Unbound peers cannot probe bound control.");
    var catalog=Data<CognitiveCatalogPage>(await Call(phone,"catalog",new CognitiveCatalog()));
    Check(catalog.Primary==encounterId&&catalog.CanCreate&&catalog.Workers.Any(p=>p.Pin==participantId&&!p.CanWork),
        "Leader offers existing bound Encounter participants.");
    Check(catalog.ExecutionBlock=="lotus_astro_unavailable","No public binding implicitly grants compute.");
    Check(!receipts.Allows(encounterId,phoneId),"No pairing inferred from ordinary Encounter.");
    _=await Call(phone,"catalog",new CognitiveCatalog(),paired:true);
    Check(receipts.Allows(encounterId,phoneId)&&!receipts.Allows(encounterId,participantId),"Authenticated existing key authorizes only the proven device.");
    Check(!receipts.Allows(leaderStatus.LocalPin,phoneId),"Receipt cannot be replayed under another leader identity.");
    currentKeys=[new string('c',64)+":"+new string('b',64)];
    Check(!receipts.Allows(encounterId,phoneId),"Rotated credential invalidates retained receipt.");
    currentKeys=[pairedCredential];
    var wrongProof=new JsonArray(JsonValue.Create(CognitivePairingAuthority.Proof(pairedCredential,encounterId,phoneId,new string('d',64),"lotus.cognitive.catalog.v1")));
    Check(!receipts.Enroll(encounterId,newcomerId,new string('e',64),"lotus.cognitive.catalog.v1",wrongProof),"Proof is bound to both device and TLS session.");
    receipts.Revoke(phoneId);
    _=await Call(phone,"catalog",new CognitiveCatalog(),paired:true);
    Check(!receipts.Allows(encounterId,phoneId),"Persisted revocation prevents automatic re-enrollment.");
    receipts.AllowReenrollment(phoneId);
    _=await Call(phone,"catalog",new CognitiveCatalog(),paired:true);
    Check(receipts.Allows(encounterId,phoneId),"Explicit local reauthorization can restore pairing.");

    var createRequest=new CognitiveCreate(Guid.NewGuid(),"Encounter Lotus","Private objective",Participants:[participantId]);
    var encounterCreated=Data<CognitiveSummary>(await Call(phone,"create",createRequest));
    Check(encounterCreated.Info.Owner==phoneId&&encounterCreated.Info.Primary==encounterId&&encounterCreated.Status=="Waiting",
        "Phone creates a durable Lotus with the Encounter identity before GPU setup.");
    string ea=encounterCreated.Info.Address;
    var memberView=Data<CognitiveView>(await Call(participant,"open",new CognitiveOpen(ea)));
    Check(memberView.Summary.Info.Contains(participantId),"Selected Encounter member can read.");
    var memberInput=Data<CognitiveEvent>(await Call(participant,"instruction",new CognitiveInstruction(ea,Guid.NewGuid(),"Participant input")));
    Check(memberInput.Actor==participantId,"Input is authenticated by Encounter signing key.");
    var denied=await Call(outsider,"create",createRequest with{Id=Guid.NewGuid()});
    Check(denied["error"]?.GetValue<string>()=="lotus_encounter_binding_required","Unbound identity cannot create.");
    Check((await Call(newcomer,"open",new CognitiveOpen(ea))).ContainsKey("error"),"Bound nonmember cannot read.");
    var joinReceipt=Data<CognitiveJoinReceipt>(await Call(newcomer,"join",new CognitiveJoin(ea,Guid.NewGuid(),[])));
    Check(joinReceipt.Status=="Pending","Bound requester needs membership approval.");
    var approved=Data<CognitiveJoinReceipt>(await Call(phone,"join-decision",new CognitiveJoinDecision(ea,joinReceipt.RequestId,true)));
    Check(approved.Status=="Approved","Creator can admit bound requester.");
    Check(Data<CognitiveView>(await Call(newcomer,"open",new CognitiveOpen(ea))).Summary.Info.Contains(newcomerId),"Approved member receives journal.");
    var privateCreated=leader.CreateCognitive(new(Guid.NewGuid(),"Private route","Unrelated private objective"));
    Check((await Call(phone,"open",new CognitiveOpen(privateCreated.Info.Address))).ContainsKey("error"),"Encounter control cannot read private-route Lotuses.");
    string forged=new CognitiveLotusAddress(leaderStatus.LocalPin,createRequest.Id).ToString();
    await Reject(async()=>{await leader.OpenCognitiveAsync(new(forged),deadline.Token);});
    Check((await leader.OpenCognitiveAsync(new(ea),deadline.Token)).Summary.Info.Address==ea,"Local admin opens Encounter Lotus without rewriting identity.");
    leader.BlockPublic(participantId,true);
    Check((await Call(participant,"open",new CognitiveOpen(ea)))["error"]?.GetValue<string>()=="lotus_encounter_binding_required","Blocking existing Axon revokes access.");
    Console.WriteLine("Encounter-only TLS Lotus creation, selection, input, join and access isolation passed.");
    // A desktop-originated session is usable even when the desktop's
    // incoming route cannot be reached by the phone. Run the production
    // reverse connector against an isolated phone-side TLS fixture.
    string relayDirectory=Path.Combine(dir,"return-route");
    Directory.CreateDirectory(Path.Combine(relayDirectory,"subscriptions"));
    File.WriteAllText(Path.Combine(relayDirectory,"subscriptions",phoneId+".axon"),JsonSerializer.Serialize(new{
        Id=phoneId,Root="",After="",Received=0L,Blocked=false,Host="127.0.0.1",Via="IP",Status="Bound",LastSeen=1L
    }));
    using var fixtureTls=new DesktopMeshIdentity(Path.Combine(dir,"return-route-tls"));
    await using var relay=new DesktopPublicAxonService(null!,Directory.GetCurrentDirectory(),relayDirectory,discover:false);
    int fulfilled=0;
    relay.StartCognitiveControl(fixtureTls.Certificate,(actor,binding,request)=>{
        Check(actor==phoneId&&binding.Length==64,"Reverse control uses authenticated caller and transcript.");
        Check(request["op"]?.GetValue<string>()=="lotus.cognitive.open.v1","Reverse delivery preserves capability.");
        Interlocked.Increment(ref fulfilled);
        return new JsonObject{["version"]=1,["op"]="lotus.cognitive.open.v1",["session"]=true,["data"]=new JsonObject{["fixture"]=true}};
    },Network());
    var phoneListener=new TcpListener(IPAddress.Loopback,0);
    phoneListener.Start();
    try{
        var endpoint=(IPEndPoint)phoneListener.LocalEndpoint;
        string desireId=Guid.NewGuid().ToString("D");
        var servePhone=Task.Run(async()=>{
            using var accepted=await phoneListener.AcceptTcpClientAsync(deadline.Token);
            using var stream=new SslStream(accepted.GetStream(),false);
            await stream.AuthenticateAsServerAsync(new SslServerAuthenticationOptions{
                ServerCertificate=fixtureTls.Certificate,EnabledSslProtocols=SslProtocols.Tls12|SslProtocols.Tls13},deadline.Token);
            using var channel=await DesktopRepChannel.OpenOverTlsAsync(stream,phone,false,relay.Identity,deadline.Token);
            var poll=await channel.ReadAsync(deadline.Token);
            Check(poll["op"]?.GetValue<string>()=="axon.control.poll.v1","Desktop initiates a shared control poll.");
            string nonce=poll["nonce"]!.GetValue<string>();
            await channel.SendAsync(new JsonObject{
                ["version"]=1,["op"]="axon.control.poll.v1",["nonce"]=nonce,
                ["requests"]=new JsonArray(new JsonObject{["id"]=desireId,
                    ["request"]=new JsonObject{["version"]=1,["op"]="lotus.cognitive.open.v1",["data"]=new JsonObject()}})
            },deadline.Token);
            var response=await channel.ReadAsync(deadline.Token);
            Check(response["op"]?.GetValue<string>()=="axon.control.results.v1"&&response["nonce"]?.GetValue<string>()==nonce&&
                response["results"]?[0]?["id"]?.GetValue<string>()==desireId&&
                response["results"]?[0]?["response"]?["data"]?["fixture"]?.GetValue<bool>()==true,"Return route correlates the actual result.");
        });
        await relay.PollBoundAxonAsync(phoneId,endpoint,deadline.Token,Network());
        await servePhone;
        Check(fulfilled==1,"One queued request fulfilled exactly once.");
        relay.SetBlocked(phoneId,true);
        await Reject(()=>relay.PollBoundAxonAsync(phoneId,endpoint,deadline.Token,Network()));
        Check(fulfilled==1,"Revoked peer cannot use return route.");
    }finally{phoneListener.Stop();}
    Console.WriteLine("Authenticated Axon presence and desktop-originated control route passed.");

}finally{if(Directory.Exists(dir))Directory.Delete(dir,true);}
