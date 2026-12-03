// Model-free test of the actual private TCP listener, pinned TLS, member
// proof, alternate-port routing, persisted Lotus membership and instructions.
using System.Net;
using Wds.Roots.Api.Lotus;
using Wds.Roots.Host;

static void Check(bool value,string message){if(!value)throw new Exception(message);}
static async Task Reject(Func<Task> f)
{
    try{await f();}
    catch(Exception e) when(e is IOException or ArgumentException or InvalidOperationException){return;}
    throw new Exception("Expected rejection from private Mesh.");
}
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
    var hostedCreated=await b.CreateCognitiveOnAsync(ai.Pin,new(Guid.NewGuid(),"Hosted Gemma","Use backend Axon",Model:LotusIntelligenceModels.Gemma),deadline.Token);
    Check(hostedCreated.Info.Model==LotusIntelligenceModels.Gemma&&hostedCreated.Status=="Waiting","Remote hosted selection persists and waits for compute grant.");
    var hostedView=await b.OpenCognitiveAsync(new(hostedCreated.Info.Address),deadline.Token);
    Check(hostedView.Summary.Info.Model==LotusIntelligenceModels.Gemma,"Hosted selection round-trips over the authenticated Axon.");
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
}finally{if(Directory.Exists(dir))Directory.Delete(dir,true);}
