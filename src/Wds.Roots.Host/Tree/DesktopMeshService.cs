using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Net;
using System.Net.Security;
using System.Net.Sockets;
using System.Security.Authentication;
using System.Security.Cryptography.X509Certificates;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;
using Wds.Roots.Tree;
using Wds.Roots.Api.Binary;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

/// <summary>Roots Mesh v1 on TCP 8233. No HTTP, plaintext, or model endpoint.
/// Authenticated sessions exchange the same graph fragments as Android.</summary>
internal sealed partial class DesktopMeshService : IAsyncDisposable
{
    const int Port=8233, FrameLimit=256*1024, PageSize=256, BatchSize=32;
    static readonly JsonSerializerOptions WireOptions=new(JsonSerializerDefaults.Web){Encoder=JavaScriptEncoder.UnsafeRelaxedJsonEscaping};
    readonly DesktopTreeService _tree;
    readonly MeshNetworkProfile? networkProfile;
    readonly int meshPort;
    bool RouteAllowed(IPAddress address,IPAddress? local)=>networkProfile?.Allow(address,local)??DesktopMeshNetwork.SameSubnet(address,local);
    readonly DesktopMeshIdentity _identity;
    readonly DesktopPublicAxonService? _public;
    readonly string _publicError="";
    readonly string _directory;
    readonly bool _lan;
    readonly object _gate=new();
    readonly SemaphoreSlim _receive=new(1,1);
    readonly ConcurrentDictionary<string,int> _demand=new(StringComparer.Ordinal);
    readonly CancellationTokenSource _lifetime=new();
    CancellationTokenSource? _serving;
    TcpListener? _listener;
    Task? _accept;
    List<MeshInvitation> _peers;
    bool _enabled;
    string _status="Sharing off";
    Task? _receiveJob;
    string _receiveStatus="Idle";
    object? _receiveResult;
    public object StartReceive()
    {
        lock(_gate)
        {
            if(!_lan||(_peers.Count==0&&_public==null))throw new InvalidOperationException("No public discovery or private LAN Axon is available.");
            if(_receiveJob is {IsCompleted:false})return new {ok=true,running=true};
            _receiveStatus="Receiving";_receiveResult=null;
            _receiveJob=Task.Run(async ()=>{
                try{
                    bool hasPrivate;lock(_gate)hasPrivate=_peers.Count>0;
                    Task<MeshReceiveResult>? publicReceive=_public?.RequestAsync(_lifetime.Token);
                    MeshReceiveResult privateResult=new(0,0,0,0),publicResult=new(0,0,0,0);
                    if(hasPrivate)
                    {
                        try{privateResult=await ReceiveAsync(_lifetime.Token);}
                        catch(Exception) when(!_lifetime.IsCancellationRequested){privateResult=new(0,0,0,1);}
                    }
                    if(publicReceive!=null)publicResult=await publicReceive;
                    var result=new MeshReceiveResult(privateResult.Peers+publicResult.Peers,privateResult.Inserted+publicResult.Inserted,
                        privateResult.Missing+publicResult.Missing,privateResult.Failed+publicResult.Failed);
                    lock(_gate){_receiveResult=result;_receiveStatus=result.Missing>0?"Continuation pending":result.Failed>0?"Completed with unavailable peers":"Completed";}
                }catch(OperationCanceledException){lock(_gate)_receiveStatus="Cancelled";}
                catch(Exception e){lock(_gate)_receiveStatus="Receive failed: "+e.GetType().Name;}
            });
            return new {ok=true,running=true};
        }
    }
    public DesktopMeshService(DesktopTreeService tree,string directory,bool lan,string? repositoryRoot=null,MeshNetworkProfile? networkProfile=null,int meshPort=Port,bool privateOnly=false,MeshNetworkProfile? encounterNetworkProfile=null)
    {
        if(tree==null&&networkProfile==null)throw new ArgumentNullException(nameof(tree));
        _tree=tree!;_directory=directory;_lan=lan;this.networkProfile=networkProfile;this.meshPort=meshPort;
        if(meshPort is <1024 or >65535)throw new ArgumentOutOfRangeException(nameof(meshPort));
        _identity=new DesktopMeshIdentity(directory);
        string file=Path.Combine(directory,"peers.protected");
        _peers=File.Exists(file)?JsonSerializer.Deserialize<List<MeshInvitation>>(_identity.ReadProtected(file))??[]:[];
        if(_peers.Count>8||_peers.Any(p=>!MeshGraphItem.IsHash(p.Pin)||!MeshGraphItem.IsHash(p.Token)||p.Port is <1024 or >65535))
            throw new InvalidDataException("Invalid saved Axon peers.");
        LoadAstroGrants();
        OpenContributionLedger();
        _enabled=File.Exists(Path.Combine(directory,"serving.enabled"));
        if(_enabled&&_lan)Start();
        if(encounterNetworkProfile!=null||!privateOnly&&networkProfile==null&&_lan&&Environment.GetEnvironmentVariable("ROOTS_PUBLIC_AXONS_DISABLED")!="1")
        {
            try{
                _public=new DesktopPublicAxonService(_tree,repositoryRoot??Directory.GetCurrentDirectory(),Path.Combine(directory,"External"),discover:encounterNetworkProfile==null);
                _public.StartCognitiveControl(_identity.Certificate,AcceptEncounterCognitive,encounterNetworkProfile);
            }
            catch(Exception e){_publicError=e.GetType().Name;Console.Error.WriteLine("Public Axon discovery unavailable: "+_publicError);}
        }
        InitializeIntelligenceMappings();
        StartPresence();
        if(networkProfile==null&&!privateOnly)StartResidentCognitive();
    }
    internal int ListenerPort {get{lock(_gate)return (_listener?.LocalEndpoint as IPEndPoint)?.Port??0;}}
    public object Status()
    {
        lock(_gate)return new { enabled=_enabled,lan=_lan,listening=_listener!=null,status=_status,pin=_identity.Pin,
            peers=_peers.Select(p=>new DesktopAxonPeerView(p.Port==Port?p.Host:p.Host+":"+p.Port,p.Pin,"Private LAN",false,0,"Saved"))
                .Concat(_public?.Peers()??[]).ToArray(),
            publicDiscovery=_public!=null,publicStatus=_public?.Status??(_publicError==""?"Public discovery off":"Public discovery unavailable: "+_publicError),
            publicReceiving=_public?.Receiving??false,
            receiving=_receiveJob is {IsCompleted:false},receiveStatus=_receiveStatus,receiveResult=_receiveResult };
    }
    public bool PublicDirectoryRelay=>_public?.DirectoryRelayEnabled??false;
    public void SetPublicDirectoryRelay(bool enabled)=>(_public??throw new InvalidOperationException("Public Axon unavailable.")).SetDirectoryRelay(enabled);
    public PublicFootprintView[] PublicFootprints()=>_public?.BinaryFootprints()??[];
    public string[] Invitations()
    {
        lock(_gate)return _listener==null?[]:(networkProfile==null?DesktopMeshNetwork.Hosts():new[]{networkProfile.ListenAddress.ToString()}).Select(h=>new MeshInvitation(h,_identity.Pin,_identity.Enrollment,(networkProfile==null?meshPort:ListenerPort)).Uri).ToArray();
    }
    public void Enable(bool enabled)
    {
        lock(_gate)
        {
            if(enabled&&!_lan)throw new InvalidOperationException("Desktop host is in local-only mode.");
            string path=Path.Combine(_directory,"serving.enabled");
            if(enabled)File.WriteAllText(path,"1");else File.Delete(path);
            _enabled=enabled;
            if(enabled)Start();else Stop();
            WakePresence();WakeLive();
        }
    }
    void Start()
    {
        if(_listener!=null||!_lan||!_enabled)return;
        var listener=new TcpListener(networkProfile?.ListenAddress??IPAddress.Any,networkProfile?.ListenPort??meshPort);
        try
        {
            listener.Start(8);
            var stop=CancellationTokenSource.CreateLinkedTokenSource(_lifetime.Token);
            _listener=listener;_serving=stop;_status="Listening";
            _accept=AcceptAsync(listener,stop.Token);
        }
        catch
        {
            listener.Stop();_status="Mesh port unavailable";
            // A failed Mesh bind must not prevent the translation host starting.
        }
    }
    void Stop()
    {
        _serving?.Cancel();_listener?.Stop();_listener=null;_status="Sharing off";
    }
    public void Bind(string invitation)
    {
        var peer=MeshInvitation.Parse(invitation);
        if(peer.Pin==_identity.Pin)throw new ArgumentException("Cannot bind this device to itself.");
        lock(_gate)
        {
            var updated=_peers.Where(p=>p.Pin!=peer.Pin).Append(peer).ToList();
            if(updated.Count>8)throw new ArgumentException("At most eight bound peers.");
            SavePeers(updated);_peers=updated;WakePresence();WakeLive();
        }
    }
    public void BlockPublic(string pin,bool blocked)
    {
        if(_public==null||!_public.Contains(pin))throw new ArgumentException("Unknown public Axon.");
        _public.SetBlocked(pin,blocked);
        if(blocked)lock(_gate){cognitiveEncounterGrants.Remove(pin);cognitiveRevoked.Add(pin);cognitivePairing?.Revoke(pin);}
    }
    public void Unbind(string pin)
    {
        lock(_gate)
        {
            var updated=_peers.Where(p=>p.Pin!=pin).ToList();
            SavePeers(updated);_peers=updated;
            RemoveAstroGrant(pin);RemovePresence(pin);RemoveComputeGrant(pin);WakeLive();
        }
    }
    void SavePeers(List<MeshInvitation> peers)
    {
        _identity.SaveProtected(Path.Combine(_directory,"peers.protected"),JsonSerializer.Serialize(peers));
        // Bulk wildcard subscription; credential material stays separate.
        string path=Path.Combine(_directory,"subscription.axon");
        string temp=path+".tmp";
        File.WriteAllText(temp,JsonSerializer.Serialize(new {type="roots.axon",version=1,
            peers=peers.Select(p=>p.Pin).Order(StringComparer.Ordinal),lanes="*",
            model="BALANCED",model_sha="57d1997790d1744fba5b40a7317df71ea5e2acee28c47e78f0cce39c0703f8cf",operation="Intelligence sample",scope="bulk"}));
        File.Move(temp,path,true);
    }
    void SaveGrant(MeshInvitation original,string grant)
    {
        if(!MeshGraphItem.IsHash(grant))throw new InvalidDataException("Invalid member grant.");
        lock(_gate)
        {
            // Concurrent presence and work sessions may redeem the same
            // invitation. An identical already-installed grant is success,
            // not a binding change; never overwrite a different route/grant.
            if(!_peers.Contains(original)){
                var current=_peers.FirstOrDefault(p=>p.Pin==original.Pin);
                if(current!=null&&current.Host==original.Host&&current.Port==original.Port&&DesktopMeshIdentity.Equal(current.Token,grant))return;
                throw new IOException("Axon binding changed.");
            }
            var updated=_peers.Select(p=>p==original?p with {Token=grant}:p).ToList();
            SavePeers(updated);_peers=updated;
        }
    }
    bool Bound(string pin) { lock(_gate)return _peers.Any(p=>p.Pin==pin); }
    static async Task<JsonObject> ReadAsync(Stream stream,CancellationToken ct)
    {
        byte[] header=new byte[4];await stream.ReadExactlyAsync(header,ct);
        int count=BinaryPrimitives.ReadInt32BigEndian(header);
        if(count is <2 or >FrameLimit)throw new InvalidDataException("Invalid Mesh frame.");
        byte[] bytes=new byte[count];await stream.ReadExactlyAsync(bytes,ct);
        return JsonNode.Parse(bytes,documentOptions:new JsonDocumentOptions{MaxDepth=32}) as JsonObject
            ??throw new InvalidDataException("Invalid Mesh message.");
    }
    static async Task WriteAsync(Stream stream,JsonObject value,CancellationToken ct)
    {
        byte[] bytes=JsonSerializer.SerializeToUtf8Bytes(value,WireOptions);
        if(bytes.Length>FrameLimit)throw new InvalidDataException("Mesh frame too large.");
        byte[] header=new byte[4];BinaryPrimitives.WriteInt32BigEndian(header,bytes.Length);
        await stream.WriteAsync(header,ct);await stream.WriteAsync(bytes,ct);await stream.FlushAsync(ct);
    }
    static JsonObject Message(string? op=null)=>op==null?new(){["version"]=1}:new(){["version"]=1,["op"]=op};
    static string S(JsonObject o,string key)=>o[key]?.GetValue<string>()??"";
    static int N(JsonObject o,string key)=>o[key]?.GetValue<int>()??0;
    static bool B(JsonObject o,string key)=>o[key]?.GetValue<bool>()??false;
    static JsonNode Wire(MeshGraphItem item)=>JsonSerializer.SerializeToNode(item.Wire(),WireOptions)!;
    static JsonObject Error(string error)=>new(){["version"]=1,["error"]=error};
    static void Check(JsonObject response)
    {
        if(N(response,"version")!=1||response.ContainsKey("error"))throw new IOException("Mesh protocol or peer request failed.");
    }
    static CancellationTokenSource Deadline(CancellationToken ct,int ms=15000)
    {
        var deadline=CancellationTokenSource.CreateLinkedTokenSource(ct);deadline.CancelAfter(ms);return deadline;
    }
    readonly ConcurrentDictionary<int,Task> _handlers=new();
    int _serial;
    async Task AcceptAsync(TcpListener listener,CancellationToken ct)
    {
        try
        {
            while(!ct.IsCancellationRequested)
            {
                var client=await listener.AcceptTcpClientAsync(ct);
                if(_handlers.Count>=8||client.Client.RemoteEndPoint is not IPEndPoint remote||
                    client.Client.LocalEndPoint is not IPEndPoint local||!RouteAllowed(remote.Address,local.Address))
                {client.Dispose();continue;}
                int id=Interlocked.Increment(ref _serial);
                Task job=ServeAsync(client,ct);_handlers[id]=job;
                _=job.ContinueWith(_=>_handlers.TryRemove(id,out var ignored),CancellationToken.None,TaskContinuationOptions.ExecuteSynchronously,TaskScheduler.Default);
            }
        }
        catch(OperationCanceledException){}
        catch(ObjectDisposedException){}
        catch(SocketException){}
        finally
        {
            lock(_gate)if(ReferenceEquals(_listener,listener)){_listener=null;_status=_enabled?"Listener interrupted":"Sharing off";}
        }
    }
    async Task ServeAsync(TcpClient client,CancellationToken ct)
    {
        using(client)
        using(var tls=new SslStream(client.GetStream(),false))
        {
            try
            {
                JsonObject request;string member,grant,nonce;byte[] memberCertificate;bool enroll,persistent;
                using(var initial=Deadline(ct,8000))
                {
                    await tls.AuthenticateAsServerAsync(new SslServerAuthenticationOptions{
                        ServerCertificate=_identity.Certificate,EnabledSslProtocols=SslProtocols.Tls12|SslProtocols.Tls13,
                        ClientCertificateRequired=false},initial.Token);
                    request=await ReadAsync(tls,initial.Token);
                    if(N(request,"version")!=1){await WriteAsync(tls,Error("unsupported_version"),initial.Token);return;}
                    member=S(request,"member");
                    if(!MeshGraphItem.IsHash(member)){await WriteAsync(tls,Error("member_required"),initial.Token);return;}
                    grant=_identity.Grant(member);
                    enroll=DesktopMeshIdentity.Equal(_identity.Enrollment,S(request,"token"));
                    if(!enroll&&!DesktopMeshIdentity.Equal(grant,S(request,"token")))
                    {await WriteAsync(tls,Error("unauthorized"),initial.Token);return;}
                    nonce=DesktopMeshIdentity.Nonce();
                    var challenge=Message("member_challenge");challenge["nonce"]=nonce;await WriteAsync(tls,challenge,initial.Token);
                    var proof=await ReadAsync(tls,initial.Token);
                    if(N(proof,"version")!=1||S(proof,"op")!="member_proof"||!DesktopMeshIdentity.Verify(S(proof,"certificate"),S(proof,"proof"),_identity.Pin,member,nonce))
                    {await WriteAsync(tls,Error("member_proof_failed"),initial.Token);return;}
                    memberCertificate=Convert.FromBase64String(S(proof,"certificate"));
                    persistent=B(request,"session");
                }
                bool first=true;
                while(!ct.IsCancellationRequested)
                {
                    if(client.Client.RemoteEndPoint is not IPEndPoint remote||client.Client.LocalEndPoint is not IPEndPoint local||
                        !RouteAllowed(remote.Address,local.Address))return;
                    using(var work=Deadline(ct,S(request,"op")=="lotus.translate.v1"?35_000:15_000))
                    {
                        byte[]? binary=null;
                        string op=S(request,"op");
                        if(first&&op=="mesh.presence.v1")
                        {
                            if(!persistent||!PrivateAllowed(member)){await WriteAsync(tls,Error("presence_not_granted"),work.Token);return;}
                            var ready=Message(op);ready["session"]=true;ready["binary_presence_v1"]=true;
                            if(enroll)ready["member_token"]=grant;
                            await WriteAsync(tls,ready,work.Token);
                            await ServePresenceAsync(tls,member,nonce,memberCertificate,remote.Address,work.Token);return;
                        }
                        if(first&&op==ExpressionComposeOp){
                            await AcceptExpressionAsync(tls,member,grant,enroll,request,work.Token);return;
                        }
                        if(first&&(op is CognitiveOpenOp or CognitiveInstructionOp or CognitiveCreateOp or CognitiveCatalogOp or CognitiveJoinOp or CognitiveDecideOp or EmotionOp||IsDevelopmentControl(op)||op.StartsWith("lotus.cognitive.room.",StringComparison.Ordinal))){
                            await AcceptCognitiveControlAsync(tls,member,grant,enroll,request,work.Token);return;
                        }
                        if(first&&op==CognitiveWorkerPrepareOp){
                            await AcceptCognitiveWorkerPrepareAsync(tls,member,grant,enroll,request,work.Token);return;
                        }
                        if(first&&op==CognitiveWorkerOp){
                            await AcceptCognitiveWorkerAsync(tls,member,grant,enroll,request,work.Token,ct);return;
                        }
                        if(first&&op==PoeticOp){
                            await AcceptPoeticAsync(tls,member,grant,enroll,request,work.Token,ct);return;
                        }
                        if(first&&op=="lotus.stream.v1"){
                            var access=ComputeAccess(member);
                            if(!persistent||access==null||!TryOpenIncomingLive(member)){
                                await WriteAsync(tls,Error("stream_not_granted"),work.Token);return;
                            }
                            try{
                                var ready=Message(op);ready["session"]=true;ready["binary_stream_v1"]=true;
                                if(enroll)ready["member_token"]=grant;
                                await WriteAsync(tls,ready,work.Token);
                                await ServeLiveMuxAsync(tls,member,nonce,memberCertificate,access.Value.Runtime,access.Value.Epoch,ct);
                            }finally{lock(_gate)incomingLive.Remove(member);}
                            return;
                        }
                        if(first&&op is "lotus.compute.offer.v1" or "lotus.translate.v1")
                        {
                            var access=ComputeAccess(member);
                            if(!persistent||access==null){await WriteAsync(tls,Error("compute_not_granted"),work.Token);return;}
                            var ready=Message(op);ready["session"]=true;ready["binary_compute_v1"]=true;
                            if(enroll)ready["member_token"]=grant;
                            await WriteAsync(tls,ready,work.Token);
                            if(op=="lotus.compute.offer.v1")await ServeComputeOfferAsync(tls,member,nonce,access.Value.Runtime,access.Value.Epoch,work.Token);
                            else await ServeComputeAsync(tls,member,nonce,memberCertificate,access.Value.Runtime,access.Value.Epoch,work.Token);
                            return;
                        }
                        var response=op=="lotus.astro.status"?RespondAstro(request,member,out binary):
                            op=="inventory"&&B(request,"binary_inventory_v1")?RespondBinaryInventory(request,out binary):Respond(request);
                        if(first&&enroll&&!response.ContainsKey("error"))response["member_token"]=grant;
                        if(first&&persistent&&!response.ContainsKey("error"))response["session"]=true;
                        await WriteAsync(tls,response,work.Token);
                        if(binary!=null)await WriteBinaryAsync(tls,binary,work.Token);
                        if(!persistent||response.ContainsKey("error"))return;
                    }
                    first=false;
                    using var idle=Deadline(ct,45000);
                    request=await ReadAsync(tls,idle.Token);
                }
            }
            catch(Exception e) when(e is IOException or SocketException or AuthenticationException or OperationCanceledException or InvalidOperationException or JsonException or ArgumentException or InvalidDataException or System.Security.Cryptography.CryptographicException or HttpRequestException or OverflowException)
            { /* Never log peer content or tokens. The next request can reconnect. */ }
        }
    }
    JsonObject Respond(JsonObject request)
    {
        if(N(request,"version")!=1)return Error("unsupported_version");
        if(!B(request,"graph"))return Error("unsupported_operation");
        var catalog=_tree.Catalog();var response=Message();
        string op=S(request,"op");
        if(op=="inventory")
        {
            string after=S(request,"after");if(after!=""&&!MeshGraphItem.IsHash(after))return Error("invalid_request");
            var selected=catalog.Values.Where(i=>string.CompareOrdinal(i.Id,after)>0).Take(PageSize+1).ToArray();
            var items=new JsonArray();
            foreach(var item in selected.Take(PageSize))items.Add(new JsonObject{["id"]=item.Id,["language"]=item.Language,["topic"]=item.Topic,["demand"]=_demand.GetValueOrDefault(item.Id)});
            response["items"]=items;response["graph"]=true;response["total"]=catalog.Count;
            response["next"]=selected.Length>PageSize?selected[PageSize-1].Id:"";
        }
        else if(op=="want")
        {
            if(!catalog.TryGetValue(S(request,"id"),out var item))return Error("unavailable");
            response["item"]=Wire(item);Demand(item.Id);
        }
        else if(op=="want_batch")
        {
            if(request["ids"] is not JsonArray ids||ids.Count is <1 or >BatchSize)return Error("invalid_request");
            var wanted=ids.Select(n=>n?.GetValue<string>()??"").ToArray();
            if(wanted.Any(id=>!MeshGraphItem.IsHash(id))||wanted.Distinct(StringComparer.Ordinal).Count()!=wanted.Length)return Error("invalid_request");
            var items=new JsonArray();int processed=0,bytes=0;
            foreach(string id in wanted)
            {
                if(catalog.TryGetValue(id,out var item))
                {
                    if(!Append(items,item,ref bytes))break;
                    Demand(id);
                }
                processed++;
            }
            if(processed==0)return Error("invalid_request");
            response["items"]=items;response["processed"]=processed;
        }
        else if(op=="need")
        {
            string id=S(request,"request_id"),topic=S(request,"topic"),language=S(request,"language");int limit=N(request,"limit");
            if(!Guid.TryParseExact(id,"D",out _)||!MeshGraphItem.ValidTopic(topic)||!System.Text.RegularExpressions.Regex.IsMatch(language,"^[a-z]{2,3}$")||limit is <1 or >3)
                return Error("invalid_request");
            var items=new JsonArray();int bytes=0;
            foreach(var item in catalog.Values.Where(i=>i.Matches(topic)).OrderBy(i=>i.Language==language?0:1)
                .ThenBy(i=>i.RetrievalRank).ThenByDescending(i=>_demand.GetValueOrDefault(i.Id)).ThenBy(i=>i.Id,StringComparer.Ordinal).Take(limit))
                if(!Append(items,item,ref bytes))break;
            response["op"]="deliver";response["request_id"]=id;response["items"]=items;
        }
        else return Error("unsupported_operation");
        return response;
    }
    static bool Append(JsonArray items,MeshGraphItem item,ref int bytes)
    {
        var value=Wire(item);int length=JsonSerializer.SerializeToUtf8Bytes(value,WireOptions).Length+1;
        if(bytes+length>FrameLimit-4096)return false;
        items.Add(value);bytes+=length;return true;
    }
    void Demand(string id)
    {
        if(_demand.Count>=4096)_demand.Clear();
        _demand.AddOrUpdate(id,1,(_,v)=>Math.Min(1000,v+1));
    }

    sealed class Session(TcpClient client,SslStream tls,string challenge) : IDisposable
    {
        public SslStream Tls=>tls;
        public string Challenge=>challenge;
        public IPAddress RemoteAddress=>((IPEndPoint)client.Client.RemoteEndPoint!).Address;
        public void Dispose(){tls.Dispose();client.Dispose();}
    }
    async Task<(Session,JsonObject)> ConnectAsync(MeshInvitation peer,JsonObject request,CancellationToken ct)
    {
        var endpoint=networkProfile?.Resolve(peer)??new IPEndPoint(IPAddress.Parse(peer.Host),peer.Port);
        var ip=endpoint.Address;
        if(!_lan||!Bound(peer.Pin)||!RouteAllowed(ip,null))throw new IOException("Peer is not bound on the local subnet.");
        var client=new TcpClient(AddressFamily.InterNetwork);
        SslStream? tls=null;
        try
        {
            using var deadline=Deadline(ct);
            await client.ConnectAsync(endpoint,deadline.Token);
            tls=new SslStream(client.GetStream(),false,(_,cert,_,_)=>{
                if(cert==null)return false;
                using var received=X509CertificateLoader.LoadCertificate(cert.GetRawCertData());
                return DesktopMeshIdentity.Current(received)&&DesktopMeshIdentity.Equal(peer.Pin,DesktopMeshIdentity.Fingerprint(received));
            });
            await tls.AuthenticateAsClientAsync(new SslClientAuthenticationOptions{
                TargetHost=peer.Host,EnabledSslProtocols=SslProtocols.Tls12|SslProtocols.Tls13},deadline.Token);
            request["token"]=peer.Token;request["member"]=_identity.Pin;request["session"]=true;
            await WriteAsync(tls,request,deadline.Token);
            var challenge=await ReadAsync(tls,deadline.Token);Check(challenge);
            if(S(challenge,"op")!="member_challenge")throw new IOException("Peer member proof is required.");
            string nonce=S(challenge,"nonce");
            var proof=Message("member_proof");proof["certificate"]=Convert.ToBase64String(_identity.Certificate.RawData);
            proof["proof"]=_identity.Proof(peer.Pin,nonce);await WriteAsync(tls,proof,deadline.Token);
            var answer=await ReadAsync(tls,deadline.Token);Check(answer);
            if(!B(answer,"session"))throw new IOException("Peer does not support persistent Mesh sessions.");
            if(answer.ContainsKey("member_token"))SaveGrant(peer,S(answer,"member_token"));
            return(new Session(client,tls,nonce),answer);
        }
        catch{tls?.Dispose();client.Dispose();throw;}
    }
    MeshInvitation Current(string pin)
    {
        lock(_gate)return _peers.FirstOrDefault(p=>p.Pin==pin)??throw new IOException("Axon binding removed.");
    }
    async Task<(JsonObject Header,KnowledgeInventory? Binary)> ExchangeAsync(string pin,Dictionary<string,Session> sessions,JsonObject request,CancellationToken ct)
    {
        request["graph"]=true;var peer=Current(pin);
        if(!_lan||!RouteAllowed(IPAddress.Parse(peer.Host),null))throw new IOException("Peer no longer on local subnet.");
        if(sessions.TryGetValue(pin,out var session))
        {
            try
            {
                using var deadline=Deadline(ct);
                await WriteAsync(session.Tls,request,deadline.Token);
                var reply=await ReadAsync(session.Tls,deadline.Token);Check(reply);
                var payload=await ReadInventoryPayloadAsync(session,request,reply,deadline.Token);
                if(Current(pin).Host!=peer.Host)throw new IOException("Axon binding changed.");
                return (reply,payload);
            }
            catch(Exception e) when(!ct.IsCancellationRequested&&(e is IOException or SocketException or OperationCanceledException or AuthenticationException))
            {sessions.Remove(pin);session.Dispose();}
        }
        var connected=await OpenAxonAsync(pin,AxonCapability.Knowledge,request,ct);
        try
        {
            using var deadline=Deadline(ct);
            var payload=await ReadInventoryPayloadAsync(connected.Item1,request,connected.Item2,deadline.Token);
            if(Current(pin).Host!=peer.Host)throw new IOException("Axon binding changed.");
            sessions[pin]=connected.Item1;
            return (connected.Item2,payload);
        }
        catch{connected.Item1.Dispose();throw;}
    }
    public async Task<MeshReceiveResult> ReceiveAsync(CancellationToken cancellationToken)
    {
        if(!_lan)throw new InvalidOperationException("Desktop host is in local-only mode.");
        if(!await _receive.WaitAsync(0,cancellationToken))throw new InvalidOperationException("Receive already in progress.");
        var sessions=new Dictionary<string,Session>(StringComparer.Ordinal);
        try
        {
            using var lifetime=CancellationTokenSource.CreateLinkedTokenSource(cancellationToken,_lifetime.Token);
            var ct=lifetime.Token;
            string[] pins;lock(_gate)pins=_peers.Select(p=>p.Pin).ToArray();
            var known=_tree.Catalog().Keys.ToHashSet(StringComparer.Ordinal);
            var offers=new Dictionary<string,List<string>>(StringComparer.Ordinal);
            var demand=new Dictionary<string,int>(StringComparer.Ordinal);
            var topics=new Dictionary<string,string>(StringComparer.Ordinal);
            int peers=0,failed=0;ulong inserted=0;
            foreach(string pin in pins)
            {
                try
                {
                    string after="";
                    do
                    {
                        ct.ThrowIfCancellationRequested();
                        var request=Message("inventory");request["after"]=after;request["binary_inventory_v1"]=true;
                        var (reply,payload)=await ExchangeAsync(pin,sessions,request,ct);
                        if(!B(reply,"graph"))throw new InvalidDataException("Invalid inventory.");
                        string last=after;
                        void Offer(string id,string topic,int requested)
                        {
                            if(!offers.TryGetValue(id,out var sources))offers[id]=sources=[];
                            if(!sources.Contains(pin))sources.Add(pin);
                            demand[id]=Math.Max(demand.GetValueOrDefault(id),Math.Clamp(requested,0,1000));
                            topics[id]=topic;
                        }
                        if(payload!=null)
                        {
                            var page=payload;
                            for(int i=0;i<page.Count;i++)
                            {
                                string id=Convert.ToHexString(page.Id(i)).ToLowerInvariant();
                                if(string.CompareOrdinal(id,last)<=0)throw new InvalidDataException("Invalid binary cursor.");
                                last=id;
                                if(!known.Contains(id))Offer(id,page.Topic(i),page.Demand(i));
                            }
                            after=page.More?last:"";
                        }
                        else
                        {
                            // Old Android/desktop peers can ignore the offered format.
                            if(reply["items"] is not JsonArray rows||rows.Count>PageSize||N(reply,"total")<rows.Count)
                                throw new InvalidDataException("Invalid inventory.");
                            foreach(var node in rows)
                            {
                                if(node is not JsonObject row)throw new InvalidDataException("Invalid inventory row.");
                                string id=S(row,"id"),topic=S(row,"topic"),language=S(row,"language");
                                if(!MeshGraphItem.IsHash(id)||string.CompareOrdinal(id,last)<=0||topic.Length is <1 or >120||
                                    !System.Text.RegularExpressions.Regex.IsMatch(language,"^[a-z]{2,3}$"))
                                    throw new InvalidDataException("Invalid inventory.");
                                last=id;
                                if(!known.Contains(id))Offer(id,topic,N(row,"demand"));
                            }
                            string next=S(reply,"next");
                            if(next!=""&&(next!=last||next==after))throw new InvalidDataException("Invalid inventory cursor.");
                            after=next;
                        }
                    }while(after!="");
                    peers++;
                }
                catch(Exception) when(!ct.IsCancellationRequested){failed++;}
            }
            if(peers==0&&pins.Length>0)throw new IOException("No bound peer inventory reachable.");
            var branches=_tree.Branches();
            var ordered=offers.Keys.OrderByDescending(id=>branches.Count(b=>topics[id].Contains(b.Term,StringComparison.OrdinalIgnoreCase)))
                .ThenBy(id=>offers[id].Count).ThenByDescending(id=>demand[id]).ThenBy(id=>id,StringComparer.Ordinal).ToArray();
            var pending=new HashSet<string>(ordered,StringComparer.Ordinal);
            foreach(string id in ordered)
            {
                ct.ThrowIfCancellationRequested();
                if(!pending.Contains(id))continue;
                foreach(string pin in offers[id])
                {
                    if(!pending.Contains(id))break;
                    try
                    {
                        var batch=ordered.Where(x=>pending.Contains(x)&&offers[x].Contains(pin)).Take(BatchSize).ToArray();
                        var request=Message("want_batch");request["ids"]=new JsonArray(batch.Select(x=>(JsonNode?)JsonValue.Create(x)).ToArray());
                        var (reply,_)=await ExchangeAsync(pin,sessions,request,ct);
                        int processed=N(reply,"processed");
                        if(processed<1||processed>batch.Length||reply["items"] is not JsonArray rows||rows.Count>processed)
                            throw new InvalidDataException("Invalid batch.");
                        var permitted=batch.Take(processed).ToHashSet(StringComparer.Ordinal);
                        var items=new List<MeshGraphItem>();
                        foreach(var row in rows)
                        {
                            using var doc=JsonDocument.Parse(row!.ToJsonString(WireOptions));
                            var item=MeshGraphItem.Parse(doc.RootElement);
                            if(!permitted.Remove(item.Id))throw new InvalidDataException("Unexpected or duplicate graph item.");
                            items.Add(item);
                        }
                        ct.ThrowIfCancellationRequested();if(!Bound(pin))throw new IOException("Axon binding removed.");
                        inserted+=_tree.Import(items);
                        foreach(var item in items)pending.Remove(item.Id);
                    }
                    catch(Exception) when(!ct.IsCancellationRequested){failed++;}
                }
            }
            return new MeshReceiveResult(peers,inserted,pending.Count,failed);
        }
        finally{foreach(var session in sessions.Values)session.Dispose();_receive.Release();}
    }
    public async ValueTask DisposeAsync()
    {
        StopPresence();_lifetime.Cancel();lock(_gate)Stop();
        await DrainCognitiveAsync();
        await DrainMappedWorkerPreparationAsync();
        await StopResidentCognitiveAsync();
        await DisposeBrainResidencyAsync();
        await DrainDevelopmentJobAsync();
        await DrainPoeticAsync();
        if(presenceWorker!=null)await presenceWorker;
        WakeLive();if(liveWorker!=null)await liveWorker;
        liveWake.Dispose();
        presenceWake.Dispose();
        if(_public!=null)await _public.DisposeAsync();
        if(_accept!=null)try{await _accept;}catch{}
        await Task.WhenAll(_handlers.Values.ToArray());
        if(_receiveJob!=null)await _receiveJob;
        await _receive.WaitAsync();
        await astroProbe.WaitAsync();
        await batchGate.WaitAsync();batchGate.Dispose();
        await offerBrowse.WaitAsync();offerBrowse.Dispose();
        contributionLedger?.Dispose();
        _identity.Dispose();_serving?.Dispose();_lifetime.Dispose();_receive.Dispose();astroProbe.Dispose();
    }
}
