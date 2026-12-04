using System.Net;
using System.Net.Sockets;
using System.Net.Security;
using System.Security.Authentication;
using System.Security.Cryptography;
using System.Security.Cryptography.X509Certificates;
using System.Text.Json.Nodes;

namespace Wds.Roots.Host;

// Transport-level return route for the same authenticated Axon service.
// The desktop may reach the phone even when its own inbound LAN port is
// blocked. A poll carries bounded scoped control requests, not raw compute.
internal sealed partial class DesktopPublicAxonService
{
    const string ReversePoll="axon.control.poll.v1",ReverseResults="axon.control.results.v1";
    Func<string,string,JsonObject,JsonObject>? controlHandler;
    Task? reverseControlWorker;
    int reverseOffset;
    async Task ReverseControlLoopAsync(CancellationToken ct)
    {
        try{
            while(!ct.IsCancellationRequested){
                Peer[] peers;
                lock(_gate)peers=_peers.Values.Where(p=>!p.Blocked&&!string.IsNullOrWhiteSpace(p.Host))
                    .OrderBy(p=>p.Id,StringComparer.Ordinal).ToArray();
                if(peers.Length!=0){
                    var count=Math.Min(12,peers.Length);
                    var batch=Enumerable.Range(0,count).Select(i=>peers[(reverseOffset+i)%peers.Length]).ToArray();
                    reverseOffset=(reverseOffset+count)%peers.Length;
                    await Parallel.ForEachAsync(batch,new ParallelOptions{MaxDegreeOfParallelism=4,CancellationToken=ct},
                        async (p,token)=>{try{await PollBoundPeerAsync(p,token);}catch(Exception) when(!token.IsCancellationRequested){}});
                }
                await Task.Delay(TimeSpan.FromSeconds(8),ct);
            }
        }catch(OperationCanceledException) when(ct.IsCancellationRequested){}
    }
    async Task PollBoundPeerAsync(Peer peer,CancellationToken token)
    {
        if(!IPAddress.TryParse(peer.Host,out var address)||!LocalCognitiveRoute(address))return;
        await PollBoundAxonAsync(peer.Id,new IPEndPoint(address,DesktopAxonDiscovery.Port),token);
    }
    internal async Task PollBoundAxonAsync(string peer,IPEndPoint endpoint,CancellationToken token,MeshNetworkProfile? fixture=null)
    {
        if(!IsBound(peer)||!(fixture?.Allow(endpoint.Address,null)??(endpoint.Port==DesktopAxonDiscovery.Port&&LocalCognitiveRoute(endpoint.Address))))
            throw new IOException("Bound Axon return route unavailable.");
        var address=endpoint.Address;
        using var deadline=CancellationTokenSource.CreateLinkedTokenSource(token);
        deadline.CancelAfter(TimeSpan.FromSeconds(10));var ct=deadline.Token;
        using var client=new TcpClient(AddressFamily.InterNetwork);
        await client.ConnectAsync(address,endpoint.Port,ct);client.NoDelay=true;
        using var tls=new SslStream(client.GetStream(),false,(_,certificate,_,_)=>{
            if(certificate==null)return false;
            using var cert=X509CertificateLoader.LoadCertificate(certificate.GetRawCertData());
            using var ec=cert.GetECDsaPublicKey();
            return ec!=null&&cert.NotBefore.ToUniversalTime()<=DateTime.UtcNow&&cert.NotAfter.ToUniversalTime()>DateTime.UtcNow;
        });
        await tls.AuthenticateAsClientAsync(new SslClientAuthenticationOptions{
            TargetHost=address.ToString(),EnabledSslProtocols=SslProtocols.Tls12|SslProtocols.Tls13,
            CertificateRevocationCheckMode=X509RevocationMode.NoCheck},ct);
        using var key=Key();
        using var channel=await DesktopRepChannel.OpenOverTlsAsync(tls,key,true,peer,ct);
        await PollControlAsync(channel,ct);
        ObserveControlRoute(peer,address);
    }
    internal async Task PollControlAsync(DesktopRepChannel channel,CancellationToken ct)
    {
        if(!IsBound(channel.PeerId))throw new IOException("Axon binding withdrawn.");
        var handle=Volatile.Read(ref controlHandler)??throw new IOException("Axon control not ready.");
        string nonce=Convert.ToHexString(RandomNumberGenerator.GetBytes(16)).ToLowerInvariant();
        await channel.SendAsync(new JsonObject{["version"]=1,["op"]=ReversePoll,["nonce"]=nonce},ct);
        var reply=await channel.ReadAsync(ct);
        if(S(reply,"op")!=ReversePoll||reply["version"]?.GetValue<int>()!=1||S(reply,"nonce")!=nonce||
            reply["requests"] is not JsonArray requests||requests.Count>4)
            throw new InvalidDataException("Invalid Axon control poll response.");
        var ids=new HashSet<Guid>();var results=new JsonArray();
        foreach(var row in requests){
            ct.ThrowIfCancellationRequested();
            if(row is not JsonObject item||!Guid.TryParseExact(S(item,"id"),"D",out var id)||id==Guid.Empty||!ids.Add(id)||
                item["request"] is not JsonObject request)throw new InvalidDataException("Invalid Axon control request.");
            // Only the existing cognitive dispatcher may fulfill this scope.
            // Presence is established by the authenticated poll itself.
            var response=IsBound(channel.PeerId)&&(S(request,"op").StartsWith("lotus.cognitive.",StringComparison.Ordinal)||
                S(request,"op")=="lotus.expression.compose.v1")?
                handle(channel.PeerId,channel.ChannelBinding,request):
                new JsonObject{["version"]=1,["error"]="unsupported_operation"};
            if(!IsBound(channel.PeerId))throw new IOException("Axon binding withdrawn.");
            results.Add(new JsonObject{["id"]=id.ToString("D"),["response"]=response});
        }
        await channel.SendAsync(new JsonObject{["version"]=1,["op"]=ReverseResults,["nonce"]=nonce,["results"]=results},ct);
    }
}
