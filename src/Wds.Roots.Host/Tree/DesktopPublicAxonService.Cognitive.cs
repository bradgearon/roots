// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Collections.Concurrent;
using System.Net;
using System.Net.Sockets;
using System.Net.Security;
using System.Security.Authentication;
using System.Security.Cryptography.X509Certificates;
using System.Text;
using System.Text.Json.Nodes;

namespace Wds.Roots.Host;

// Cognitive control is a separate operation class on the existing REP/2
// encounter identity and TLS channel. It does not export private Mesh
// invitations, authorize translation, or put private Lotus data in the Tree.
internal sealed partial class DesktopPublicAxonService
{
    const string CognitiveDiscoveryPrefix="ROOTS-LOTUS/1 ";
    TcpListener? cognitiveListener;
    UdpClient? cognitiveDiscovery;
    Task? cognitiveAccept,cognitiveAdvertise;
    readonly ConcurrentDictionary<long,Task> cognitiveConnections=new();
    readonly SemaphoreSlim cognitiveAdmission=new(8,8);
    long cognitiveConnectionId;
    internal string Identity=>_id;
    internal int CognitivePort=>(cognitiveListener?.LocalEndpoint as IPEndPoint)?.Port??0;
    internal bool IsBound(string id){lock(_gate)return _peers.TryGetValue(id,out var peer)&&!peer.Blocked;}
    internal void StartCognitiveControl(X509Certificate2 certificate,Func<string,string,JsonObject,JsonObject> handle,MeshNetworkProfile? networkProfile=null)
    {
        try{
            var tcp=new TcpListener(networkProfile?.ListenAddress??IPAddress.Any,networkProfile?.ListenPort??DesktopAxonDiscovery.Port);
            tcp.Start(8);cognitiveListener=tcp;
            cognitiveAccept=AcceptCognitiveAsync(tcp,certificate,handle,_lifetime.Token,networkProfile);
            if(networkProfile==null){
                try{
                    var udp=new UdpClient(AddressFamily.InterNetwork);cognitiveDiscovery=udp;
                    udp.Client.Bind(new IPEndPoint(IPAddress.Any,DesktopAxonDiscovery.Port));
                    cognitiveAdvertise=AdvertiseCognitiveAsync(udp,_lifetime.Token);
                }catch(SocketException){cognitiveDiscovery?.Dispose();cognitiveDiscovery=null;Console.Error.WriteLine("Encounter Lotus broadcast discovery unavailable; authenticated direct route hints still work.");}
            }
            Console.WriteLine("ROOTS LOTUS: authenticated Encounter control on TCP "+CognitivePort);
        }catch(Exception e){
            cognitiveListener?.Stop();cognitiveDiscovery?.Dispose();
            cognitiveListener=null;cognitiveDiscovery=null;
            Console.Error.WriteLine("Encounter Lotus listener unavailable: "+e.GetType().Name);
        }
    }
    static bool LocalCognitiveRoute(IPAddress remote,IPAddress? local=null)=>
        DesktopAxonDiscovery.Private(remote)&&DesktopMeshNetwork.SameSubnet(remote,local);
    async Task AdvertiseCognitiveAsync(UdpClient udp,CancellationToken ct)
    {
        long last=0;
        try{
            while(!ct.IsCancellationRequested){
                var query=await udp.ReceiveAsync(ct);
                if(query.Buffer.Length>160||!LocalCognitiveRoute(query.RemoteEndPoint.Address))continue;
                var s=Encoding.ASCII.GetString(query.Buffer);
                if(!s.StartsWith(CognitiveDiscoveryPrefix,StringComparison.Ordinal))continue;
                var fields=s[CognitiveDiscoveryPrefix.Length..].Split(' ');
                if(fields.Length!=2||fields[0].Length!=32||!fields[0].All(c=>c is >= '0' and <= '9' or >= 'a' and <= 'f')||fields[1]!=_id)continue;
                long now=Environment.TickCount64;if(now-last<50)continue;last=now;
                var reply=Encoding.ASCII.GetBytes(CognitiveDiscoveryPrefix+fields[0]+" "+_id+" "+DesktopAxonDiscovery.Port);
                await udp.SendAsync(reply,query.RemoteEndPoint,ct);
            }
        }catch(Exception e) when(e is OperationCanceledException or ObjectDisposedException or SocketException){}
    }
    async Task AcceptCognitiveAsync(TcpListener tcp,X509Certificate2 certificate,Func<string,string,JsonObject,JsonObject> handle,CancellationToken ct,MeshNetworkProfile? networkProfile)
    {
        try{
            while(!ct.IsCancellationRequested){
                var client=await tcp.AcceptTcpClientAsync(ct);
                if(client.Client.RemoteEndPoint is not IPEndPoint remote||client.Client.LocalEndPoint is not IPEndPoint local||
                    !(networkProfile?.Allow(remote.Address,local.Address)??LocalCognitiveRoute(remote.Address,local.Address))||!cognitiveAdmission.Wait(0)){client.Dispose();continue;}
                long id=Interlocked.Increment(ref cognitiveConnectionId);
                var task=ServeCognitiveAsync(client,certificate,handle,ct);
                cognitiveConnections[id]=task;
                _=task.ContinueWith(_=>{cognitiveConnections.TryRemove(id,out var ignored);cognitiveAdmission.Release();},
                    CancellationToken.None,TaskContinuationOptions.ExecuteSynchronously,TaskScheduler.Default);
            }
        }catch(Exception e) when(e is OperationCanceledException or ObjectDisposedException or SocketException){}
    }
    async Task ServeCognitiveAsync(TcpClient client,X509Certificate2 certificate,Func<string,string,JsonObject,JsonObject> handle,CancellationToken stop)
    {
        using(client)
        using(var tls=new SslStream(client.GetStream(),false))
        using(var deadline=CancellationTokenSource.CreateLinkedTokenSource(stop))
        {
            deadline.CancelAfter(TimeSpan.FromSeconds(12));var ct=deadline.Token;
            try{
                await tls.AuthenticateAsServerAsync(new SslServerAuthenticationOptions{
                    ServerCertificate=certificate,EnabledSslProtocols=SslProtocols.Tls12|SslProtocols.Tls13,
                    ClientCertificateRequired=false},ct);
                using var key=Key();
                using var channel=await DesktopRepChannel.OpenOverTlsAsync(tls,key,false,"",ct);
                var request=await channel.ReadAsync(ct);
                var response=IsBound(channel.PeerId)?handle(channel.PeerId,channel.ChannelBinding,request):
                    new JsonObject{["version"]=1,["error"]="lotus_encounter_binding_required"};
                if(!IsBound(channel.PeerId))response=new JsonObject{["version"]=1,["error"]="lotus_encounter_binding_required"};
                await channel.SendAsync(response,ct);
            }catch(Exception e) when(e is not OutOfMemoryException){
                // Never log objective, instruction text or private credentials.
                Console.Error.WriteLine("Encounter Lotus request ended: "+e.GetType().Name);
            }
        }
    }
    async Task StopCognitiveControlAsync()
    {
        cognitiveListener?.Stop();cognitiveDiscovery?.Dispose();
        if(cognitiveAccept!=null)await cognitiveAccept;
        if(cognitiveAdvertise!=null)await cognitiveAdvertise;
        await Task.WhenAll(cognitiveConnections.Values.ToArray());
    }
}
