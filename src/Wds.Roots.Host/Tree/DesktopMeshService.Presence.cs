// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Net;
using System.Net.Security;
using System.Net.NetworkInformation;
using System.Security.Cryptography;
using System.Security.Cryptography.X509Certificates;
using System.Text.Json.Nodes;
using Wds.Roots.Api.Binary;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

internal sealed partial class DesktopMeshService
{
    readonly Guid presenceEpoch=Guid.NewGuid();
    byte[] routeGeneration=RandomNumberGenerator.GetBytes(32);
    long presenceSequence;
    readonly SemaphoreSlim presenceWake=new(0,1);
    readonly Dictionary<string,(MeshPresence Value,byte[] Frame)> presence=new(StringComparer.Ordinal);
    readonly Dictionary<string,HashSet<Guid>> retiredPresenceEpochs=new(StringComparer.Ordinal);
    Task? presenceWorker;
    bool addressWatcher,availabilityWatcher;

    void StartPresence()
    {
        if(!_lan)return;
        try{NetworkChange.NetworkAddressChanged+=OnMeshAddressChanged;addressWatcher=true;}catch(PlatformNotSupportedException){}catch(NetworkInformationException){}
        try{NetworkChange.NetworkAvailabilityChanged+=OnMeshAvailabilityChanged;availabilityWatcher=true;}catch(PlatformNotSupportedException){}catch(NetworkInformationException){}
        presenceWorker=Task.Run(PresenceLoopAsync);
    }
    void OnMeshAddressChanged(object? sender,EventArgs e)=>NetworkMoved();
    void OnMeshAvailabilityChanged(object? sender,NetworkAvailabilityEventArgs e)=>NetworkMoved();
    internal void NetworkMoved()
    {
        Volatile.Write(ref routeGeneration,RandomNumberGenerator.GetBytes(32));
        WakePresence();WakeLive();
    }
    void WakePresence()
    {
        try{presenceWake.Release();}catch(SemaphoreFullException){}catch(ObjectDisposedException){}
    }
    void StopPresence()
    {
        if(addressWatcher)NetworkChange.NetworkAddressChanged-=OnMeshAddressChanged;
        if(availabilityWatcher)NetworkChange.NetworkAvailabilityChanged-=OnMeshAvailabilityChanged;
        WakePresence();
    }
    async Task PresenceLoopAsync()
    {
        var ct=_lifetime.Token;
        try
        {
            while(!ct.IsCancellationRequested)
            {
                // Event-driven wake with bounded periodic refresh for liveness.
                await presenceWake.WaitAsync(TimeSpan.FromSeconds(25),ct);
                await Task.Delay(150,ct);
                string[] peers;
                lock(_gate)peers=_enabled?_peers.Select(p=>p.Pin).Distinct(StringComparer.Ordinal).ToArray():[];
                await Task.WhenAll(peers.Select(async pin=>{
                    try{await PushPresenceAsync(pin,ct);}catch(Exception){}
                }));
            }
        }
        catch(OperationCanceledException) when(ct.IsCancellationRequested){}
    }
    bool PrivateAllowed(string pin)
    {
        lock(_gate)return _enabled&&_lan&&_peers.Any(p=>p.Pin==pin);
    }
    void RequirePrivate(string pin,CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        if(!PrivateAllowed(pin))throw new IOException("Private Axon is not authorized.");
    }
    byte[] OwnPresence(string recipient,string challenge)
    {
        long now=DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        bool listening;lock(_gate)listening=_enabled&&_listener!=null;
        var value=new MeshPresence(_identity.Pin,recipient,presenceEpoch,
            checked((ulong)Interlocked.Increment(ref presenceSequence)),now,now+MeshPresence.LifetimeMs,
            Volatile.Read(ref routeGeneration),listening);
        using var key=_identity.Certificate.GetECDsaPrivateKey()??throw new CryptographicException("Missing identity key.");
        return MeshPresence.Sign(value,challenge,key);
    }
    void RetainPresence(byte[] bytes,string member,string challenge,byte[] certificate,IPAddress observedAddress,CancellationToken ct)
    {
        using var cert=X509CertificateLoader.LoadCertificate(certificate);
        if(!DesktopMeshIdentity.Equal(member,DesktopMeshIdentity.Fingerprint(cert))||!DesktopMeshIdentity.Current(cert))
            throw new InvalidDataException("Presence key identity.");
        using var key=cert.GetECDsaPublicKey()??throw new CryptographicException("Missing member key.");
        var p=MeshPresence.Verify(bytes,member,_identity.Pin,challenge,key,DateTimeOffset.UtcNow.ToUnixTimeMilliseconds());
        lock(_gate)
        {
            RequirePrivate(member,ct);
            if(presence.TryGetValue(member,out var prior))
            {
                if(prior.Value.Epoch==p.Epoch&&prior.Value.Sequence>=p.Sequence)throw new InvalidDataException("Replayed presence sequence.");
                if(prior.Value.Epoch!=p.Epoch)
                {
                    if(!retiredPresenceEpochs.TryGetValue(member,out var retired))retiredPresenceEpochs[member]=retired=[];
                    if(retired.Contains(p.Epoch)||retired.Count>=32)throw new InvalidDataException("Retired presence epoch.");
                    retired.Add(prior.Value.Epoch);
                }
            }
            // The only locator we learn is the actual authenticated socket
            // endpoint. No advertised IP, third-party hint or private token.
            // Every subsequent connection still pins the certificate.
            var bound=_peers.First(x=>x.Pin==member);
            if(p.Listening&&RouteAllowed(observedAddress,null)&&bound.Host!=observedAddress.ToString())
            {
                var updated=_peers.Select(x=>x.Pin==member?x with{Host=observedAddress.ToString()}:x).ToList();
                SavePeers(updated);_peers=updated;
            }
            bool moved=!presence.TryGetValue(member,out var previous)||!previous.Value.RouteGeneration.Span.SequenceEqual(p.RouteGeneration.Span);
            presence[member]=(p,bytes);
            if(moved)WakeLive();
        }
    }
    async Task ServePresenceAsync(SslStream tls,string member,string challenge,byte[] certificate,IPAddress remote,CancellationToken ct)
    {
        RequirePrivate(member,ct);
        var bytes=await ReadBinaryAsync(tls,MeshPresence.MaxBytes,ct);
        RetainPresence(bytes,member,challenge,certificate,remote,ct);
        RequirePrivate(member,ct);
        await WriteBinaryAsync(tls,OwnPresence(member,challenge),ct);
    }
    internal async Task PushPresenceAsync(string pin,CancellationToken token)
    {
        using var stop=CancellationTokenSource.CreateLinkedTokenSource(token,_lifetime.Token);
        using var deadline=Deadline(stop.Token,8000);var ct=deadline.Token;
        RequirePrivate(pin,ct);
        var connected=await OpenAxonAsync(pin,AxonCapability.Presence,Message("mesh.presence.v1"),ct);
        using var session=connected.Item1;
        if(S(connected.Item2,"op")!="mesh.presence.v1"||!B(connected.Item2,"binary_presence_v1"))
            throw new IOException("Peer presence not supported.");
        await WriteBinaryAsync(session.Tls,OwnPresence(pin,session.Challenge),ct);
        var bytes=await ReadBinaryAsync(session.Tls,MeshPresence.MaxBytes,ct);
        var certificate=session.Tls.RemoteCertificate?.GetRawCertData()??throw new IOException("Missing peer certificate.");
        RetainPresence(bytes,pin,session.Challenge,certificate,session.RemoteAddress,ct);
    }
    internal MeshPresence? FreshPresence(string pin)
    {
        lock(_gate)return presence.TryGetValue(pin,out var p)&&p.Value.ExpiresUnixMs>DateTimeOffset.UtcNow.ToUnixTimeMilliseconds()?p.Value:null;
    }
    internal object[] PresencePeers()
    {
        lock(_gate)
        {
            long now=DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
            return _peers.Select(peer=>{
                bool seen=presence.TryGetValue(peer.Pin,out var value)&&value.Value.ExpiresUnixMs>now;
                return (object)new {pin=peer.Pin,fresh=seen,listening=seen&&value.Value.Listening,
                    observedUnixMs=seen?(long?)value.Value.IssuedUnixMs:null,
                    expiresUnixMs=seen?(long?)value.Value.ExpiresUnixMs:null,
                    routeGeneration=seen?Convert.ToHexString(value.Value.RouteGeneration.Span).ToLowerInvariant():null};
            }).ToArray();
        }
    }
    void RemovePresence(string pin){presence.Remove(pin);retiredPresenceEpochs.Remove(pin);}
}
