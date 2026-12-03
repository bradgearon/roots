// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Diagnostics;
using System.Security.Cryptography.X509Certificates;
using System.Text.Json;
using System.Text.Json.Nodes;
using Wds.Roots.Api.Lotus;
using Wds.Roots.Api.Binary;
using Wds.Roots.Tree;

namespace Wds.Roots.Host;

internal sealed partial class DesktopMeshService
{
    AstroLocalMonitor? astro;
    HashSet<string> astroGrants = new(StringComparer.Ordinal);
    readonly Dictionary<string,(AstroPeerStatus Report,long RttMs,ReadOnlyMemory<byte> SignedBytes)> astroReports = new(StringComparer.Ordinal);
    readonly SemaphoreSlim astroProbe = new(1,1);

    string AstroGrantPath => Path.Combine(_directory,"astro-status-grants.protected");
    void LoadAstroGrants()
    {
        try
        {
            if(File.Exists(AstroGrantPath)&&new FileInfo(AstroGrantPath).Length<=16384)
            {
                var pins=JsonSerializer.Deserialize<string[]>(_identity.ReadProtected(AstroGrantPath));
                if(pins is {Length:<=8}&&pins.All(MeshGraphItem.IsHash))
                    astroGrants=pins.Where(pin=>_peers.Any(p=>p.Pin==pin)).ToHashSet(StringComparer.Ordinal);
            }
        }
        catch { /* Fail closed; no grants inferred from the existing Axons. */ }
    }
    internal void AttachAstro(AstroLocalMonitor monitor)=>Volatile.Write(ref astro,monitor);
    void SaveAstroGrants(HashSet<string> grants)
    {
        _identity.SaveProtected(AstroGrantPath,JsonSerializer.Serialize(grants.Order(StringComparer.Ordinal).ToArray()));
        astroGrants=grants;
    }
    void RemoveAstroGrant(string pin)
    {
        // Called under _gate after an unbind. Remove in-memory first;
        // startup also filters persisted grants against current bindings.
        astroReports.Remove(pin);
        if(!astroGrants.Remove(pin))return;
        SaveAstroGrants(new(astroGrants,StringComparer.Ordinal));
    }
    internal void SetAstroGrant(string pin,bool enabled)
    {
        if(!MeshGraphItem.IsHash(pin))throw new ArgumentException("Invalid peer.");
        lock(_gate)
        {
            if(!_peers.Any(p=>p.Pin==pin))throw new ArgumentException("Unknown private Axon.");
            var updated=new HashSet<string>(astroGrants,StringComparer.Ordinal);
            if(enabled)updated.Add(pin);else updated.Remove(pin);
            SaveAstroGrants(updated);
            if(!enabled)astroReports.Remove(pin);
        }
    }
    internal object[] AstroPeers()
    {
        long now=DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        lock(_gate)
        {
            foreach(string pin in astroReports.Where(x=>x.Value.Report.ExpiresUnixMs<=now).Select(x=>x.Key).ToArray())
                astroReports.Remove(pin);
            return _peers.Select(p=>
            {
                var found=astroReports.TryGetValue(p.Pin,out var view);
                return (object)new {pin=p.Pin,shareStatus=astroGrants.Contains(p.Pin),
                    report=found?view.Report:null,exchangeMs=found?(long?)view.RttMs:null};
            }).ToArray();
        }
    }

    JsonObject RespondAstro(JsonObject request,string member,out byte[]? binary)
    {
        binary=null;
        // This function is called only after pinned TLS and existing member proof.
        // A successful knowledge exchange, public receipt, or enrollment token
        // alone does not confer status access. Both directions are independent.
        if(N(request,"version")!=1||!MeshGraphItem.IsHash(S(request,"nonce")))return Error("invalid_request");
        lock(_gate)
        {
            var monitor=Volatile.Read(ref astro);
            if(!_enabled||!_lan||monitor==null||!astroGrants.Contains(member)||!_peers.Any(p=>p.Pin==member))
                return Error("astro_status_not_granted");
            long now=DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
            var profile=monitor.Profile;
            var status=new AstroPeerStatus(1,_identity.Pin,member,S(request,"nonce"),now,now+30_000,
                LocalTranslationLotus.Capability,profile.Model,profile.ModelSha256,profile.BackendSlots,
                monitor.Index.Snapshot,false);
            using var key=_identity.Certificate.GetECDsaPrivateKey();
            if(key==null)return Error("astro_identity_unavailable");
            var response=Message("lotus.astro.status");
            if(B(request,"binary_status_v1"))
            {
                binary=AstroBinaryStatus.Encode(status,key);
                response["binary_status_v1"]=true;
            }
            else
            {
                var signed=AstroPeerReports.Sign(status,key);
                response["payload"]=signed.Payload;response["signature"]=signed.Signature;
            }
            return response;
        }
    }
    internal async Task ProbeAstroAsync(string pin,CancellationToken cancellationToken)
    {
        if(!MeshGraphItem.IsHash(pin))throw new ArgumentException("Invalid peer.");
        using var linked=CancellationTokenSource.CreateLinkedTokenSource(cancellationToken,_lifetime.Token);
        var ct=linked.Token;
        if(!await astroProbe.WaitAsync(0,ct))throw new InvalidOperationException("Astro probe already running.");
        try
        {
            var peer=Current(pin);
            var request=Message("lotus.astro.status");string nonce=DesktopMeshIdentity.Nonce();
            request["nonce"]=nonce;request["binary_status_v1"]=true;
            long start=Stopwatch.GetTimestamp();
            var connected=await OpenAxonAsync(peer.Pin,AxonCapability.Presence,request,ct);
            using var session=connected.Item1;
            var reply=connected.Item2;
            if(S(reply,"op")!="lotus.astro.status")throw new IOException("Peer does not support Astro status.");
            if(session.Tls.RemoteCertificate==null)throw new IOException("Peer certificate missing.");
            using var cert=X509CertificateLoader.LoadCertificate(session.Tls.RemoteCertificate.GetRawCertData());
            using var key=cert.GetECDsaPublicKey();
            if(key==null||!DesktopMeshIdentity.Equal(pin,DesktopMeshIdentity.Fingerprint(cert)))
                throw new IOException("Astro peer identity mismatch.");
            AstroPeerStatus? report;
            byte[]? signedBytes=null;
            if(B(reply,"binary_status_v1"))
            {
                if(reply.ContainsKey("payload")||reply.ContainsKey("signature"))throw new IOException("Ambiguous Astro encoding.");
                using var deadline=Deadline(ct);
                signedBytes=await ReadBinaryAsync(session.Tls,AstroBinaryStatus.MaxSize,deadline.Token);
                report=AstroBinaryStatus.Verify(signedBytes,pin,_identity.Pin,nonce,key,DateTimeOffset.UtcNow.ToUnixTimeMilliseconds());
            }
            else
            {
                report=AstroPeerReports.Verify(new(S(reply,"payload"),S(reply,"signature")),pin,_identity.Pin,nonce,
                    key,DateTimeOffset.UtcNow.ToUnixTimeMilliseconds());
            }
            if(report==null)throw new IOException("Invalid Astro status.");
            // Keep the verified canonical bytes in memory until expiry. Do not
            // reconstruct or persist signed records merely to show a projection.
            ct.ThrowIfCancellationRequested();
            lock(_gate)
            {
                if(!_peers.Any(p=>p.Pin==pin&&p.Host==peer.Host))throw new IOException("Axon binding changed.");
                astroReports[pin]=(report,(long)Stopwatch.GetElapsedTime(start).TotalMilliseconds,signedBytes??Array.Empty<byte>());
            }
        }
        catch
        {
            lock(_gate)astroReports.Remove(pin);
            throw;
        }
        finally{astroProbe.Release();}
    }
}
