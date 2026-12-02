// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Collections.Concurrent;
using System.Net;
using System.Security.Cryptography;
using Wds.Roots.Api.Binary;
using Wds.Roots.Host;

internal static class PrivateMeshChecks
{
    static void Check(bool value,string reason){if(!value)throw new Exception(reason);}
    static async Task Until(Func<bool> predicate,CancellationToken ct)
    {while(!predicate())await Task.Delay(20,ct);}
    internal static async Task RunAsync()
    {
        using var deadline=new CancellationTokenSource(TimeSpan.FromSeconds(30));var ct=deadline.Token;
        string scratch=Path.Combine(Path.GetTempPath(),"roots-private-mesh-"+Guid.NewGuid().ToString("N"));
        var ports=new ConcurrentDictionary<string,int>(StringComparer.Ordinal);
        var profile=new MeshNetworkProfile(IPAddress.Loopback,0,p=>new IPEndPoint(IPAddress.Loopback,ports[p.Pin]),
            (ip,local)=>IPAddress.IsLoopback(ip)&&(local==null||IPAddress.IsLoopback(local)));
        try
        {
            await using var a=new DesktopMeshService(null!,Path.Combine(scratch,"a"),true,networkProfile:profile);
            await using var b=new DesktopMeshService(null!,Path.Combine(scratch,"b"),true,networkProfile:profile);
            a.Enable(true);b.Enable(true);
            var ai=MeshInvitation.Parse(a.Invitations().Single());var bi=MeshInvitation.Parse(b.Invitations().Single());
            ports[ai.Pin]=a.ListenerPort;ports[bi.Pin]=b.ListenerPort;
            a.Bind(bi.Uri);
            // A one-sided enrollment token must not authorize presence.
            try{await a.PushPresenceAsync(bi.Pin,ct);throw new Exception("Unbound member accepted presence.");}
            catch(IOException){}
            b.Bind(ai.Uri);
            a.NetworkMoved();b.NetworkMoved();
            await Until(()=>a.FreshPresence(bi.Pin)!=null&&b.FreshPresence(ai.Pin)!=null,ct);
            var initial=b.FreshPresence(ai.Pin)!;
            Check(initial.Owner==ai.Pin&&initial.Recipient==bi.Pin&&initial.Listening,"Actual authenticated private Mesh presence.");
            var oldRoute=initial.RouteGeneration.ToArray();
            a.NetworkMoved();
            await Until(()=>b.FreshPresence(ai.Pin) is { } p&&p.Epoch==initial.Epoch&&p.Sequence>initial.Sequence&&
                !p.RouteGeneration.Span.SequenceEqual(oldRoute),ct);
            // The existing actual authenticated channel rejects stale grants
            // for this new operation even if a client still has its old token.
            b.Unbind(ai.Pin);
            Check(b.FreshPresence(ai.Pin)==null,"Unbind clears direct presence.");
            try{await a.PushPresenceAsync(bi.Pin,ct);throw new Exception("Revoked binding accepted presence.");}
            catch(IOException){}
            using var key=ECDsa.Create(ECCurve.NamedCurves.nistP256);
            string challenge=new('a',64);
            long now=1_000_000;
            var record=new MeshPresence(ai.Pin,bi.Pin,Guid.NewGuid(),1,now,now+90_000,RandomNumberGenerator.GetBytes(32),true);
            var bytes=MeshPresence.Sign(record,challenge,key);
            Check(MeshPresence.Verify(bytes,ai.Pin,bi.Pin,challenge,key,now).Sequence==1,"Signed presence wire record.");
            try{MeshPresence.Verify(bytes,ai.Pin,bi.Pin,new string('b',64),key,now);throw new Exception("Replay across session accepted.");}
            catch(InvalidDataException){}
            try{MeshPresence.Verify(bytes,ai.Pin,bi.Pin,challenge,key,now+90_000);throw new Exception("Expired presence accepted.");}
            catch(InvalidDataException){}
            Console.WriteLine("Actual private Mesh TLS/member-proof presence, movement and revocation checks passed.");
        }
        finally{if(Directory.Exists(scratch))Directory.Delete(scratch,true);}
    }
}
