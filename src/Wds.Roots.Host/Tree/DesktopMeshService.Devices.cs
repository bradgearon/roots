// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Text.Json.Nodes;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

// Identity-based device service. Keep sockets and route credentials below
// this boundary; capability handlers consume authenticated sessions.
internal sealed partial class DesktopMeshService
{
    async Task<(Session,JsonObject)> OpenAxonAsync(AxonDesire desire,JsonObject request,CancellationToken ct)
    {
        desire.Validate(DateTimeOffset.UtcNow);
        if(S(request,"op")!=desire.Operation)throw new ArgumentException("Axon desire operation mismatch.");
        bool Allowed()=>desire.Capability is AxonCapability.Knowledge or AxonCapability.Presence?_lan&&Bound(desire.Target):PrivateAllowed(desire.Target);
        if(!Allowed())throw new IOException("Axon is not a bound private device.");
        var remaining=desire.Deadline-DateTimeOffset.UtcNow;
        if(remaining<=TimeSpan.Zero)throw new TimeoutException("Axon desire expired.");
        using var stop=CancellationTokenSource.CreateLinkedTokenSource(ct,_lifetime.Token);
        stop.CancelAfter(remaining);
        var connected=await ConnectAsync(Current(desire.Target),request,stop.Token);
        if(!Allowed()){connected.Item1.Dispose();throw new IOException("Axon binding withdrawn.");}
        return connected;
    }
    Task<(Session,JsonObject)> OpenAxonAsync(string target,AxonCapability capability,JsonObject request,CancellationToken ct)=>
        OpenAxonAsync(AxonDesire.To(capability,S(request,"op"),target,DateTimeOffset.UtcNow.AddSeconds(30)),request,ct);
}
