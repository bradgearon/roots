// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
namespace Wds.Roots.Api.Lotus;

// A desire names an operation and a bound identity, never an IP address or
// transport credential. The device service resolves the route and the
// receiving capability handler owns fulfillment and authorization.
public enum AxonCapability { Presence, Knowledge, Translation, Cognitive, NativeState, Transport, Expression, Intelligence }
public sealed record AxonDesire(Guid Id,AxonCapability Capability,string Operation,string Target,DateTimeOffset Deadline)
{
    public static AxonDesire To(AxonCapability capability,string operation,string target,DateTimeOffset deadline)=>
        new(Guid.NewGuid(),capability,operation,target,deadline);
    public void Validate(DateTimeOffset now)
    {
        if(Id==Guid.Empty||!PoeticCache.IsDigest(Target)||Target==PoeticCache.EmptyDigest||
            string.IsNullOrWhiteSpace(Operation)||Operation.Length>128||Deadline<=now)
            throw new ArgumentException("Invalid or expired Axon desire.");
    }
}
