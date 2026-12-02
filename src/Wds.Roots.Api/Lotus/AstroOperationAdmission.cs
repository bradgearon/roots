// Copyright (c) 2026 We Develop Software LLC. All rights reserved.

namespace Wds.Roots.Api.Lotus;

// One provider-wide operation budget. Reserve warm capacity for latency-
// sensitive Surface/speech calls, without putting a scheduler/queue/lock on
// the real-time path. These are NOT measured GPU-memory leases.
public sealed class AstroOperationAdmission
{
    const int Mask=255, StandardUnit=1<<8;
    readonly int capacity,reserved;
    int state;
    public AstroOperationAdmission(int capacity,int reserved)
    {
        if(capacity is <4 or >64||reserved<1||reserved>=capacity)throw new ArgumentOutOfRangeException(nameof(capacity));
        this.capacity=capacity;this.reserved=reserved;
    }
    // Atomic total and ordinary count: a check followed by a separate
    // increment would allow an ordinary caller to steal a reserved slot.
    internal bool TryAcquire(bool realtime)
    {
        int previous;
        do{
            previous=Volatile.Read(ref state);
            if((previous&Mask)>=capacity||!realtime&&((previous>>8)&Mask)>=capacity-reserved)return false;
        }while(Interlocked.CompareExchange(ref state,previous+1+(realtime?0:StandardUnit),previous)!=previous);
        return true;
    }
    // Only the successful acquiring invocation may release, in its finally.
    internal void Release(bool realtime)=>Interlocked.Add(ref state,-1-(realtime?0:StandardUnit));
    public AstroOperationCapacity Snapshot()
    {
        int s=Volatile.Read(ref state),total=s&Mask,ordinary=(s>>8)&Mask;
        return new(capacity,reserved,total,total-ordinary,ordinary);
    }
}
public sealed record AstroOperationCapacity(int Capacity,int ReservedRealtime,int Active,int RealtimeActive,int StandardActive);
