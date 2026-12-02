// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
namespace Wds.Roots.Api.Lotus;

internal enum AstroLane { Live, Standard, Remote }

// One provider-wide atomic operation budget; remote work cannot occupy the
// live reserve or the last ordinary slot reserved for the local user.
public sealed class AstroOperationAdmission
{
    const int Mask=255, OrdinaryUnit=1<<8, RemoteUnit=1<<16;
    readonly int capacity,reserved,remoteLimit;
    int state;
    public AstroOperationAdmission(int capacity,int reserved)
    {
        if(capacity is <4 or >64||reserved<1||reserved>=capacity)throw new ArgumentOutOfRangeException(nameof(capacity));
        this.capacity=capacity;this.reserved=reserved;remoteLimit=Math.Clamp(capacity-reserved-1,0,2);
    }
    internal bool TryAcquire(AstroLane lane)
    {
        int previous;
        do{
            previous=Volatile.Read(ref state);
            if((previous&Mask)>=capacity||lane!=AstroLane.Live&&((previous>>8)&Mask)>=capacity-reserved||
                lane==AstroLane.Remote&&(((previous>>16)&Mask)>=remoteLimit||((previous>>8)&Mask)>=capacity-reserved-1))return false;
        }while(Interlocked.CompareExchange(ref state,previous+1+(lane==AstroLane.Live?0:OrdinaryUnit)+(lane==AstroLane.Remote?RemoteUnit:0),previous)!=previous);
        return true;
    }
    internal void Release(AstroLane lane)=>Interlocked.Add(ref state,-1-(lane==AstroLane.Live?0:OrdinaryUnit)-(lane==AstroLane.Remote?RemoteUnit:0));
    public AstroOperationCapacity Snapshot()
    {
        int s=Volatile.Read(ref state),total=s&Mask,ordinary=(s>>8)&Mask,remote=(s>>16)&Mask;
        int available=Math.Max(0,Math.Min(remoteLimit-remote,Math.Min(capacity-total,capacity-reserved-1-ordinary)));
        return new(capacity,reserved,total,total-ordinary,ordinary-remote,remote,available);
    }
}
public sealed record AstroOperationCapacity(int Capacity,int ReservedRealtime,int Active,int RealtimeActive,int StandardActive,
    int RemoteActive,int RemoteAvailable);
