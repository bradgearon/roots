using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace Roots.Memory;

internal sealed class NativeSlab : SafeHandleZeroOrMinusOneIsInvalid
{
    internal int Length { get; }
    internal unsafe NativeSlab(int length) : base(true)
    {
        Length=length;SetHandle((nint)NativeMemory.Alloc((nuint)length));
        if(IsInvalid)throw new OutOfMemoryException();
    }
    internal unsafe Span<byte> Span(int offset,int length) => new((byte*)handle+offset,length);
    internal unsafe byte* Pointer(int offset) => (byte*)handle+offset;
    protected override unsafe bool ReleaseHandle(){NativeMemory.Free((void*)handle);return true;}
}

internal sealed class RamBlock : IDisposable
{
    private RamArena? owner;
    internal readonly RamArena.Slab Slab;
    internal readonly int Offset,Capacity,Length;
    internal RamBlock(RamArena owner,RamArena.Slab slab,int offset,int capacity,int length)
    {this.owner=owner;Slab=slab;Offset=offset;Capacity=capacity;Length=length;}
    internal Span<byte> Span(int length)
    {
        if(owner==null)throw new ObjectDisposedException(nameof(RamBlock));
        if(length<0||length>Length)throw new ArgumentOutOfRangeException(nameof(length));
        return Slab.Native.Span(Offset,length);
    }
    internal unsafe byte* Pointer()
    {
        if(owner==null)throw new ObjectDisposedException(nameof(RamBlock));
        return Slab.Native.Pointer(Offset);
    }
    public void Dispose()=>Interlocked.Exchange(ref owner,null)?.Return(this);
}

// First-fit reusable slabs. Reserved bytes include padding and cached space.
internal sealed class RamArena : IDisposable
{
    internal sealed class Slab(int length)
    {
        internal readonly NativeSlab Native=new(length);
        internal readonly List<(int Offset,int Length)> Free=[(0,length)];
        internal int Live;
    }
    private readonly object gate=new();
    private readonly List<Slab> slabs=[];
    private readonly long budget;
    private readonly int slabBytes;
    private long reserved;
    private bool disposed;
    internal RamArena(long budget,int slabBytes)
    {
        if(budget<=0||slabBytes<=0)throw new ArgumentOutOfRangeException(nameof(budget));
        this.budget=budget;this.slabBytes=slabBytes;
    }
    internal long Reserved {get{lock(gate)return reserved;}}
    internal RamBlock Rent(int length,bool clear=true)
    {
        if(length<=0||length>budget)throw new ArgumentOutOfRangeException(nameof(length));
        lock(gate){
            ObjectDisposedException.ThrowIf(disposed,this);
            int padded=length<=int.MaxValue-15 && ((length+15L)&~15L)<=budget ? (length+15)&~15 : length;
            foreach(var slab in slabs)
                if(Take(slab,padded,length,clear) is { } hit)return hit;
            TrimCore();
            long capacity=Math.Min(budget-reserved,Math.Max((long)slabBytes,padded));
            if(capacity<padded)throw new OutOfMemoryException("RAM arena reserved budget or fragmentation");
            var fresh=new Slab((int)capacity);
            try{slabs.Add(fresh);}catch{fresh.Native.Dispose();throw;}
            reserved+=capacity;
            return Take(fresh,padded,length,clear)!;
        }
    }
    private RamBlock? Take(Slab slab,int padded,int length,bool clear)
    {
        for(int i=0;i<slab.Free.Count;i++){
            var free=slab.Free[i];if(free.Length<padded)continue;
            var block=new RamBlock(this,slab,free.Offset,padded,length);
            if(free.Length==padded)slab.Free.RemoveAt(i);
            else slab.Free[i]=(free.Offset+padded,free.Length-padded);
            slab.Live++;
            if(clear)block.Span(length).Clear();
            return block;
        }
        return null;
    }
    internal void Return(RamBlock block)
    {
        lock(gate){
            var slab=block.Slab;var free=slab.Free;int i=0;
            while(i<free.Count&&free[i].Offset<block.Offset)i++;
            free.Insert(i,(block.Offset,block.Capacity));
            if(i>0&&free[i-1].Offset+free[i-1].Length==free[i].Offset){
                free[i-1]=(free[i-1].Offset,free[i-1].Length+free[i].Length);free.RemoveAt(i);i--;
            }
            if(i+1<free.Count&&free[i].Offset+free[i].Length==free[i+1].Offset){
                free[i]=(free[i].Offset,free[i].Length+free[i+1].Length);free.RemoveAt(i+1);
            }
            slab.Live--;
            if(disposed&&slab.Live==0)TrimCore();
        }
    }
    private long TrimCore()
    {
        long released=0;
        for(int i=slabs.Count-1;i>=0;i--){
            var slab=slabs[i];if(slab.Live!=0)continue;
            released+=slab.Native.Length;slab.Native.Dispose();slabs.RemoveAt(i);
        }
        reserved-=released;return released;
    }
    internal long Trim(){lock(gate)return TrimCore();}
    public void Dispose(){lock(gate){disposed=true;TrimCore();}}
}
