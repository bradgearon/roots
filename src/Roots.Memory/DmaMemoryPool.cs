using System.Buffers;
using System.Runtime.CompilerServices;

namespace Roots.Memory;

/// <summary>Standalone native-memory pool with a separate bounded budget.
/// Rented memory is CPU-resident until returned; it is never migrated.</summary>
public sealed class DmaMemoryPool<T> : MemoryPool<T> where T:unmanaged
{
    private readonly RamArena arena;
    private readonly int max;
    private readonly object gate=new();
    private bool closed;
    public DmaMemoryPool(long budget=64L<<20,int slabBytes=4<<20)
    {
        int size=Unsafe.SizeOf<T>();
        if(budget<size)throw new ArgumentOutOfRangeException(nameof(budget));
        arena=new RamArena(budget,slabBytes);
        max=(int)Math.Min(int.MaxValue/size,budget/size);
    }
    public override int MaxBufferSize=>max;
    public long ReservedBytes=>arena.Reserved;
    public long Trim()=>arena.Trim();
    public override IMemoryOwner<T> Rent(int minBufferSize=-1)
    {
        if(minBufferSize==-1)minBufferSize=Math.Min(max,Math.Max(1,4096/Unsafe.SizeOf<T>()));
        if(minBufferSize<0||minBufferSize>max)throw new ArgumentOutOfRangeException(nameof(minBufferSize));
        minBufferSize=Math.Max(1,minBufferSize);
        lock(gate){
            ObjectDisposedException.ThrowIf(closed,this);
            var block=arena.Rent(checked(minBufferSize*Unsafe.SizeOf<T>()));
            try{return new Owner(block,minBufferSize);}catch{block.Dispose();throw;}
        }
    }
    protected override void Dispose(bool disposing)
    {lock(gate){if(closed)return;closed=true;arena.Dispose();}}
    private sealed class Owner(RamBlock block,int length):MemoryManager<T>
    {
        private readonly object gate=new();
        private RamBlock? storage=block;
        private int pins;
        private bool closed;
        public override unsafe Span<T> GetSpan()
        {
            lock(gate){
                ObjectDisposedException.ThrowIf(closed,this);
                return new Span<T>(storage!.Pointer(),length);
            }
        }
        public override unsafe MemoryHandle Pin(int elementIndex=0)
        {
            lock(gate){
                ObjectDisposedException.ThrowIf(closed,this);
                if((uint)elementIndex>(uint)length)throw new ArgumentOutOfRangeException(nameof(elementIndex));
                pins=checked(pins+1);
                return new MemoryHandle(storage!.Pointer()+elementIndex*Unsafe.SizeOf<T>(),default,this);
            }
        }
        public override void Unpin()
        {
            lock(gate){
                if(pins==0)throw new InvalidOperationException("Unbalanced unpin");
                pins--;
                if(closed&&pins==0)Release();
            }
        }
        protected override void Dispose(bool disposing)
        {
            lock(gate){closed=true;if(pins==0)Release();}
        }
        private void Release(){storage?.Dispose();storage=null;}
    }
}
