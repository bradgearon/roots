using System.Buffers;

namespace Roots.Memory;

public enum MemoryTier { Ram, Gpu, Storage }
public sealed record HeapOptions
{
    public long RamBudget { get; init; } = 512L << 20;
    public long VramBudget { get; init; }
    public long StorageBudget { get; init; }
    public string? StorageDirectory { get; init; }
    public int TransferChunkBytes { get; init; } = 8 << 20;
    public int GpuReadbackChunkBytes { get; init; } = 16 << 20;
    public int GpuReadbackDepth { get; init; } = 2;
    public int FileIngressChunkBytes { get; init; } = 32 << 20;
    public int FileIngressDepth { get; init; } = 8;
    public long GpuHeadroom { get; init; } = 512L << 20;
    public int RamSlabBytes { get; init; } = 4 << 20;
    public TimeSpan GpuPressureInterval { get; init; } = TimeSpan.FromSeconds(1);
    public int SlabBytes { get; init; } = 64 << 20;
    public uint DeviceIndex { get; init; }
    public bool RequireGpu { get; init; }
    public bool SpillOnRamPressure { get; init; } = true;
}
public readonly record struct HeapStats(long RamBytes, long GpuBytes, int Objects, ulong? GpuAvailable)
{
    public long StorageBytes { get; init; }
    public bool UsesGpuReadback { get; init; }
}
public enum GpuFileIngressMode { RollingGpuCopy=1, StagedMappedCopy=2 }
public readonly record struct GpuFileIngressStats(GpuFileIngressMode Mode, long Bytes,
    long UnbufferedBytes,long BufferedBytes,long GpuCopyBytes,long GpuSubmissions,
    long RetainedStagingBytes,double AllocationMs,double IngressMs);
public delegate void CpuSpanAction(Span<byte> bytes);

public sealed class DmaBuffer : IDisposable
{
    internal readonly DmaHeap Owner;
    internal RamBlock? Ram;
    internal ulong Gpu, Storage;
    internal long LastUse;
    internal bool Released, CpuLeased;
    public int Length { get; }
    internal DmaBuffer(DmaHeap owner,int length,RamBlock? ram)
    { Owner=owner; Length=length; Ram=ram; }
    public MemoryTier Tier => Owner.Tier(this);
    public void Write(int offset, ReadOnlySpan<byte> bytes) => Owner.Write(this,offset,bytes);
    public void Read(int offset, Span<byte> bytes) => Owner.Read(this,offset,bytes);
    public void WithCpuSpan(CpuSpanAction action) => Owner.WithCpuSpan(this,action);
    public bool TryPromote() => Owner.TryPromote(this);
    public bool TryDemote() => Owner.TryDemote(this);
    public bool TrySpillToStorage() => Owner.TrySpillToStorage(this);
    public void Dispose() => Owner.Release(this);
}

/// <summary>Stable handles for reference-free data. Owns all allocations.
/// No CLR object relocation. All native operations are synchronous.</summary>
public sealed class DmaHeap : IDisposable
{
    private readonly object gate = new();
    private readonly HashSet<DmaBuffer> objects = new();
    private readonly HeapOptions options;
    private readonly GpuDevice? gpu;
    private readonly StorageDevice? storage;
    public bool StorageEnabled => storage!=null;
    public bool UsesGpuReadback => gpu?.UsesGpuReadback==true;
    private readonly RamArena arena;
    private readonly Timer? pressureTimer;
    private string? pressureError;
    public string? LastPressureError => Volatile.Read(ref pressureError);
    public long RamReservedBytes => arena.Reserved;
    public long TrimRam() {lock(gate){CheckOpen();return arena.Trim();}}
    private long ramBytes,gpuBytes,storageBytes,clock;
    private bool disposed;
    [ThreadStatic] private static bool inCpuCallback;
    public string? GpuUnavailableReason { get; }
    public bool GpuEnabled => gpu != null;
    public DmaHeap(HeapOptions? options = null)
    {
        this.options = options ?? new();
        var o = this.options;
        if(o.FileIngressChunkBytes<65536||o.FileIngressChunkBytes%65536!=0||
           o.FileIngressDepth<2||o.FileIngressDepth>32||o.FileIngressDepth%2!=0||
           (long)o.FileIngressChunkBytes*o.FileIngressDepth>256L<<20 ||
           o.StorageBudget<0 || (o.StorageBudget>0&&string.IsNullOrWhiteSpace(o.StorageDirectory)) ||
           o.TransferChunkBytes<=0 || o.TransferChunkBytes>64<<20 ||
           o.GpuReadbackChunkBytes<0 || (o.GpuReadbackChunkBytes!=0&&
           (o.GpuReadbackChunkBytes<4096||o.GpuReadbackChunkBytes>64<<20||o.GpuReadbackChunkBytes%4!=0||
            o.GpuReadbackDepth<1||o.GpuReadbackDepth>8||(long)o.GpuReadbackChunkBytes*o.GpuReadbackDepth>256L<<20)) ||
           o.RamSlabBytes<=0 || o.GpuPressureInterval<TimeSpan.Zero ||
           o.GpuPressureInterval.TotalMilliseconds>uint.MaxValue-1 ||
           (o.GpuPressureInterval>TimeSpan.Zero&&o.GpuPressureInterval<TimeSpan.FromMilliseconds(10)) ||
           o.RamBudget <= 0 || o.VramBudget < 0 || o.GpuHeadroom < 0 || o.SlabBytes <= 0 ||
           o.SlabBytes % 4096 != 0 || (o.VramBudget > 0 && o.VramBudget < o.SlabBytes) ||
           (o.RequireGpu && o.VramBudget == 0))
            throw new ArgumentOutOfRangeException(nameof(options));
        arena=new RamArena(o.RamBudget,o.RamSlabBytes);
        if(o.StorageBudget>0)storage=StorageDevice.Open(Path.GetFullPath(o.StorageDirectory!),o.StorageBudget);
        if(o.VramBudget == 0) { GpuUnavailableReason="GPU disabled by configuration"; return; }
        try { gpu=GpuDevice.Open(o.DeviceIndex,o.VramBudget,o.SlabBytes,o.GpuReadbackChunkBytes,o.GpuReadbackDepth); }
        catch(Exception e) when (!o.RequireGpu && (e is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException or InvalidOperationException))
        { GpuUnavailableReason=e.Message; }
        catch { storage?.Dispose();arena.Dispose();throw; }
        if(gpu!=null && o.GpuPressureInterval>TimeSpan.Zero){
            var state=new PressureState(this);
            pressureTimer=new Timer(static s=>((PressureState)s!).Tick(),state,
                Timeout.InfiniteTimeSpan,Timeout.InfiniteTimeSpan);
            state.Timer=pressureTimer;
            pressureTimer.Change(o.GpuPressureInterval,o.GpuPressureInterval);
        }
    }
    private sealed class PressureState(DmaHeap heap)
    {
        private readonly WeakReference<DmaHeap> target=new(heap);
        internal Timer? Timer;
        internal void Tick(){
            if(!target.TryGetTarget(out var owner)){Timer?.Dispose();return;}
            if(!Monitor.TryEnter(owner.gate))return;
            try{
                if(owner.disposed)return;
                owner.RebalanceGpu();
                Volatile.Write(ref owner.pressureError,null);
            }catch(Exception e){Volatile.Write(ref owner.pressureError,e.Message);}
            finally{Monitor.Exit(owner.gate);}
        }
    }
    private void CheckOpen()
    {
        ObjectDisposedException.ThrowIf(disposed,this);
        if(inCpuCallback) throw new InvalidOperationException("Do not reenter the heap from a CPU span callback");
    }
    private void Check(DmaBuffer b)
    {
        CheckOpen();
        if(b.Released || !ReferenceEquals(b.Owner,this)) throw new ObjectDisposedException(nameof(DmaBuffer));
        if(b.CpuLeased)throw new InvalidOperationException("Buffer has an active CPU lease");
    }
    private void Touch(DmaBuffer b) => b.LastUse=++clock;
    private static void Range(DmaBuffer b,int offset,int count)
    { if(offset<0 || offset>b.Length || count>b.Length-offset) throw new ArgumentOutOfRangeException(nameof(offset)); }
    public DmaBuffer Allocate(int bytes) => AllocateCore(bytes,true);
    private DmaBuffer AllocateCore(int bytes,bool clear)
    {
        if(bytes<=0) throw new ArgumentOutOfRangeException(nameof(bytes));
        lock(gate) {
            CheckOpen();
            if(bytes>options.RamBudget)throw new OutOfMemoryException("Allocation exceeds RAM heap budget");
            if(bytes>options.RamBudget-ramBytes && options.SpillOnRamPressure && (gpu!=null||storage!=null)){
                foreach(var old in objects.Where(x=>x.Ram!=null&&!x.CpuLeased).OrderBy(x=>x.LastUse).ToArray()){
                    if(bytes<=options.RamBudget-ramBytes)break;
                    // Never demote another GPU buffer just to make RAM room.
                    SpillRam(old);
                }
            }
            if(bytes>options.RamBudget-ramBytes) throw new OutOfMemoryException("RAM heap budget exceeded");
            RamBlock ram;
            while(true){
                try{ram=arena.Rent(bytes,clear);break;}
                catch(OutOfMemoryException) when(options.SpillOnRamPressure&&(gpu!=null||storage!=null)){
                    bool moved=false;
                    foreach(var old in objects.Where(x=>x.Ram!=null&&!x.CpuLeased).OrderBy(x=>x.LastUse).ToArray()){
                        if(!SpillRam(old))continue;
                        moved=true;break;
                    }
                    if(!moved)throw;
                }
            }
            try { var b=new DmaBuffer(this,bytes,ram);objects.Add(b);ramBytes+=bytes;Touch(b);return b; }
            catch { ram.Dispose();throw; }
        }
    }
    /// <summary>Store a complete initialized payload; optionally write straight
    /// from the caller's host span into mapped GPU memory, without heap RAM.</summary>
    public DmaBuffer Store(ReadOnlySpan<byte> bytes,bool preferGpu=true)
    {
        if(bytes.IsEmpty)throw new ArgumentOutOfRangeException(nameof(bytes));
        lock(gate){
            CheckOpen();
            if(preferGpu && gpu!=null && TryCreateGpu(bytes,out var id)){
                try {
                    var b=new DmaBuffer(this,bytes.Length,null){Gpu=id};
                    objects.Add(b);gpuBytes+=bytes.Length;Touch(b);return b;
                } catch {gpu.Free(id);throw;}
            }
            DmaBuffer ramBuffer;
            try{ramBuffer=AllocateCore(bytes.Length,false);}
            catch(OutOfMemoryException) when(storage!=null){return StoreInStorage(bytes);}
            try {Write(ramBuffer,0,bytes);return ramBuffer;}
            catch {Release(ramBuffer);throw;}
        }
    }
    internal MemoryTier Tier(DmaBuffer b) { lock(gate){Check(b);return b.Ram!=null?MemoryTier.Ram:b.Gpu!=0?MemoryTier.Gpu:MemoryTier.Storage;} }
    internal void Write(DmaBuffer b,int offset,ReadOnlySpan<byte> bytes)
    {
        lock(gate){Check(b);Range(b,offset,bytes.Length);
            if(b.Ram!=null) bytes.CopyTo(b.Ram.Span(b.Length).Slice(offset)); else if(b.Gpu!=0)gpu!.Write(b.Gpu,offset,bytes);else storage!.Write(b.Storage,offset,bytes);
            Touch(b);}
    }
    internal void Read(DmaBuffer b,int offset,Span<byte> bytes)
    {
        lock(gate){Check(b);Range(b,offset,bytes.Length);
            if(b.Ram!=null) b.Ram.Span(b.Length).Slice(offset,bytes.Length).CopyTo(bytes); else if(b.Gpu!=0)gpu!.Read(b.Gpu,offset,bytes);else storage!.Read(b.Storage,offset,bytes);
            Touch(b);}
    }
    internal void WithCpuSpan(DmaBuffer b,CpuSpanAction action)
    {
        ArgumentNullException.ThrowIfNull(action);
        RamBlock ram;
        lock(gate){
            Check(b);
            if(!Demote(b)) throw new OutOfMemoryException("CPU lease exceeds RAM budget");
            ram=b.Ram!;b.CpuLeased=true;Touch(b);
        }
        // Other allocations may proceed while this allocation remains immovable.
        inCpuCallback=true;
        try{action(ram.Span(b.Length));}
        finally{
            inCpuCallback=false;
            lock(gate){b.CpuLeased=false;Touch(b);}
            GC.KeepAlive(ram);
        }
    }
    private bool Demote(DmaBuffer b)
    {
        if(b.Ram!=null) return true;
        if(b.Length>options.RamBudget-ramBytes) return false;
        RamBlock ram;
        try{ram=arena.Rent(b.Length,false);}catch(OutOfMemoryException){return false;}
        try {
            if(b.Gpu!=0){gpu!.Read(b.Gpu,0,ram.Span(b.Length));gpu.Free(b.Gpu);gpuBytes-=b.Length;b.Gpu=0;}
            else {storage!.Read(b.Storage,0,ram.Span(b.Length));storage.Free(b.Storage);storageBytes-=b.Length;b.Storage=0;}
        }
        catch {ram.Dispose();throw;}
        b.Ram=ram;ramBytes+=b.Length;return true;
    }
    internal bool TryDemote(DmaBuffer b)
    { lock(gate){Check(b);if(!Demote(b))return false;Touch(b);gpu?.Trim();return true;} }
    private void EvictTo(long target)
    {
        foreach(var b in objects.Where(x=>x.Gpu!=0).OrderBy(x=>x.LastUse).ToArray()) {
            if(gpuBytes<=target)break;
            if(!Demote(b))SpillStorage(b);
        }
        gpu?.Trim();
    }
    public long TrimGpuTo(long targetBytes)
    {
        if(targetBytes<0)throw new ArgumentOutOfRangeException(nameof(targetBytes));
        lock(gate){CheckOpen();EvictTo(targetBytes);return gpuBytes;}
    }
    // Admission is conservative when telemetry exists. The driver can
    // still change its budget at any time; this is not a reservation.
    private bool CanAdmitGpu(int length,bool evict=true)
    {
        if(gpu==null||length>options.VramBudget)return false;
        if(evict)EvictTo(options.VramBudget-length);
        if(length>options.VramBudget-gpuBytes)return false;
        ulong available=gpu.Available;
        ulong slab=(ulong)options.SlabBytes;
        ulong rounded=(((ulong)length+slab-1)/slab)*slab;
        ulong required=(ulong)options.GpuHeadroom+rounded;
        return available==ulong.MaxValue||available>=required;
    }
    private bool TryAllocateGpu(int length,out ulong id,bool evict=true)
    {
        id=0;
        try {
            if(!CanAdmitGpu(length,evict))return false;
            id=gpu!.Allocate(length);return true;
        }catch(InvalidOperationException){gpu?.Trim();return false;}
    }
    /// <summary>Import a trusted local regular file directly into an owned GPU
    /// allocation using the Windows fabric. Null means unsupported or budget
    /// admission refused; transfer errors are explicit. File length is int-sized.</summary>
    public DmaBuffer? TryLoadGpuFile(string path,out GpuFileIngressStats stats)
    {
        stats=default;
        if(!OperatingSystem.IsWindows())return null;
        lock(gate){
            CheckOpen();
            if(gpu==null)return null;
            path=Path.GetFullPath(path);
            using var source=new FileStream(path,FileMode.Open,FileAccess.Read,FileShare.Read);
            long length=source.Length;
            if(length<=0||length>int.MaxValue)throw new ArgumentOutOfRangeException(nameof(path),"File must be 1..Int32.MaxValue bytes");
            if(!CanAdmitGpu((int)length))return null;
            ulong id=gpu.LoadFile(path,(int)length,options.FileIngressChunkBytes,options.FileIngressDepth,out var m);
            try{
                var b=new DmaBuffer(this,(int)length,null){Gpu=id};
                stats=new((GpuFileIngressMode)m.Mode,(long)m.Length,(long)m.Unbuffered,(long)m.Buffered,
                    (long)m.GpuBytes,(long)m.Submissions,(long)m.StagingBytes,m.AllocationMs,m.IngressMs);
                objects.Add(b);gpuBytes+=length;Touch(b);return b;
            }catch{gpu.Free(id);throw;}
        }
    }
    /// <summary>Release cached file-ingress host staging, without releasing live GPU buffers.</summary>
    public void TrimFileIngress()
    {lock(gate){CheckOpen();if(OperatingSystem.IsWindows())gpu?.TrimIngress();}}
    private bool TryCreateGpu(ReadOnlySpan<byte> source,out ulong id,bool evict=true)
    {
        if(!TryAllocateGpu(source.Length,out id,evict))return false;
        try{gpu!.Write(id,0,source);return true;}
        catch(InvalidOperationException){gpu!.Free(id);id=0;gpu.Trim();return false;}
    }
    private bool SpillRam(DmaBuffer b)
    {
        if(TryCreateGpu(b.Ram!.Span(b.Length),out var id,false)){CommitPromotion(b,id);return true;}
        return SpillStorage(b);
    }
    private DmaBuffer StoreInStorage(ReadOnlySpan<byte> bytes)
    {
        if(bytes.Length>options.StorageBudget-storageBytes)throw new OutOfMemoryException("Storage heap budget exceeded");
        ulong id=storage!.Allocate(bytes.Length);
        try{
            storage.Write(id,0,bytes);
            var b=new DmaBuffer(this,bytes.Length,null){Storage=id};
            objects.Add(b);storageBytes+=bytes.Length;Touch(b);return b;
        }catch{storage.Free(id);throw;}
    }
    private bool SpillStorage(DmaBuffer b)
    {
        if(b.Storage!=0)return true;
        if(storage==null||b.Length>options.StorageBudget-storageBytes)return false;
        ulong id=0;
        try{
            id=storage.Allocate(b.Length);
            if(b.Ram!=null)storage.Write(id,0,b.Ram.Span(b.Length));
            else CopyBetween(b.Length,(offset,span)=>gpu!.Read(b.Gpu,offset,span),
                (offset,span)=>storage.Write(id,offset,span));
            if(b.Ram!=null){b.Ram.Dispose();b.Ram=null;ramBytes-=b.Length;}
            else {gpu!.Free(b.Gpu);b.Gpu=0;gpuBytes-=b.Length;}
            b.Storage=id;storageBytes+=b.Length;return true;
        }catch(IOException){if(id!=0)storage.Free(id);return false;}
        catch{if(id!=0)storage.Free(id);throw;}
    }
    private delegate void ReadChunk(int offset,Span<byte> span);
    private delegate void WriteChunk(int offset,ReadOnlySpan<byte> span);
    private void CopyBetween(int length,ReadChunk read,WriteChunk write)
    {
        var staging=ArrayPool<byte>.Shared.Rent(Math.Min(length,options.TransferChunkBytes));
        try{
            for(int offset=0;offset<length;){
                int n=Math.Min(options.TransferChunkBytes,length-offset);
                var span=staging.AsSpan(0,n);read(offset,span);write(offset,span);offset+=n;
            }
        }finally{ArrayPool<byte>.Shared.Return(staging,clearArray:true);}
    }
    internal bool TrySpillToStorage(DmaBuffer b)
    {lock(gate){Check(b);if(!SpillStorage(b))return false;Touch(b);gpu?.Trim();return true;}}
    private void CommitPromotion(DmaBuffer b,ulong id)
    {
        b.Ram!.Dispose();b.Ram=null;b.Gpu=id;
        ramBytes-=b.Length;gpuBytes+=b.Length;Touch(b);
    }
    internal bool TryPromote(DmaBuffer b)
    {
        lock(gate){
            Check(b);if(b.Gpu!=0){Touch(b);return true;}
            if(b.Ram!=null){
                if(!TryCreateGpu(b.Ram.Span(b.Length),out var ramId))return false;
                CommitPromotion(b,ramId);return true;
            }
            if(!TryAllocateGpu(b.Length,out var id))return false;
            try{
                CopyBetween(b.Length,(offset,span)=>storage!.Read(b.Storage,offset,span),
                    (offset,span)=>gpu!.Write(id,offset,span));
                storage!.Free(b.Storage);
            }catch{gpu!.Free(id);gpu.Trim();throw;}
            b.Storage=0;b.Gpu=id;storageBytes-=b.Length;gpuBytes+=b.Length;Touch(b);return true;
        }
    }
    /// <summary>Call periodically or before starting another GPU workload.
    /// Returns remaining logical GPU bytes, including blocks that could not
    /// be demoted within the RAM budget. Unknown telemetry is not zero.</summary>
    public long RebalanceGpu()
    {
        lock(gate){
            CheckOpen();
            if(gpu==null)return 0;
            gpu.Trim();
            var available=gpu.Available;
            if(available!=ulong.MaxValue && available<(ulong)options.GpuHeadroom){
                // Release old allocations until actual budget headroom recovers.
                foreach(var b in objects.Where(x=>x.Gpu!=0).OrderBy(x=>x.LastUse).ToArray()){
                    if(!Demote(b)&&!SpillStorage(b))continue;
                    gpu.Trim();
                    if(gpu.Available>=(ulong)options.GpuHeadroom)break;
                }
            }
            return gpuBytes;
        }
    }
    public HeapStats GetStats()
    {
        lock(gate){CheckOpen();var available=gpu?.Available;
            return new(ramBytes,gpuBytes,objects.Count,available==ulong.MaxValue?null:available){StorageBytes=storageBytes,UsesGpuReadback=UsesGpuReadback};}
    }
    internal void Release(DmaBuffer b)
    {
        lock(gate){
            if(b.Released)return;
            Check(b);
            if(b.Ram!=null){b.Ram.Dispose();b.Ram=null;ramBytes-=b.Length;}
            else if(b.Gpu!=0){gpu!.Free(b.Gpu);b.Gpu=0;gpuBytes-=b.Length;}
            else {storage!.Free(b.Storage);b.Storage=0;storageBytes-=b.Length;}
            b.Released=true;objects.Remove(b);
        }
    }
    public void Dispose()
    {
        lock(gate){
            if(disposed)return;CheckOpen();
            if(objects.Any(x=>x.CpuLeased))throw new InvalidOperationException("Release all CPU leases before disposing the heap");
            // Closing the native context also frees cached slabs and any
            // live GPU handles. RAM blocks retain SafeHandle finalizers.
            foreach(var b in objects){b.Ram?.Dispose();b.Ram=null;b.Gpu=0;b.Storage=0;b.Released=true;}
            objects.Clear();pressureTimer?.Dispose();gpu?.Dispose();storage?.Dispose();arena.Dispose();ramBytes=gpuBytes=storageBytes=0;disposed=true;
        }
    }
}
