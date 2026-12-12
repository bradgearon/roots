using Roots.Memory;
using System.Diagnostics;
using System.Buffers;
static void Require(bool condition,string message) {if(!condition)throw new Exception(message);}
static void Throws<T>(Action action) where T:Exception {try{action();}catch(T){return;}throw new Exception("Expected "+typeof(T).Name);}
bool physical=args.Contains("--gpu");
using var heap=new DmaHeap(new HeapOptions {
    RamBudget=128L<<20,VramBudget=physical?128L<<20:0,
    SlabBytes=16<<20,GpuHeadroom=64L<<20,RequireGpu=physical
});
using(var b=heap.Allocate(2<<20)){
    byte[] expected=new byte[b.Length];new Random(123).NextBytes(expected);
    b.Write(0,expected);
    Require(b.TryPromote()==physical,"promotion result");
    byte[] actual=new byte[b.Length];b.Read(0,actual);
    Require(actual.SequenceEqual(expected),"round trip");
    b.WithCpuSpan(span=>span[0]=17);
    Require(b.Tier==MemoryTier.Ram,"CPU lease demotes");
    b.Read(0,actual);Require(actual[0]==17,"lease write");
    Throws<ArgumentOutOfRangeException>(()=>b.Read(b.Length,actual));
    b.WithCpuSpan(_=>Throws<InvalidOperationException>(()=>heap.Allocate(1)));
    if(physical){Require(b.TryPromote(),"second promotion");Require(heap.TrimGpuTo(0)==0,"trim");}
}
Require(heap.GetStats().Objects==0,"release");
using(var stored=heap.Store(new byte[]{9,8,7},physical)){
    Require(stored.Tier==(physical?MemoryTier.Gpu:MemoryTier.Ram),"direct store tier");
    var check=new byte[3];stored.Read(0,check);Require(check.SequenceEqual(new byte[]{9,8,7}),"direct store");
}
using(var small=new DmaHeap(new HeapOptions{RamBudget=4})){
    using var stored=small.Store(new byte[]{1,2,3,4});
    Throws<OutOfMemoryException>(()=>small.Allocate(1));
    Require(small.GetStats().RamBytes==4,"RAM accounting");
}
if(physical){
    using var spill=new DmaHeap(new HeapOptions{
        RamBudget=2<<20,VramBudget=64L<<20,SlabBytes=16<<20,
        GpuHeadroom=64L<<20,RequireGpu=true
    });
    using var first=spill.Allocate(2<<20);first.WithCpuSpan(x=>x[0]=123);
    using var second=spill.Allocate(2<<20);
    Require(first.Tier==MemoryTier.Gpu,"RAM pressure spill");
    var result=new byte[1];first.Read(0,result);Require(result[0]==123,"spill preserves bytes");
    Require(!first.TryDemote(),"RAM full");
    second.Dispose();Require(first.TryDemote(),"demote after RAM release");
}
using var http=new HttpClient();
var ingress=new DmaHttpClient(http,heap);
byte[] payload=new byte[3_000_007];new Random(456).NextBytes(payload);
using(var stream=new MemoryStream(payload))
using(var received=await ingress.ReceiveAsync(stream,payload.Length,physical,1<<20)){
    Require(received.Length==payload.Length,"payload length");
    int offset=0;
    foreach(var b in received.Segments){
        byte[] read=new byte[b.Length];b.Read(0,read);
        Require(read.AsSpan().SequenceEqual(payload.AsSpan(offset,b.Length)),"payload data");offset+=read.Length;
    }
}
using(var stream=new MemoryStream(payload)){
    try {using var bad=await ingress.ReceiveAsync(stream,payload.Length-1,physical,1<<20);throw new Exception("limit not enforced");}
    catch(IOException){}
}
Require(heap.GetStats().Objects==0,"rollback");
using(var stream=new MemoryStream(payload))
using(var received=await ingress.ReceiveAsync(stream,payload.Length,false,65536,pipeline:false)){
    Require(received.Length==payload.Length,"single-buffer ingress");
    int offset=0;
    foreach(var b in received.Segments){
        var data=new byte[b.Length];b.Read(0,data);
        Require(data.AsSpan().SequenceEqual(payload.AsSpan(offset,data.Length)),"single-buffer data");
        offset+=data.Length;
    }
}
using(var bounded=new DmaHeap(new HeapOptions{RamBudget=1024,RamSlabBytes=1024})){
    var reader=new DmaHttpClient(http,bounded);
    using var stream=new MemoryStream(payload);
    try{using var fail=await reader.ReceiveAsync(stream,payload.Length,false,1024);throw new Exception("budget not enforced");}
    catch(OutOfMemoryException){}
    Require(bounded.GetStats().Objects==0,"pipeline rollback on heap failure");
}

using(var cts=new CancellationTokenSource()){
    cts.Cancel();using var stream=new MemoryStream(payload);
    try{using var ignored=await ingress.ReceiveAsync(stream,payload.Length,false,cancellationToken:cts.Token);throw new Exception("cancellation not enforced");}
    catch(OperationCanceledException){}
}
Require(heap.GetStats().Objects==0,"cancel rollback");
using(var pooledHeap=new DmaHeap(new HeapOptions{RamBudget=8<<20,RamSlabBytes=4<<20})){
    using(var a=pooledHeap.Allocate(1024)){
        a.WithCpuSpan(s=>s.Fill(77));
        Require(pooledHeap.RamReservedBytes==4<<20,"slab reserved");
    }
    using(var b=pooledHeap.Allocate(1024)){
        b.WithCpuSpan(s=>Require(s.IndexOfAnyExcept((byte)0)<0,"reused slice cleared"));
        Require(pooledHeap.TrimRam()==0,"live slab retained");
    }
    Require(pooledHeap.TrimRam()==4<<20,"empty slab trimmed");
}
using(var pool=new DmaMemoryPool<int>(budget:4096,slabBytes:4096)){
    using var owner=pool.Rent(16);
    owner.Memory.Span.Fill(123);
    using(var pin=owner.Memory.Pin()){
        owner.Dispose();
        Require(pool.Trim()==0,"pin retains slab");
    }
    Require(pool.Trim()==4096,"unpin releases disposed owner");
    using var again=pool.Rent(16);
    Require(again.Memory.Span.IndexOfAnyExcept(0)<0,"pool clears reused storage");
    pool.Dispose();
    Require(again.Memory.Length==16,"existing owner survives pool close");
    Throws<ObjectDisposedException>(()=>pool.Rent(1));
}
using(var concurrent=new DmaHeap(new HeapOptions{RamBudget=4<<20})){
    using var a=concurrent.Allocate(1024);
    using var b=concurrent.Allocate(1024);
    using var started=new ManualResetEventSlim();
    using var finish=new ManualResetEventSlim();
    var worker=Task.Run(()=>a.WithCpuSpan(span=>{
        started.Set();
        if(!finish.Wait(TimeSpan.FromSeconds(5)))throw new Exception("lease wait timed out");
        span[0]=19;
    }));
    try{
        Require(started.Wait(TimeSpan.FromSeconds(5)),"lease starts");
        b.WithCpuSpan(span=>span[0]=23);
        Throws<InvalidOperationException>(()=>a.Dispose());
        Throws<InvalidOperationException>(()=>concurrent.Dispose());
    }finally{finish.Set();await worker;}
    var read=new byte[1];a.Read(0,read);Require(read[0]==19,"parallel CPU lease");
    b.Read(0,read);Require(read[0]==23,"independent lease");
}
if(args.Contains("--storage")){
    var directory=Path.Combine(Path.GetTempPath(),"roots-memory-check-"+Guid.NewGuid().ToString("N"));
    try{
        using(var tiers=new DmaHeap(new HeapOptions{
            RamBudget=1<<20,RamSlabBytes=1<<20,StorageBudget=4<<20,StorageDirectory=directory,
            VramBudget=physical?128L<<20:0,SlabBytes=16<<20,GpuHeadroom=64L<<20,RequireGpu=physical,
            GpuPressureInterval=TimeSpan.Zero
        })){
            var expected=new byte[1<<20];new Random(789).NextBytes(expected);
            using var cold=tiers.Store(expected,false);
            if(physical)Require(cold.TryPromote(),"GPU before storage");
            Require(cold.TrySpillToStorage(),"storage migration");
            Require(cold.Tier==MemoryTier.Storage&&tiers.GetStats().StorageBytes==expected.Length,"storage accounting");
            using var hot=tiers.Allocate(expected.Length);
            Require(!cold.TryDemote(),"no RAM for demotion");
            var actual=new byte[expected.Length];cold.Read(0,actual);
            Require(actual.SequenceEqual(expected),"storage preserves bytes");
            cold.Write(1,new byte[]{42});expected[1]=42;
            if(physical){Require(cold.TryPromote(),"storage to GPU");Require(tiers.TrimGpuTo(0)==0,"GPU eviction with full RAM");}
            hot.Dispose();Require(cold.TryDemote(),"storage to RAM");
            cold.Read(0,actual);Require(actual.SequenceEqual(expected),"storage round trip");
            if(!physical){
                using var other=tiers.Allocate(expected.Length);
                Require(cold.Tier==MemoryTier.Storage,"automatic RAM spill");
                cold.Dispose();Require(tiers.GetStats().StorageBytes==0,"explicit storage release");
            }
        }
        Require(!Directory.EnumerateFiles(directory).Any(),"temporary backing removed");
    }finally{if(Directory.Exists(directory))Directory.Delete(directory,true);}
    Console.WriteLine("Storage migration checks passed");
}
if(physical&&OperatingSystem.IsWindows()){
    string fixture=Path.Combine(Path.GetTempPath(),"roots-ingress-"+Guid.NewGuid().ToString("N")+".bin");
    try{
        foreach(int length in new[]{8<<20,(1<<20)+3}){
            var expected=new byte[length];new Random(891).NextBytes(expected);File.WriteAllBytes(fixture,expected);
            using var loaded=heap.TryLoadGpuFile(fixture,out var metrics)??throw new Exception("GPU file admission failed");
            Require(loaded.Tier==MemoryTier.Gpu&&loaded.Length==length,"file ingress residency");
            Require(metrics.Bytes==length&&metrics.UnbufferedBytes+metrics.BufferedBytes==length,"file ingress accounting");
            var actual=new byte[length];loaded.Read(0,actual);Require(actual.SequenceEqual(expected),"file ingress bytes");
            if(length%4!=0)Require(metrics.Mode==GpuFileIngressMode.StagedMappedCopy,"unaligned file fallback");
            Console.WriteLine($"file ingress: mode={metrics.Mode} bytes={metrics.Bytes} GPU-copy={metrics.GpuCopyBytes} submissions={metrics.GpuSubmissions} ingress_ms={metrics.IngressMs:F3} staging={metrics.RetainedStagingBytes}");
            heap.TrimFileIngress();loaded.Read(0,actual);Require(actual.SequenceEqual(expected),"trim preserves GPU object");
        }
    }finally{File.Delete(fixture);}
    Console.WriteLine($"GPU-command readback enabled: {heap.UsesGpuReadback}");
}
var sw=Stopwatch.StartNew();
const int count=100, size=1<<20;
for(int i=0;i<count;i++){using var b=heap.Allocate(size);b.Write(0,payload.AsSpan(0,size));}
Console.WriteLine($"heap allocate+copy+free: {sw.Elapsed.TotalMilliseconds:F2} ms");
sw.Restart();
for(int i=0;i<count;i++){var a=ArrayPool<byte>.Shared.Rent(size);try{payload.AsSpan(0,size).CopyTo(a);}finally{ArrayPool<byte>.Shared.Return(a);}}
Console.WriteLine($"ArrayPool rent+copy+return (no zeroing): {sw.Elapsed.TotalMilliseconds:F2} ms");
sw.Restart();
for(int j=0;j<count;j++){using var b=heap.Store(payload.AsSpan(0,size),false);}
Console.WriteLine($"heap store+free (full overwrite): {sw.Elapsed.TotalMilliseconds:F2} ms");
sw.Restart();
for(int j=0;j<count;j++){var a=ArrayPool<byte>.Shared.Rent(size);try{a.AsSpan(0,size).Clear();payload.AsSpan(0,size).CopyTo(a);}finally{ArrayPool<byte>.Shared.Return(a);}}
Console.WriteLine($"ArrayPool rent+zero+copy+return: {sw.Elapsed.TotalMilliseconds:F2} ms");
Console.WriteLine(physical?"Vulkan mapped round-trip passed (not independent GPU readback or NIC DMA)":"RAM and bounded ingress checks passed");
