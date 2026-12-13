using Roots.Memory.SqlServer;
using System.Diagnostics;
static void Require(bool ok,string message){if(!ok)throw new Exception(message);}
static void Throws<T>(Action action) where T:Exception{try{action();}catch(T){return;}throw new Exception("Expected "+typeof(T).Name);}
bool gpu=args.Contains("--gpu");
int rows=1000003;
int position=Array.IndexOf(args,"--rows");
if(position>=0)rows=int.Parse(args[position+1]);
if(rows<3||rows>100_000_000)throw new ArgumentOutOfRangeException(nameof(rows));
var ids=new long[rows];var a=new long[rows];var b=new long[rows];
for(int i=0;i<rows;i++){ids[i]=i+100L;a[i]=i%1009-504;b[i]=i%239-119;}
a[0]=long.MinValue;b[0]=long.MaxValue;a[^1]=long.MaxValue;b[^1]=long.MinValue;
const string version="test-v1";
var sw=Stopwatch.StartNew();
using var index=SqlIndexSnapshot.Create(version,ids,a,b,new IndexOptions{
    Backend=gpu?IndexBackend.RequireCuda:IndexBackend.Cpu,
    SegmentRows=262147,RamBudget=Math.Max(64L<<20,rows*24L+(32L<<20)),
    GpuBudget=Math.Max(64L<<20,rows*16L+(32L<<20))
});
Console.WriteLine($"build_ms={sw.Elapsed.TotalMilliseconds:F3} rows={rows} cuda={index.CudaEnabled} ram={index.LogicalRamBytes} gpu_columns={index.LogicalGpuColumnBytes}");
var predicates=new[]{
    new IndexRange(-5,5,-10,10),new IndexRange(long.MinValue,long.MinValue),
    new IndexRange(long.MaxValue,long.MaxValue),new IndexRange(9,2),
    new IndexRange(long.MinValue,long.MaxValue),new IndexRange(100000,200000),
    new IndexRange(-300,300,-50,50)
};
foreach(var p in predicates){
    var expected=new List<long>();
    for(int i=0;i<rows;i++)if(a[i]>=p.FirstMin&&a[i]<=p.FirstMax&&b[i]>=p.SecondMin&&b[i]<=p.SecondMax)expected.Add(ids[i]);
    var cpu=index.Count(p,version,true);var actual=index.Count(p,version);
    Require(actual.Count==expected.Count&&cpu.Count==expected.Count,"count");
    var result=index.Select(p,version,rows);
    Require(result.Ids.SequenceEqual(expected),"ordered bitmap matches");
    Require(index.Select(p,version,rows,true).Ids.SequenceEqual(expected),"CPU matches");
    if(expected.Count>0)Throws<InvalidOperationException>(()=>index.Select(p,version,expected.Count-1));
    Console.WriteLine($"count={actual.Count} scanned={actual.RowsScanned} gpu_segments={actual.GpuSegments} cpu_ms={cpu.ElapsedMs:F3} route_ms={actual.ElapsedMs:F3}");
}
Throws<InvalidOperationException>(()=>index.Count(predicates[0],"stale"));
if(gpu)Require(index.Count(predicates[0],version).GpuSegments>0,"GPU actually scanned");
var query=predicates[0];
for(int i=0;i<3;i++){index.Count(query,version,true);index.Count(query,version);}
const int repeat=20;
sw.Restart();for(int i=0;i<repeat;i++)index.Count(query,version,true);
double cpuMs=sw.Elapsed.TotalMilliseconds/repeat;
sw.Restart();for(int i=0;i<repeat;i++)index.Count(query,version);
double routeMs=sw.Elapsed.TotalMilliseconds/repeat;
Console.WriteLine($"resident count CPU={cpuMs:F3} ms route={routeMs:F3} ms speedup={cpuMs/routeMs:F2}x");
using var empty=SqlIndexSnapshot.Create("empty",[],[],[],new IndexOptions{Backend=IndexBackend.Cpu});
Require(empty.Count(query,"empty").Count==0,"empty");
Throws<OutOfMemoryException>(()=>SqlIndexSnapshot.Create("budget",ids.AsSpan(0,3),a.AsSpan(0,3),b.AsSpan(0,3),
    new IndexOptions{Backend=IndexBackend.Cpu,RamBudget=24,SegmentRows=3}));
using(var automatic=SqlIndexSnapshot.Create("automatic",ids.AsSpan(0,3),a.AsSpan(0,3),b.AsSpan(0,3),
    new IndexOptions{Backend=IndexBackend.Automatic,GpuBudget=0,SegmentRows=3})){
    Require(!automatic.CudaEnabled,"GPU disabled");
    Require(automatic.Count(new IndexRange(long.MinValue,long.MaxValue),"automatic").Count==3,"automatic CPU route");
}
Console.WriteLine("SQL external index checks passed");
