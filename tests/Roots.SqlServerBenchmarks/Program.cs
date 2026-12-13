using Microsoft.Data.SqlClient;
using Roots.Memory.SqlServer;
using System.Data;
using System.Diagnostics;

string connectionString=Environment.GetEnvironmentVariable("ROOTS_SQL_BENCH_CONNECTION")
    ?? throw new InvalidOperationException("Set ROOTS_SQL_BENCH_CONNECTION to a disposable benchmark database");
int rows=1_000_000;
int p=Array.IndexOf(args,"--rows");if(p>=0)rows=int.Parse(args[p+1]);
if(rows<1||rows>10_000_000)throw new ArgumentOutOfRangeException(nameof(rows));
bool gpu=args.Contains("--gpu");
await using var cn=new SqlConnection(connectionString);
await cn.OpenAsync();
async Task Execute(string sql,bool size=false){
    await using var cmd=new SqlCommand(sql,cn){CommandTimeout=600};
    if(size)cmd.Parameters.Add("@rows",SqlDbType.Int).Value=rows;
    await cmd.ExecuteNonQueryAsync();
}
// Session-scoped synthetic tables only; no permanent database objects.
await Execute("""
    WITH digits(n) AS (SELECT n FROM (VALUES(0),(1),(2),(3),(4),(5),(6),(7),(8),(9)) d(n)),
    seq AS (SELECT TOP (@rows) ROW_NUMBER() OVER (ORDER BY (SELECT NULL)) AS Id
            FROM digits a CROSS JOIN digits b CROSS JOIN digits c CROSS JOIN digits d
            CROSS JOIN digits e CROSS JOIN digits f CROSS JOIN digits g)
    SELECT CAST(Id AS bigint) AS Id, CAST(Id % 1009 - 504 AS bigint) AS A,
           CAST(Id % 239 - 119 AS bigint) AS B
    INTO #RootsRow FROM seq;
    CREATE UNIQUE CLUSTERED INDEX IX_RootsRow ON #RootsRow(Id);
    SELECT Id,A,B INTO #RootsColumn FROM #RootsRow;
    CREATE CLUSTERED COLUMNSTORE INDEX IX_RootsColumn ON #RootsColumn;
    """,true);
const string version="isolated-fixture-v1";
var bounds=new IndexRange(-5,5,-10,10);
var sw=Stopwatch.StartNew();
using var index=await SqlIndexSnapshot.LoadAsync(cn,"SELECT Id,A,B FROM #RootsRow ORDER BY Id",version,
    new IndexOptions{Backend=gpu?IndexBackend.RequireCuda:IndexBackend.Cpu,
        RamBudget=Math.Max(128L<<20,rows*24L+(64L<<20)),
        GpuBudget=Math.Max(64L<<20,rows*16L+(32L<<20))},
    isolation:IsolationLevel.Serializable);
Console.WriteLine($"snapshot_build_ms={sw.Elapsed.TotalMilliseconds:F3} rows={index.Rows} cuda={index.CudaEnabled}");
if(index.Rows!=rows)throw new Exception("fixture row count mismatch");
async Task<long> SqlCount(string table){
    // Only constant internally generated table names are supplied.
    await using var cmd=new SqlCommand($"SELECT COUNT_BIG(*) FROM {table} WHERE A BETWEEN @al AND @ah AND B BETWEEN @bl AND @bh",cn);
    cmd.Parameters.Add("@al",SqlDbType.BigInt).Value=bounds.FirstMin;
    cmd.Parameters.Add("@ah",SqlDbType.BigInt).Value=bounds.FirstMax;
    cmd.Parameters.Add("@bl",SqlDbType.BigInt).Value=bounds.SecondMin;
    cmd.Parameters.Add("@bh",SqlDbType.BigInt).Value=bounds.SecondMax;
    return (long)(await cmd.ExecuteScalarAsync())!;
}
long expected=await SqlCount("#RootsRow");
if(await SqlCount("#RootsColumn")!=expected||index.Count(bounds,version,true).Count!=expected||
    index.Count(bounds,version).Count!=expected)throw new Exception("SQL/CPU/GPU mismatch");
const int repeats=10;
async Task Measure(string name,Func<Task<long>> operation){
    for(int i=0;i<3;i++)if(await operation()!=expected)throw new Exception("warmup mismatch");
    var times=new double[repeats];
    for(int i=0;i<repeats;i++){
        var watch=Stopwatch.StartNew();long result=await operation();
        times[i]=watch.Elapsed.TotalMilliseconds;
        if(result!=expected)throw new Exception("result mismatch");
    }
    Array.Sort(times);
    Console.WriteLine($"{name}: median_ms={(times[4]+times[5])/2:F3} min_ms={times[0]:F3} count={expected}");
}
await Measure("SQL rowstore scan (client round-trip)",()=>SqlCount("#RootsRow"));
await Measure("SQL columnstore scan (client round-trip)",()=>SqlCount("#RootsColumn"));
await Measure("Roots resident CPU",()=>Task.FromResult(index.Count(bounds,version,true).Count));
await Measure("Roots selected resident route",()=>Task.FromResult(index.Count(bounds,version).Count));
await Execute("CREATE NONCLUSTERED INDEX IX_RootsPredicate ON #RootsRow(A,B);");
await Measure("SQL rowstore covering predicate index",()=>SqlCount("#RootsRow"));
Console.WriteLine("SQL Server benchmark checks passed");
