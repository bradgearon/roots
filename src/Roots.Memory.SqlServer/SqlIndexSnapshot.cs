using System.Buffers;
using System.Data;
using System.Data.Common;
using System.Diagnostics;
using System.Numerics;
using Roots.Memory;

namespace Roots.Memory.SqlServer;

public enum IndexBackend { Cpu, Automatic, RequireCuda }
public sealed record IndexOptions
{
    public IndexBackend Backend {get;init;}=IndexBackend.Automatic;
    public int CudaDevice {get;init;}
    public int SegmentRows {get;init;}=1<<20;
    public long RamBudget {get;init;}=512L<<20;
    public long GpuBudget {get;init;}=512L<<20;
}
/// <summary>Inclusive signed 64-bit bounds. Full range disables a predicate.
/// NULL, string collation and implicit SQL casts are not supported.</summary>
public readonly record struct IndexRange(long FirstMin,long FirstMax,long SecondMin=long.MinValue,long SecondMax=long.MaxValue)
{
    internal bool Empty=>FirstMin>FirstMax||SecondMin>SecondMax;
    internal bool Matches(long a,long b)=>a>=FirstMin&&a<=FirstMax&&b>=SecondMin&&b<=SecondMax;
}
public readonly record struct ScanStats(long Count,long RowsScanned,int GpuSegments,int CpuSegments,int SkippedSegments,int CoveredSegments,double ElapsedMs);
public sealed record MatchResult(long[] Ids,ScanStats Stats);

/// <summary>Immutable external SQL snapshot. Explicit caller-assigned version,
/// not a database transaction token. All scans and disposal serialize.</summary>
public sealed class SqlIndexSnapshot:IDisposable
{
    private sealed class Segment:IDisposable
    {
        internal readonly IMemoryOwner<long> Ids,A,B;
        internal readonly int Rows;
        internal long MinA,MaxA,MinB,MaxB;
        internal uint GpuId;
        internal Segment(DmaMemoryPool<long> pool,ReadOnlySpan<long> ids,ReadOnlySpan<long> a,ReadOnlySpan<long> b)
        {
            Rows=ids.Length;
            Ids=pool.Rent(Rows);
            try{
                A=pool.Rent(Rows);
                try{B=pool.Rent(Rows);}
                catch{A.Dispose();throw;}
            }catch{Ids.Dispose();throw;}
            ids.CopyTo(Ids.Memory.Span);a.CopyTo(A.Memory.Span);b.CopyTo(B.Memory.Span);
            MinA=MaxA=a[0];MinB=MaxB=b[0];
            for(int i=1;i<Rows;i++){
                MinA=Math.Min(MinA,a[i]);MaxA=Math.Max(MaxA,a[i]);
                MinB=Math.Min(MinB,b[i]);MaxB=Math.Max(MaxB,b[i]);
            }
        }
        internal bool Skip(IndexRange r)=>r.FirstMax<MinA||r.FirstMin>MaxA||r.SecondMax<MinB||r.SecondMin>MaxB;
        internal bool Covered(IndexRange r)=>r.FirstMin<=MinA&&r.FirstMax>=MaxA&&r.SecondMin<=MinB&&r.SecondMax>=MaxB;
        public void Dispose(){Ids.Dispose();A.Dispose();B.Dispose();}
    }
    private readonly object gate=new();
    private readonly DmaMemoryPool<long> pool;
    private readonly GpuIndex? gpu;
    private readonly IndexOptions options;
    private readonly List<Segment> segments=[];
    private bool disposed;
    public string Version {get;}
    public long Rows {get;private set;}
    public bool CudaEnabled=>gpu!=null;
    public string? GpuUnavailableReason {get;}
    public long LogicalRamBytes=>checked(Rows*24);
    public long LogicalGpuColumnBytes=>gpu==null?0:checked(Rows*16);
    private SqlIndexSnapshot(string version,IndexOptions? configuration)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(version);
        Version=version;options=configuration??new();
        if(!Enum.IsDefined(options.Backend)||options.CudaDevice<0||options.SegmentRows<=0||
           options.SegmentRows>1<<24||options.RamBudget<24||options.GpuBudget<0||
           (options.Backend==IndexBackend.RequireCuda&&options.GpuBudget==0))
            throw new ArgumentOutOfRangeException(nameof(configuration));
        // Separate, bounded native CPU memory pool. The managed owners never migrate.
        pool=new DmaMemoryPool<long>(options.RamBudget,Math.Min(16<<20,options.SegmentRows*8));
        if(options.Backend==IndexBackend.Cpu||options.GpuBudget==0)return;
        try{gpu=GpuIndex.Open(options.CudaDevice,options.GpuBudget,options.SegmentRows);}
        catch(Exception e) when(options.Backend==IndexBackend.Automatic&&
            (e is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException or InvalidOperationException))
        {GpuUnavailableReason=e.Message;}
        catch{pool.Dispose();throw;}
    }
    private void Add(ReadOnlySpan<long> ids,ReadOnlySpan<long> a,ReadOnlySpan<long> b)
    {
        if(ids.IsEmpty||ids.Length!=a.Length||ids.Length!=b.Length||ids.Length>options.SegmentRows)
            throw new ArgumentException("Segment geometry");
        if(ids.Length>(options.RamBudget-LogicalRamBytes)/24)throw new OutOfMemoryException("Index RAM budget");
        var s=new Segment(pool,ids,a,b);
        try{
            if(gpu!=null)s.GpuId=gpu.Add(s.A.Memory.Span,s.B.Memory.Span);
            segments.Add(s);Rows=checked(Rows+s.Rows);
        }catch{s.Dispose();throw;}
    }
    public static SqlIndexSnapshot Create(string version,ReadOnlySpan<long> ids,ReadOnlySpan<long> first,ReadOnlySpan<long> second,IndexOptions? options=null)
    {
        if(ids.Length!=first.Length||ids.Length!=second.Length)throw new ArgumentException("Column lengths differ");
        var index=new SqlIndexSnapshot(version,options);
        try{
            for(int offset=0;offset<ids.Length;){
                int n=Math.Min(index.options.SegmentRows,ids.Length-offset);
                index.Add(ids.Slice(offset,n),first.Slice(offset,n),second.Slice(offset,n));offset+=n;
            }
            return index;
        }catch{index.Dispose();throw;}
    }
    /// <summary>Loads a trusted parameterized SELECT from an already-open connection.
    /// Exactly three nonnullable BIGINT columns: row ID, first key, second key.
    /// Owns its SNAPSHOT or SERIALIZABLE transaction; does not close connection.
    /// The supplied version identifies this snapshot only, not future SQL state.</summary>
    public static async Task<SqlIndexSnapshot> LoadAsync(DbConnection connection,string select,string version,
        IndexOptions? options=null,Action<DbCommand>? configure=null,
        IsolationLevel isolation=IsolationLevel.Snapshot,CancellationToken cancellationToken=default)
    {
        ArgumentNullException.ThrowIfNull(connection);ArgumentException.ThrowIfNullOrWhiteSpace(select);
        if(connection.State!=ConnectionState.Open)throw new InvalidOperationException("Open connection required");
        if(isolation!=IsolationLevel.Snapshot&&isolation!=IsolationLevel.Serializable)
            throw new ArgumentOutOfRangeException(nameof(isolation));
        var index=new SqlIndexSnapshot(version,options);
        try{
            await using var tx=await connection.BeginTransactionAsync(isolation,cancellationToken).ConfigureAwait(false);
            await using var cmd=connection.CreateCommand();cmd.Transaction=tx;cmd.CommandText=select;cmd.CommandType=CommandType.Text;
            configure?.Invoke(cmd);
            if(!ReferenceEquals(cmd.Connection,connection)||!ReferenceEquals(cmd.Transaction,tx)||cmd.CommandType!=CommandType.Text)
                throw new InvalidOperationException("Configuration must preserve snapshot transaction and command type");
            int cap=index.options.SegmentRows;
            // Bounded transient SQL read buffer; distinct from the native RAM budget.
            var ids=new long[cap];var a=new long[cap];var b=new long[cap];int n=0;
            await using(var reader=await cmd.ExecuteReaderAsync(CommandBehavior.SequentialAccess,cancellationToken).ConfigureAwait(false)){
                if(reader.FieldCount!=3)throw new InvalidDataException("Expected exactly three BIGINT columns");
                for(int i=0;i<3;i++)if(reader.GetFieldType(i)!=typeof(long))
                    throw new InvalidDataException("Expected BIGINT columns");
                while(await reader.ReadAsync(cancellationToken).ConfigureAwait(false)){
                    // Read in ordinal order (SequentialAccess).
                    if(reader.IsDBNull(0))throw new InvalidDataException("NULL row ID");
                    ids[n]=reader.GetInt64(0);
                    if(reader.IsDBNull(1))throw new InvalidDataException("NULL first key");
                    a[n]=reader.GetInt64(1);
                    if(reader.IsDBNull(2))throw new InvalidDataException("NULL second key");
                    b[n]=reader.GetInt64(2);
                    if(++n==cap){index.Add(ids,a,b);n=0;}
                }
                if(n>0)index.Add(ids.AsSpan(0,n),a.AsSpan(0,n),b.AsSpan(0,n));
                if(await reader.NextResultAsync(cancellationToken).ConfigureAwait(false))
                    throw new InvalidDataException("Multiple result sets are not supported");
            }
            await tx.CommitAsync(cancellationToken).ConfigureAwait(false);
            return index;
        }catch{index.Dispose();throw;}
    }
    private void Check(string requiredVersion)
    {
        ObjectDisposedException.ThrowIf(disposed,this);
        if(!string.Equals(Version,requiredVersion,StringComparison.Ordinal))
            throw new InvalidOperationException("Requested snapshot version is not loaded; use SQL Server or refresh");
    }
    public ScanStats Count(IndexRange range,string requiredVersion,bool forceCpu=false)
    {lock(gate){Check(requiredVersion);return Scan(range,forceCpu,null,0);}}
    public MatchResult Select(IndexRange range,string requiredVersion,int maxResults,bool forceCpu=false)
    {
        if(maxResults<0)throw new ArgumentOutOfRangeException(nameof(maxResults));
        lock(gate){
            Check(requiredVersion);
            var result=new List<long>(Math.Min(maxResults,4096));
            var stats=Scan(range,forceCpu,result,maxResults);
            return new(result.ToArray(),stats);
        }
    }
    private static long CpuCount(ReadOnlySpan<long> a,ReadOnlySpan<long> b,IndexRange r)
    {
        int i=0;long count=0;
        if(Vector.IsHardwareAccelerated){
            int lanes=Vector<long>.Count;
            var al=new Vector<long>(r.FirstMin);var ah=new Vector<long>(r.FirstMax);
            var bl=new Vector<long>(r.SecondMin);var bh=new Vector<long>(r.SecondMax);
            for(;i<=a.Length-lanes;i+=lanes){
                var av=new Vector<long>(a.Slice(i,lanes));var bv=new Vector<long>(b.Slice(i,lanes));
                var mask=Vector.GreaterThanOrEqual(av,al)&Vector.LessThanOrEqual(av,ah)&
                    Vector.GreaterThanOrEqual(bv,bl)&Vector.LessThanOrEqual(bv,bh);
                count-=Vector.Sum(mask);
            }
        }
        for(;i<a.Length;i++)if(r.Matches(a[i],b[i]))count++;
        return count;
    }
    private ScanStats Scan(IndexRange range,bool forceCpu,List<long>? output,int maxResults)
    {
        var sw=Stopwatch.StartNew();long count=0,scanned=0;
        int g=0,c=0,skip=0,cover=0;
        foreach(var s in segments){
            if(range.Empty||s.Skip(range)){skip++;continue;}
            if(s.Covered(range)){
                cover++;count+=s.Rows;
                if(output!=null){CheckLimit(output.Count,s.Rows,maxResults);foreach(long id in s.Ids.Memory.Span)output.Add(id);}
                continue;
            }
            scanned+=s.Rows;
            if(gpu!=null&&!forceCpu){
                g++;
                if(output==null){count+=gpu.Scan(s.GpuId,range,Span<uint>.Empty);continue;}
                int words=(s.Rows+31)/32;
                var bitmap=ArrayPool<uint>.Shared.Rent(words);
                try{
                    long n=gpu.Scan(s.GpuId,range,bitmap.AsSpan(0,words));
                    CheckLimit(output.Count,n,maxResults);
                    int before=output.Count;
                    for(int w=0;w<words;w++){
                        uint word=bitmap[w];
                        while(word!=0){
                            int row=w*32+BitOperations.TrailingZeroCount(word);
                            if(row>=s.Rows)throw new InvalidDataException("GPU bitmap tail");
                            output.Add(s.Ids.Memory.Span[row]);word&=word-1;
                        }
                    }
                    if(output.Count-before!=n)throw new InvalidDataException("GPU count/bitmap mismatch");
                    count+=n;
                }finally{ArrayPool<uint>.Shared.Return(bitmap,clearArray:true);}
            }else{
                c++;
                if(output==null){count+=CpuCount(s.A.Memory.Span,s.B.Memory.Span,range);continue;}
                for(int i=0;i<s.Rows;i++)if(range.Matches(s.A.Memory.Span[i],s.B.Memory.Span[i])){
                    CheckLimit(output.Count,1,maxResults);output.Add(s.Ids.Memory.Span[i]);count++;
                }
            }
        }
        return new(count,scanned,g,c,skip,cover,sw.Elapsed.TotalMilliseconds);
    }
    private static void CheckLimit(int existing,long additional,int cap)
    {if(additional>cap-existing)throw new InvalidOperationException("Match result limit exceeded; use Count or narrower bounds");}
    public void Dispose()
    {
        lock(gate){
            if(disposed)return;disposed=true;
            gpu?.Dispose();foreach(var s in segments)s.Dispose();segments.Clear();pool.Dispose();
        }
    }
}
