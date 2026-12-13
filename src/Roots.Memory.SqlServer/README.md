# Roots.Memory.SqlServer (experimental)

External immutable secondary column index for SQL Server / .NET 9. SQL Server
remains authoritative. This is not a SQL Server engine plugin, transaction
manager, transparent query interceptor, CDC service, or general SQL compiler.

Native CUDA uses the latest memory-fabric driver context, provider and scoped
allocation bindings. Signed 64-bit inclusive predicates on two columns,
conjoined, with counts and compact bitmaps. Only 8 bytes of count result per
scanned segment, or one bit per row for selection. CPU IDs and reference columns
are stored in Roots.Memory.DmaMemoryPool<long>. Segment min/max metadata skips
disjoint segments or counts fully covered ones without scanning. SIMD CPU
reference path and explicit CPU-only configuration. GPU columns remain resident
for the lifetime of the snapshot. No implicit CPU replay after a submitted
GPU error. Automatic mode falls back only if native initialization fails.

```csharp
using Roots.Memory.SqlServer;
// connection is an open Microsoft.Data.SqlClient.SqlConnection.
using var index = await SqlIndexSnapshot.LoadAsync(
    connection,
    """
    SELECT CAST(Id AS bigint), CAST(Status AS bigint),
           DATEDIFF_BIG(second, '19700101', CreatedDate)
    FROM dbo.Encounters
    WHERE Status IS NOT NULL AND CreatedDate IS NOT NULL
    """,
    version: "encounters-export-v1",
    options: new IndexOptions {
        Backend = IndexBackend.Automatic,
        RamBudget = 4L << 30, GpuBudget = 4L << 30
    });
var bounds = new IndexRange(2, 2, 1767225600, long.MaxValue);
var count = index.Count(bounds, "encounters-export-v1");
var matches = index.Select(bounds, "encounters-export-v1", maxResults: 100000);
```

The caller must use trusted SELECT text and parameters (configure callback).
The loader owns a SNAPSHOT transaction by default; SQL Server must have
ALLOW_SNAPSHOT_ISOLATION enabled. Explicit SERIALIZABLE is available but may
block writers. No dirty reads. The query must return exactly three non-null
BIGINT columns, row ID plus two keys. No NULL semantics or automatic type
coercion. Caller chooses deterministic conversion (e.g. timestamp units and
timezone), uniqueness requirements, and authorization. Match output preserves
snapshot input order, including duplicate row IDs; SQL ordering requires an
explicit ORDER BY in the source query if relevant.

Version is a caller label, NOT proof of live SQL freshness. Use only for
snapshot-tolerant workloads. For current transactional results, run SQL Server.
Refreshing requires building a new index and atomically swapping ownership;
never reuse an old version for new data. Keep the database's own indexes.
No automatic CDC or change tracking yet. Do not construct SQL from untrusted text.
Use separate indexes for distinct tenant/access scopes; this library does not
implement SQL row-level security, authorization or encryption.

RAM logical payload is 24 bytes/row, plus bounded slab overhead, transient
SQL reader arrays, and output arrays. GPU logical payload is 16 bytes/row
plus reusable bitmap and count scratch; the native fabric enforces GpuBudget.
VRAM is dedicated to the snapshot, not the Vulkan DmaHeap pressure monitor.
GPU allocations can fail when other applications consume memory. Automatic
mode does not silently drop GPU columns halfway through a load. No storage
spill, CUDA/Vulkan interop, multi-GPU, range-tree, joins or GROUP BY yet.
Use maxResults to bound result materialization; large counts need no ID copies.

## Build and test

```powershell
cmake -S native/sql-index -B build/sql-index
cmake --build build/sql-index --config Release
$env:PATH = "$(Resolve-Path build/sql-index/Release);$env:PATH"
dotnet run --project tests/Roots.SqlIndexChecks -c Release -- --gpu --rows 10000003
```

Native build requires CUDA Toolkit headers/driver import library and a recent
NVIDIA driver supporting PTX 7.0 (sm_70+). No nvcc, cuBLAS, cudart, Vulkan or
SQL Server installation is required for the synthetic benchmark. CPU test:
`dotnet run --project tests/Roots.SqlIndexChecks -c Release`.

```powershell
dotnet pack src/Roots.Memory -c Release -o artifacts/nuget
dotnet pack src/Roots.Memory.SqlServer -c Release -o artifacts/nuget -p:RootsSqlNativeRid=win-x64 -p:RootsSqlNativeLibrary="$(Resolve-Path build/sql-index/Release/roots_sql_index.dll)"
```

Local package source must contain both packages. Linux build uses CMake and
libroots_sql_index.so, RID linux-x64. GPU qualification and real SQL Server
rowstore/columnstore comparisons must be performed independently. Synthetic
resident scans exclude snapshot load time and SQL query/network overhead.

## Actual SQL Server comparison

Use a disposable benchmark database (the harness creates only connection-local
temporary tables but can consume substantial tempdb space). Set the connection
string in the environment; do not commit credentials. The test compares identical
COUNT_BIG predicates on a clustered rowstore, clustered columnstore and a
covering predicate index, plus the resident CPU/CUDA paths. It checks identical
counts, records snapshot build time separately, warms each route and reports
median/minimum of ten operations. SQL includes the client round trip; inspect
actual plans and server-side statistics separately for engine-only comparisons.
No production data is used. SQL Server version/edition must support columnstore.

```powershell
# Set ROOTS_SQL_BENCH_CONNECTION securely before invoking.
dotnet run --project tests/Roots.SqlServerBenchmarks -c Release -- --gpu --rows 1000000
```

CI includes native Linux compilation and assembly of the exact embedded
PTX for sm_70 and sm_120 using CUDA 12.8, plus managed Windows/Linux checks.
This validates compilation only, not actual GPU execution. The native session
fails closed on an unretirable CUDA stream (can terminate the process, like
the fabric's native driver engine); production deployments should isolate the
accelerator in a worker until fault recovery has been qualified.
