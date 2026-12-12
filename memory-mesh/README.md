# Roots Memory Mesh starter

From the repository root in a VS2022 developer PowerShell:

```powershell
cmake -S memory-mesh -B build/memory-mesh -G 'Visual Studio 17 2022' -A x64
cmake --build build/memory-mesh --config Release
ctest --test-dir build/memory-mesh -C Release --output-on-failure
& .\build\memory-mesh\Release\roots-memory-settings.exe
& .\build\memory-mesh\Release\roots-memory-bench.exe
```

The UI saves to %LOCALAPPDATA%\RootsMemoryMesh\settings.ini. The scratch arena test uses the entered directory and cap. The standalone benchmark uses its own default policy and a temporary directory; it does not read UI settings. No driver is installed. See docs/PLAN.md for boundaries and subsequent integration. This is a standalone starter on feature/windows-native-gds; The mesh now wraps the existing native/memory-fabric implementation. The initial portable policy test passed on Linux; the new migration targets require compilation and testing.


## Fabric-backed migration

```powershell
cmake -S memory-mesh -B build/memory-mesh -DROOTS_MEMORY_MESH_VULKAN=ON
cmake --build build/memory-mesh --config Release
ctest --test-dir build/memory-mesh -C Release --output-on-failure
& .\build\memory-mesh\Release\roots-memory-migration-bench.exe 64
& .\build\memory-mesh\Release\roots-memory-migration-bench.exe 64 0 U:\roots-memory-test
& .\build\memory-mesh\Release\roots-memory-migration-bench.exe 512 0 U:\roots-memory-test
```

Use -DROOTS_MEMORY_MESH_VULKAN=OFF if no SDK. Argument 2 is Vulkan enumeration index, not DXGI index; use "-" for CPU-only with a chosen directory. Test creates temporary source and mapped scratch files in that directory and removes them normally. Starts with a synthetic fully initialized file; no existing file overwritten. Requires free RAM, disk and optional VRAM. Limits test to 4096 MiB. The ingress uses the existing overlapped Windows reader at 32 MiB/QD8/256 MiB (explicit experimental profile, existing fabric defaults unchanged). Includes allocation, ingress and verification times; migration reports full object transfer plus destination allocation and source release, verification excluded. All bytes are checked by CPU/host-mapped readback; not an independent GPU copy qualification. OS cache state uncontrolled. For existing full independent GPU verification use native/memory-fabric's physical benchmark.

The header roots/mesh.hpp owns a fabric and a stable logical handle table. Use allocate, upload, download, import, migrate, where, device_stats, metrics, trim and release. No raw pointer stability across migration. Whole-object synchronous migration temporarily needs both source and destination capacity; failed copies release destination and preserve source. No automatic evictions, explicit page-fault handler, system pagefile integration or kernel driver. Initial provider budgets count allocated logical bytes, not actual residency. The existing predictive residency controller is separate and not yet wired to mesh migration.

The settings app displays system available RAM, free backing-volume capacity and DXGI current-settings-process local GPU usage/budget. Those GPU values do not represent system-wide residency or another process's allocation. The UI has no live connection to benchmark or application mesh counters yet. GPU and RAM target settings remain advisory for the UI; benchmark budgets are explicit. No elevated privileges required.

## Focused GPU readback regression

The RTX 5080 migration runs measured roughly 33–43 MB/s GPU-to-RAM
using CPU reads from host-visible device-local mappings. The optional
vulkan_readback_context replaces aligned reads with vkCmdCopyBuffer into
reusable cached, non-device-local host memory. Two 16 MiB slots by default;
each has its own command buffer and fence. Up to six edge bytes of
unaligned requests still use mapped reads. Existing callers without the
context retain the previous behavior; the mesh Vulkan benchmark opts in.
Queue ownership and prior GPU completion remain caller responsibilities.

For this change run only:
```powershell
cmake -S memory-mesh -B build/memory-mesh -DROOTS_MEMORY_MESH_VULKAN=ON
cmake --build build/memory-mesh --config Release --target roots-memory-readback-bench
& .\build\memory-mesh\Release\roots-memory-readback-bench.exe 0 256 16 2
```

Arguments: Vulkan GPU index, object MiB (1..2048), readback chunk MiB
(1..64), depth (1..8, total staging <=256 MiB). Measures 4 KiB, 64 KiB,
2 MiB, 32 MiB and full object reads when within size, with median and
p95 latency, transfer bandwidth, total submission/wait/host copy times,
and actual GPU-copied bytes over all repeats. Setup and fixture upload
are not timed; every byte is checked outside timed intervals. One real
GPU-to-RAM mesh migration is measured separately (includes destination
allocation and generic fabric staging). No file, NVMe or RAM-only
benchmark is repeated. No physical peer DMA claim. No GPU copy-engine
selection guarantee; host copy remains. No hardware results yet.

## Direct destination and Windows RAM pool

RTX 5080 measured 11.278 GB/s bulk readback (16 MiB / four slots),
but full migration took 107.67 ms at 256 MiB. The generic intermediate
fabric copy is now bypassed for independent device-memory objects
copied into an explicitly opted-in, contiguous ordinary RAM destination.
Provider readback still has one host memcpy from its cached Vulkan
staging buffers; no host import, physical peer DMA, or zero-copy claim.
Other routes keep prior behavior. Replication metrics report destination
allocation, transfer and direct/staged bytes; mesh also times source
release. Existing calls retain source compatibility.

windows-page-pool.h adds bounded whole-block VirtualAlloc RAM reuse,
rounded to system page size. Fresh memory is OS demand-zero; reused
blocks are scrubbed before returning to cache. Cached + live committed
capacity cannot exceed configured rounded budget; trim releases unused
blocks. Counts are logical committed capacity, not physical residency.
This is pageable user-mode RAM, not locked physical pages or a WHP
mapping lease. The pool is explicit opt-in; no system allocator replaced.

Only run the new regression:
```powershell
cmake -S memory-mesh -B build/memory-mesh -DROOTS_MEMORY_MESH_VULKAN=ON
cmake --build build/memory-mesh --config Release --target roots-memory-destination-bench
& .\build\memory-mesh\Release\roots-memory-destination-bench.exe 0 256 3
```

The arguments are Vulkan index, object MiB (1..2048), repeats (1..10).
Each repeat measures vector_fresh, pool_fresh and pool_reused GPU-to-RAM
migration only. Reports allocation, transfer, source release, destination
release (including scrub), pool counters, GPU readback phase totals and
verification. Fixture upload and byte verification are outside timed
migration. Fresh VirtualAlloc first-touch faults occur during transfer;
compare total and release cost, not allocation alone. No old bandwidth
sweep. Hardware build and qualification pending.

## Imported destination RAM and reusable GPU arenas

The preceding RTX 5080 test verified nine migrations at 256 MiB.
Median reusable RAM migration 30.81 ms (8.71 GB/s); median transfer
26.44 ms; source release 4.67 ms. The new experimental provider
vulkan-imported-ram.h imports aligned VirtualAlloc memory using
VK_EXT_external_memory_host with transfer-destination support. It
requires cached coherent host-visible memory on a non-device-local heap.
The Vulkan mapping returned by vkMapMemory is the CPU interface;
the original allocation stays alive but is not accessed by CPU while
imported. A synchronous GPU copy gathers segmented/arena-backed source
ranges, records one command buffer, fences completion and makes GPU writes
host-visible. No staging or application payload memcpy in the qualified
migration route. Not a claim of physical peer DMA or driver-internal copies.

The imported RAM provider caches whole registered blocks by exact payload
size and scrubs on release. It is separate from the ordinary Windows page
pool; it retains the buffer and device memory import until trim.
Logical payload budget, actual committed/imported bytes, reuse and scrub
counters are separate. GPU source uses existing segmented_provider over
arena_provider to retain empty slabs between trials. GPU allocation
contents are undefined until initialized; no cross-tenant reuse. Cached
GPU capacity is not necessarily physical residency and is retained until
trim. The caller owns the device and exclusively synchronized queue and
must finish all native use before migration or release. No VM mapping or
driver installation; a guest mapping lease must be designed separately.

Test only this new route:
```powershell
cmake -S memory-mesh -B build/memory-mesh -DROOTS_MEMORY_MESH_VULKAN=ON
cmake --build build/memory-mesh --config Release --target roots-memory-imported-bench
& .\build\memory-mesh\Release\roots-memory-imported-bench.exe 0 256 4
```

Arguments: Vulkan index, object MiB (1..2048), repeats (2..10).
First trial is fresh host import and GPU slabs; later trials retain both.
Reports GPU acquire, import allocation, transfer, logical GPU release,
destination release (including scrub) and final trim separately. Fixture
upload and byte verification are outside migration timing. Full byte
comparison each run, changing data; requires provider copy, zero fabric
staging, exact GPU-copy byte count, one submission and reuse accounting.
No existing speed sweep. Import incompatibility is an explicit failure;
no silent successful staged result in this benchmark. A failed transfer
preserves the source by the existing fabric replication rollback.
The provider is opt-in; existing callers and ordinary page pool remain
unchanged. Windows compilation and hardware qualification pending.
