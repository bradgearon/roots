# Roots Memory Fabric (header-only C++17)

A local, process-owned, hardware-addressed byte object store. The core
does not include Vulkan, CUDA, or network SDKs. Reuses the peer-dma
address contract; addresses are logical region addresses, not physical
DMA addresses or remotely valid credentials.

```cpp
#include "memory-fabric.h"
using namespace roots::memory;

fabric memory;
memory.add_device("ram", std::make_shared<ram_provider>(), 1ull << 30);
auto data = memory.load_file("ram", "knowledge.bin");
memory.publish("knowledge", data);
auto first = memory.resolve("knowledge");
unsigned char byte;
memory.download(first, &byte, 1);
memory.release(data);
```

Add a second device/provider and use allocate, upload, download,
transfer, replicate, offset, publish, resolve and release with the
same API. Memory is reclaimed on release or fabric destruction.
Logical budgets account for requested payload bytes, not driver padding
or physical residency; allocate can still fail below the budget.
Names are process-local aliases, not a distributed index. Newly
allocated GPU bytes are undefined until initialized. Do not publish
partly written data after a transfer error.

## Optional Vulkan backend

Include vulkan-provider.h only in the backend composition layer.
Pass an existing matching VkPhysicalDevice and VkDevice:

```cpp
memory.add_device("gpu0",
    std::make_shared<vulkan_provider>(physical, device), 4ull << 30);
auto object = memory.load_file("gpu0", "knowledge.bin");
memory.with_allocation(object, 4096,
    [&](allocation& a, bytes offset, bytes length) {
        auto buffer = dynamic_cast<vulkan_allocation&>(a).buffer();
        // Bind the requested range and perform synchronous GPU compute.
        // Wait for completion and establish host visibility before return.
    });
```

The first adapter uses real Vulkan buffers with coherent host-visible
device-local memory, and fails explicitly if unavailable. UMA may use
shared RAM; device-local is not proof of discrete physical VRAM.
It is an allocation-per-object prototype, not a Vulkan suballocator.
The trusted composition layer owns the Vulkan device and must ensure
proper queue-family ownership, external synchronization and device/host
visibility barriers. Never keep native handles beyond the scoped
callback; the callback must finish all use even if it throws. The device
must outlive the fabric. No shader dispatch implementation is included.

File loading uses bounded ordinary host staging (default 8 MiB), not
the optimized Windows overlapped NVMe reader yet. The synchronous core
serializes calls per fabric; providers may perform their own parallel
work internally but must finish before returning. Generic transfers
use bounded staging unless the destination provider implements a
completed copy. provider_copy does not mean peer DMA. Neither network
transport, persistent writes, eviction policies, asynchronous prefetch,
nor physical peer DMA are implemented in v1.

## Build and test

    cmake -S native/memory-fabric -B build/memory-fabric
    cmake --build build/memory-fabric --config Release
    ctest --test-dir build/memory-fabric -C Release --output-on-failure

Optional actual Vulkan allocation smoke test (requires existing SDK):

    cmake -S native/memory-fabric -B build/memory-fabric-vk -DROOTS_MEMORY_FABRIC_VULKAN=ON
    cmake --build build/memory-fabric-vk --config Release
    ctest --test-dir build/memory-fabric-vk -C Release --output-on-failure

The Vulkan test checks mapped host byte round-trip and buffer ownership,
not GPU-side execution or independent GPU readback. Skips if no suitable
device. Next: integrate the qualified Windows reader as an efficient
file ingress provider, add device-native copies and GPU compute tests,
then add bounded async leases and authorized Axon ingress.

## Arenas, asynchronous ingress and binary RPC (v2)

Include arena-provider.h to wrap any registered provider in reusable
slabs (default 4096-byte object alignment). Logical object bounds remain
independent; release recycles the interval and trim releases empty slabs.
Use backing_allocation in trusted native callbacks and add its returned
offset to the descriptor range. Choose alignment satisfying your GPU's
storage-buffer alignment. A native handle cannot escape a callback.
Padded live/reserved payload bytes are reported separately from fabric
logical bytes; driver allocation overhead is additional. No implicit
migration or eviction of live objects.

Use `memory.release_and_trim(address)` to invalidate an exact live base
address and return all empty slabs on that registered provider to its
backing allocator in the same serialized operation. The result reports
`logical_released` and `cached_capacity_trimmed` separately; neither is
an exact driver residency counter. Dedicated Vulkan objects are already
freed on destruction. Shared slabs remain allocated while any slice is
live. `memory.trim("gpu0")` trims without releasing live objects. The
async wrapper exposes both operations as FIFO futures. Interior/stale
addresses are rejected, published aliases are removed, and all native
work must have completed before release. These are owner-local operations,
not raw GPU address or remote free commands.

async-fabric.h provides one owning FIFO worker, bounded pending job count
(default 32, plus one executing), futures, prefetch, upload, download,
transfer, release, publish and resolve. Futures propagate failure. The
executor drains on destruction. Jobs own captures; no reentrant submission
or waiting on the same executor. Job count is bounded, not total bytes
of caller-provided payloads. No speculative predictor or cancellation yet.

windows-ingress.h reuses the proven Windows overlapped queue with the
64 MiB/QD4/256 MiB profile, staged RAM-to-mapped destination copies,
validated alignment and exact buffered tails. If an unbuffered request
fails, the complete object is overwritten by queued buffered reads.
Only a trusted local regular-file path is accepted, not an RPC path.
Unbuffered means file I/O, not proof of NVMe media or direct GPU DMA.
The adapter needs a CPU-writable mapping; other providers use ordinary
load_file. prefetch_windows submits this operation to async_fabric.

memory-rpc.h implements a bounded, read-only binary service/client.
Owner grants a peer-specific, expiring range lease to an initialized
immutable object. The source must keep it live and unchanged until lease
close; release invalidates its logical address. RPC does not freeze source
writes or provide a snapshot. A lease ID is not authentication. Bind the
peer argument to the existing pinned-TLS Axon identity; never trust a
peer name supplied by the payload. The owner must revoke on disconnect or
policy change. A grant authorizes repeated reads of its range until expiry;
max 128 live leases by default. RPC pull rolls back partial allocations.
No remote allocation/write/execute, raw addresses or arbitrary paths.

Wire (little endian): request exactly 32 bytes: 'RM', version 1, opcode
(1 describe, 2 read, 3 close), four zero reserved bytes, u64 lease,
u64 offset, u64 count. Response 16-byte header: same magic/version,
status (0 OK, 1 malformed, 2 denied, 3 unavailable), four zero reserved,
u64 value (object size for describe, byte count for read, zero for close),
followed by read payload only. Cap payload at 1 MiB; enforce frame size
before allocation, deadlines and authenticated peer identity in exchange.
A response is correlated by one outstanding request per exchange. TLS
provides transport integrity; no object content hash or resume yet.

Axon integration plan: a dedicated memory capability on private bound
peers, owner-approved grants in control plane, and binary frames on the
existing authenticated DesktopRepChannel or equivalent session. Native
service/client are transport-independent: the exchange callback can be
backed by a native adapter or a narrow C ABI bridge to the C# host. This
commit does not register a live DesktopMeshService route, change the wire
protocol of existing Axons, or expose a listener. Physical peer DMA is
still gated by peer-dma/transfer-address.h and must have real driver
registration, topology and transfer qualification before a provider can
claim it. No unqualified direct DMA is enabled.

Staged I/O only requires sector alignment on the file offset/length and
system-RAM slot. The final destination need not be sector aligned; no
Win32 I/O request is submitted against it. Direct ordinary-memory probe
reads retain the original destination alignment requirement.

## Segmented logical objects

Wrap the provider with segmented_provider (default 1 GiB segments),
optionally over an arena_provider with a matching slab size. A single
logical object has one region ID and 64-bit offsets, but its backing
buffers need not be contiguous. Reads, writes, replication, RPC pulls
and file imports work across boundaries. For native GPU dispatch, use
allocation::visit_spans and unwrap arena slices using backing_allocation;
a cross-segment pointer or single VkBuffer descriptor is not available.
A kernel expecting one contiguous buffer must be adapted to consume
segments; this is not transparent GPU virtual-address remapping.

    auto slabs = std::make_shared<arena_provider>(
        std::make_shared<vulkan_provider>(physical,device),1ull<<30,8ull<<30);
    memory.add_device("gpu0",std::make_shared<segmented_provider>(slabs),8ull<<30);
    auto a = memory.allocate("gpu0",5ull<<30);

Windows ingress gathers mapped spans and issues aligned ranges through
one bounded overlapped reader (64 MiB/QD4/256 MiB default). Unaligned
file heads/tails use buffered reads; failed unbuffered batches are
fully overwritten using buffered recovery. All I/O stays RAM-staged;
experimental raw mapped reads remain excluded. Partial allocation
failure releases acquired slices; cached arena slabs can be trimmed.
Logical capacity still depends on GPU budget and driver availability.

Physical 5080 results: 2 and 3 GiB all 12 trials verified. 3 GiB direct
median 5.773 GB/s and 125 ms process CPU versus staged 5.631 GB/s and
273.438 ms. At 4092 and 4096 MiB the buffer exists but no compatible
coherent host-visible device-local type is selected, despite memory
type 4 being enumerated. maxMemoryAllocationSize reported UINT64_MAX;
not evidence of unlimited capacity. VK_NV_external_memory_rdma absent.
Probe now logs memoryTypeBits and requirement size before selection.
Direct experiments remain unqualified as physical peer DMA.

## Physical multi-GiB file acceptance (Windows + Vulkan)

The four ordinary CTest smoke tests passed on the reported Windows RTX 5080
machine. They do not exercise multi-GiB ingress or independent GPU readback.
Build with ROOTS_MEMORY_FABRIC_VULKAN=ON, then run the explicit benchmark:

    .\\build\\memory-fabric\\Release\\roots-memory-fabric-bench.exe R:\\models\\llm\\gemma-4-E4B-it-Q6_K.gguf 0 1024 2

Arguments: source file, Vulkan enumeration index, segment MiB, repetitions.
Requires an idle discrete GPU with enough budget for rounded arenas (up to
12 GiB input; four-byte-aligned file length). The file is read-only and a
reference handle denies writes. First load allocates slabs; subsequent loads
reuse empty arenas but still import the complete file. The benchmark times
allocation and ingress separately, reports buffered/unbuffered bytes and
queue capacity, and compares every byte via independent 16 MiB GPU-to-host
readback outside timing. Final release trims the slabs. Windows cache state
is uncontrolled. No true peer DMA, no model inference, and no claim that
logical allocation size equals physical residency. Only a complete GPU
verification qualifies a measured run. This is deliberately not a CTest
or CI workload because it needs a real source file and free VRAM.

## Hardware memory inspector (Windows x64)

A second standalone tool, independent of the file benchmark and Vulkan.
Build with MSVC and Windows 10/11 SDK; the native statistics backend also
requires the matching SDK/WDK d3dkmthk.h. If it is not on the include path,
configure ROOTS_MEMORY_INSPECTOR_WDK_INCLUDE with the containing directory.
Without that header the tool still provides DXGI adapter/current-process
budget queries; missing native modes return unavailable, not zero usage.
Set ROOTS_MEMORY_INSPECTOR_KMT=OFF to disable experimental statistics.

    cmake -S native/memory-fabric -B build/memory-fabric
    cmake --build build/memory-fabric --config Release --target hardware
    .\build\memory-fabric\Release\hardware.exe memory --list
    .\build\memory-fabric\Release\hardware.exe memory --device gpu0
    .\build\memory-fabric\Release\hardware.exe memory --device gpu0 --segments
    .\build\memory-fabric\Release\hardware.exe memory --device gpu0 --allocations
    .\build\memory-fabric\Release\hardware.exe memory --device gpu0 --process 2864
    .\build\memory-fabric\Release\hardware.exe memory --device gpu0 --watch --interval-ms 1000 --count 10
    .\build\memory-fabric\Release\hardware.exe memory --device gpu0 --residency

GPU indices use DXGI high-performance order, not Vulkan or NVML indices.
Use --list and the reported LUID for exact adapter selection during a boot.
All numbers are bytes except allocation counts and explicit time fields.
DXGI budget is scoped to the inspector process, not global free VRAM.
Native segment data includes aperture, residency, commitment, commit limit,
allocation counts and cumulative eviction bytes. Aperture is not necessarily
a physical VRAM segment; do not sum all segments into physical GPU use.
Process mode uses an authorized process handle and reports attributed budget
usage and per-segment commitment, not unique resident ownership. Physical
adapter index 0 is used for budget queries; linked adapters are not yet
fully supported. Queries can fail independently and are labeled unavailable.
Microsoft marks D3DKMTQueryStatistics reserved for system use; this is an
experimental read-only diagnostic, not a stable production dependency.
No kernel driver, privileged memory access, GPU eviction or DMA registration.
--allocations reports per-segment aggregate counts, not individual handles.
--watch polls snapshots (Ctrl+C to stop); no ETW event tracing yet.
NVML correlation, Vulkan UUID crosswalk and deduplicated allocation inventory
are future extensions. CLI tests validate parsing without requiring a GPU.

### Reusable staging and streaming copy experiment

An optional windows_ingress_context owns a reusable bounded RAM staging
ring and event slots, serializing imports using that ring. Supply a shared
context for async jobs; trim releases retained RAM between loads when
required. Normal copies remain the default. The existing x64 streaming
store implementation is now selectable in the full-file benchmark:

    .\\build\\memory-fabric\\Release\\roots-memory-fabric-bench.exe R:\\models\\llm\\gemma-4-E4B-it-Q6_K.gguf 0 1024 3 compare

Compare runs alternate normal/streaming in ABBA order, with exact byte
verification on every trial. Before each load a qualification-only hook
writes the bitwise inverse of the reference file to the destination, so
old data cannot conceal an incomplete reload. Poison time is excluded
from ingress and adjusted load time; reference reads affect OS cache
state. All modes share the same retained RAM ring. Report streamed bytes,
new staging allocations, retained staging allocation size (including
alignment slack), and copy time. These changes do not enable direct DMA.

### GPU-native copies and ordered RPC windows

vulkan-copy.h provides a reusable command pool/fence context and explicit
copy(fabric, source, destination, byte_count), using vkCmdCopyBuffer across
segmented/arena-backed buffers on the same VkDevice. Caller must supply
an exclusively synchronized transfer-capable queue and establish prior
GPU completion and queue ownership. Unsupported, unaligned or overlapping
ranges return false before submission; callers can then use fabric.transfer
for its bounded staged memmove semantics. No cross-GPU copy is implied.

rpc::pull_windowed accepts a bounded ordered window exchange callback
(default 8, maximum 16 one-MiB replies), checks every reply before upload,
and rolls back incomplete allocations. DesktopMemoryRpcChannel now has a
matching concurrent writer/reader adapter for dedicated negotiated private
sessions; server serves frames in order. It is not yet wired to a live Axon
route or native host bridge. No network speed measured by loopback tests.

### Predictive residency

residency.h wraps an owning async_fabric with a bounded versioned-file
catalog and logical resident byte budget. Demand callbacks use a resident
object within the worker, and demand eviction chooses speculative objects
first then LRU. Explicit prefetch and prefetch_predicted jobs never evict
previously demanded objects. A bounded 16-target transition counter per
catalog entry learns the next demanded object; require at least two
observations and a strict majority before predicting. This is an advisory
predictor with explicit queued prefetch calls, not an automatic engine
integration or a priority scheduler. Callers must provide immutable/versioned
file keys and finish all native work within each callback. Optional loader
callback can select Windows ingress with a shared staging context. Logical
budget does not guarantee physical driver budget or arena availability.
No exported raw handles or remote grants are managed by this cache.

### Queue tuning after the RTX 5080 6.105 GB/s result

Six 7,074,929,792-byte imports passed independent GPU verification with
inverse-source canaries. Median normal 6.067 GB/s, streaming 6.091 GB/s;
median copy time 565.621 versus 587.230 ms. Normal remains default.
Only the first trial allocated RAM staging; all later trials reused it.
The difference is too small to establish a streaming-store advantage.

Optional trailing benchmark arguments set chunk MiB, queue depth and
staging budget MiB (defaults 64,4,256). Compare 8/32,16/16,32/8,64/4
at the same budget. The benchmark now reports caller time spent inside
ReadFile submission, waiting for events, and retrieving completion,
plus synchronous and pending request counts. These are CPU-thread wall
clock durations, not hardware busy counters; I/O may overlap copy time.
All modes retain the staged path and full GPU verification.

### Experimental split CPU publication

Queue sweep on RTX 5080: all 12 trials verified. Median GB/s at
8/32,16/16,32/8,64/4 were 5.464,5.819,5.941,5.431. The 64/4 fast run
had 570 ms copy and 445 ms wait, versus 1118–1170 ms copy and 11–14 ms
wait in slow runs. Readback and canary durations also varied; the cause
is not established. Keep existing defaults.

The optional final argument publication=inline|worker|compare enables
one separate publication thread. IO slots remain bounded by the same
budget and cannot be reused until their copy is fenced and acknowledged.
Failed reads cancel and join pending IO and join the publisher before
returning. Worker startup is included in ingress time; no extra staging
ring or physical DMA. Copy time now overlaps submission/wait and is not
additive in worker mode. publication_wait_ms is the subset of waits that
returned on the publication event, not exclusively time waiting for CPU.
Normal inline remains default. Compare only one variable at a time.

### Phase correlation and memory pressure

The split worker verified all 12 full-file runs on the RTX 5080 (best
6.178 GB/s, 32 MiB/QD8). Inline/worker median GB/s: 6.003/5.988 at
32/8; 5.414/6.025 at 64/4, with substantial system-state variability.
One-second NVIDIA samples showed P0, Gen5 x16 and constant 15001 MHz
memory clock, but framebuffer usage changed by about 3 GiB. The log did
not identify exact benchmark phases, so residency eviction is not proven.

The benchmark now reports local timestamps and the process ID, optional
VK_EXT_memory_budget per-heap budget/estimated usage, and Windows
available physical RAM at allocation, canary, ingress, verification and
release boundaries. Verification also separates GPU copy/fence/readback,
reference-file reads and CPU comparison. These estimates do not establish
physical placement; use WDDM VidMm ETW traces if precise residency is
needed. Phase queries are outside timed ingress and verification.

### Experimental imported host RAM ingress (GPU publication)

The opt-in final argument `gpu` activates vulkan-host-ingress.h. It requires
VK_EXT_external_memory_host, importable transfer-source buffers and a
coherent host-visible non-device-local memory type compatible with the
actual ordinary VirtualAlloc pointer. It does not pass a Vulkan VRAM
mapping to ReadFile. The imported RAM stays live until the VkDeviceMemory
is freed. Import failures and read failures are explicit; no CPU fallback.

Two alternating waves divide the same bounded host payload ring in half.
At QD8/32 MiB this gives four 32 MiB I/O slots per wave. ReadFile completes
into one half while the GPU can execute vkCmdCopyBuffer from the other.
Each wave's fence must complete before its slots are overwritten.
No CPU payload memcpy in this ingress route; CPU still submits I/O and
GPU commands. The original pointer needs platform coherence and
synchronization; x64 Windows I/O completion and a host barrier are used.
Full GPU readback is required before calling the experiment successful.
No physical peer DMA or copy-engine selection guarantee.

    .\\build\\memory-fabric\\Release\\roots-memory-fabric-bench.exe R:\\models\\llm\\gemma-4-E4B-it-Q6_K.gguf 0 1024 3 normal 32 8 256 gpu

Run the normal inline baseline separately. The GPU route keeps one imported
ring across repeats; setup time is reported outside ingress timing. Actual
committed RAM includes alignment slack. CPU copy time is zero by route
design, not a measurement of kernel or driver internal copying. GPU fence
wait and submit times are host wall times, not GPU execution timestamps.
The experiment still uses the inverse-source destination canary and full
independent readback. It is not enabled by default or wired into llama.cpp.

An explicit alternative `gpu-mapped` uses Vulkan-owned, coherent,
non-device-local host-visible system memory, with an aligned offset inside
the mapped buffer. It requires no host import extension. The original
Windows I/O manager still needs to accept the pointer; no claim of support
until full readback passes. It never targets a device-local mapping.
Both GPU routes reset the RAM ring between qualification trials; reset
time is reported and excluded from adjusted loading time. Test separately
rather than automatically substituting one route for the other.

### Rolling GPU publication experiment

Both wave routes passed three full 7,074,929,792-byte transfers on the
RTX 5080 with zero application payload memcpy. Median GB/s: imported
4.612, mapped 4.609. Peak 4.672 mapped. Median storage wait about 1368 ms;
actual I/O depth four despite eight total slots. The rolling variants
`gpu-rolling` and `gpu-mapped-rolling` retain the same host allocation but
schedule each slot independently: free -> overlapped read -> GPU command
and fence -> free. All free slots refill before consuming completions;
no wave barrier. An individual fence protects reuse. One queue, one
command buffer/fence per slot; range-specific barriers; no CPU memcpy.
Mixed GPU/I/O waits use a short (100 us requested) Vulkan wait-any then
check storage events. Actual wait resolution is implementation-dependent.
On failure, pending I/O is cancelled/joined and GPU work drained before
releasing the destination. The rolling path reports peak I/O depth,
peak GPU pending, combined slot occupancy and fence timeout counts.
Existing wave and CPU routes remain unchanged for comparison.

All benchmark routes also report process user/kernel CPU milliseconds sampled
from immediately after the canary/phase query to completion of ingress.
This includes worker threads and process-attributed driver calls, excludes
verification, and does not measure system-wide driver or interrupt CPU time.
Windows process accounting granularity limits short-run precision.

### Isolated rolling pipeline diagnostics

Hardware results: all 15 rolling loads verified (106,123,946,880 bytes).
Mapped median GB/s 4.579/4.663/4.722/4.825 at 8/16/32/64 MiB,
imported 4.727 at 32 MiB. Best 4.827; mapped 64 MiB median process CPU
78.125 ms. Mixed GPU/I/O fence waits are host waiting, not execution time.

Optional trailing arguments: `diagnose graphics` or `diagnose transfer`.
These require a rolling GPU route. Diagnostics use the same ring and
request plan to measure storage-only (no GPU submissions) and GPU-only
(synthetic repeated RAM contents, no file reads) before the real load.
Both components are byte-count diagnostics, NOT independently verified
payload tests; their durations are excluded from the actual ingress and
adjusted load metrics. They can warm the system, so compare equivalent
runs. The ring and destination canary are initialized after these tests,
and the real model is still independently GPU verified. A transfer-only
queue, if requested and present, is used for all benchmark GPU operations
including readback; no queue ownership crossing and no guarantee of a
particular physical DMA engine. Default graphics/compute queue unchanged.

### Transfer-only queue hardware qualification

RTX 5080, 7,074,929,792-byte file, 64 MiB requests, four rolling slots,
256 MiB staging: six combined runs passed full independent GPU readback.
Graphics versus transfer-only queue median GB/s: storage 6.058/6.135;
GPU-only 9.743/26.433; combined 4.781/6.056. Transfer-only peak combined
6.097 GB/s, GPU-only peak 26.742 GB/s (synthetic, byte-count-only
microbenchmark). Median process CPU 140.625/93.750 ms and GPU readback
854.040/297.250 ms. Runs were sequential, not randomized.

Standalone rolling GPU benchmark now defaults to auto queue selection:
prefer a transfer-only family, else graphics/compute. Explicit graphics
or transfer remains available; explicit transfer fails if unavailable.
The general-purpose selection helper is vulkan-transfer-queue.h, with a
hardware-independent selection contract test. CPU and wave defaults are
unchanged. No change to engine device creation, cross-family ownership,
or production routing. The rolling provider remains caller-synchronized.


### Inspector v2: correlated telemetry

    hardware memory --device gpu0 --processes
    hardware memory --device gpu0 --process 2864
    hardware memory --device gpu0 --watch --delta --interval-ms 500 --count 20
    hardware memory --device gpu0 --activity --interval-ms 500 --count 20
    hardware memory --device gpu0 --pressure
    hardware memory --device gpu0 --physical
    hardware memory --device gpu0 --topology
    hardware memory --device gpu0 --processes --json

Text defaults to IEC units; --bytes restores raw byte values. JSON schema 2
uses byte values and null for missing data. Watch/activity JSON is NDJSON.
Process enumeration uses Windows PDH GPU Process Memory counters, exact
adapter LUID and physical index 0, and Toolhelp process names (best effort;
processes can exit or PIDs can be reused between samples). These are attributed
values, not unique ownership; do not sum them into physical residency.
The targeted process command combines PDH attribution with native process
statistics when permitted, retrying with limited query access if full access
is denied. No privilege escalation. Status codes remain visible.

Activity/watch delta is based on native segment snapshot differences and
actual elapsed time; first sample has no delta, and counter resets are
unavailable, not huge unsigned rates. Cumulative eviction is not proof of
PCIe traffic. Pressure combines inspector-local budgets with OS adapter
counters and segment statistics, not a prediction of guaranteed free memory.
Physical is OS adapter-wide accounting plus native segments, not independent
NVML framebuffer or BAR1 measurements. Topology queries PCI bus/device/function
where available; domain, BAR resources and complete routing are not yet queried.
ETW individual allocation lifecycle tracing, NVML and UUID cross-correlation
remain future work. No transfer, eviction or other mutation is performed.
The hardware --self-test command verifies LUID matching, counter reset
handling and JSON string escaping without GPU access.

### Qualified RTX 5080 standalone rolling profile (2026-12-12)

The follow-up automatic queue sweep selected family 1 (flags 0xc,
transfer-only, two advertised queues) in all four processes. All twelve
7,074,929,792-byte loads passed full independent GPU readback, totaling
84,899,157,504 bytes. All four runs trimmed their 7 GiB GPU arenas.
The 256 MiB payload ring was retained across trials, with 64 KiB
alignment slack in the Vulkan allocation. No application payload memcpy.

| Chunk MiB | Depth | Median GB/s | Peak GB/s | Median ingress ms | Median process CPU ms | GPU submissions |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | 32 | 5.443 | 5.673 | 1299.762 | 140.625 | 845 |
| 16 | 16 | 5.780 | 5.783 | 1224.001 | 93.750 | 423 |
| 32 | 8 | 5.914 | 5.966 | 1196.256 | 93.750 | 212 |
| 64 | 4 | 6.050 | 6.055 | 1169.488 | 62.500 | 107 |

Prefer 64 MiB / QD4 / 256 MiB, mapped rolling, auto queue for this
standalone hardware profile. The best CPU-time trial used 46.875 ms
across 1168.500 ms ingress, about 4.01% of one core equivalent. Process
CPU accounting excludes verification and system-wide driver costs.
Previous diagnostic peak was 6.097 GB/s; this sweep is not a new speed
record. Sequential trial order, one machine, one model, three repeats
per configuration; not a universal device default or physical P2P proof.

Next integration boundary: llama.cpp's current private backend callback
exports a CPU mapping of the tensor; it does not expose a native buffer
and transfer-queue ownership contract. Do not import a second Vulkan
device or copy a complete GGUF into a duplicate arena to feed the engine.
Instead, adapt the existing ggml backend to publish validated file ranges
into its already allocated weights on its own VkDevice. Preserve file
identity, aligned direct reads, exact unaligned edge handling, shared
buffer lifetime, bounded staging, and whole-range fallback semantics.
If transfer and compute families differ, use explicitly concurrent buffer
sharing or proper release/acquire ownership transfers plus a semaphore
handoff before first compute use. Keep a same-family fallback and existing
CPU path. Qualify tensor equality and deterministic greedy token parity
before enabling fast loads without readback; test concurrent compute,
cancellation and retirement separately. The standalone cache can already
accept a caller-supplied loader callback, but native queue/device lifetime
and engine ownership must be established before wiring live residency.


### Scan video-like chunks in existing readable publications (Windows)

The standalone hardware CLI can discover already-running Roots Fabric
named-pipe endpoints without starting a new GPU owner, launching an
application or injecting code. It requests read-only snapshots from
owners that explicitly enabled ROOTS_FABRIC_WATCH=1. It does not require
a CUDA or Vulkan context in the CLI.

    cmake -S native/memory-fabric -B build/memory-fabric -G "Visual Studio 17 2022" -A x64
    cmake --build build/memory-fabric --config Release --target hardware
    .\build\memory-fabric\Release\hardware.exe memory --scan-video

The default pass scans 64 consecutive 64 KiB chunks per discovered
endpoint. To scan more or resume an earlier pass:

    hardware memory --scan-video --pipe video --probe-count 256
    hardware memory --scan-video --pipe video --start-chunk 256 --probe-count 256
    hardware memory --scan-video --hot

The sequential index is relative to the current publication inventory
sorted by name; inventory changes can change that index, so rescan if
objects are destroyed or replaced. Hot mode prioritizes recent committed
write ranges and sampled offsets. Up to 16 promising chunks are
resampled, and measured byte differences increase their scores.
Outputs include probe counts, actual readback bytes, read failures,
candidate publication names, instance and sampled generation, logical
offsets, guessed layout or encoded signature, and a continuation index.
Candidates are not proof of a complete video stream. Raw guesses include
BGRA, RGBA, RGB/BGR, NV12, I420 and gray; signature candidates include
JPEG, PNG, H.264, HEVC, MPEG-TS and MP4. The existing Win32 viewer shares
the scanner and can render raw and JPEG/PNG candidates, not the
compressed video signatures.

This is an inspection entry point for existing authorized, committed
Fabric memory. The Windows memory telemetry interface exposes segment
and process accounting, not a system-wide mapping of readable VRAM
addresses. Neither telemetry nor a GPU virtual address confers DMA
read authority. No arbitrary process reads, physical VRAM dump,
unregistered texture import or bypass of allocation isolation is
performed. No existing readable endpoints is reported explicitly.


### Detailed GPU process and DMA/addressing diagnostics

    hardware memory --processes --details --limit 10
    hardware memory --processes --name chrome --sort committed --min-mib 16
    hardware memory --process 3800 --addressing --dma
    hardware memory --processes --details --addressing --dma --limit 10 --json
    hardware memory --device gpu0 --addressing --dma --json

Process filters are case-insensitive substring matching, minimum local
usage in MiB, limit (1..1024), and sorting by local, committed,
dedicated, shared or PID. --details expands the selected PDH processes
with the existing native VidMm per-process budget and segment queries,
including errors when the OS denies access. Accounting counters must not
be summed as unique physical allocations.

--addressing reports adapter LUID, PCI location if supported, available
address-space classes, and readable publication-relative ranges from
existing same-user opt-in Fabric endpoints. --dma additionally reports
the registered snapshot route and explicitly distinguishes unverified
physical/peer DMA. These modes work standalone or as process modifiers.
Publication rows are correlated by the pipe server PID; their GPU
adapter is unknown, not inferred from the selected GPU. No native
virtual or physical address is fabricated from accounting totals.
The reported owner_snapshot route uses the owner's existing readback
API; it is not proof of direct peer DMA.

--scan-video now treats ERROR_NO_MORE_FILES as an empty endpoint
inventory. --? and -? are accepted help aliases. The Windows self-test
also checks process filtering and sorting; no external process memory
is read by these diagnostics.


### Owned native CUDA address/readback qualification

The video scanner now accepts a bounded region catalog and a reader
callback. Existing Fabric endpoints use the same scan logic through
the named-pipe backend. For real native GPU virtual addresses and
driver readback testing, enable the existing CUDA driver build option:

    cmake -S native/memory-fabric -B build/memory-fabric -DROOTS_MEMORY_FABRIC_CUDA_DRIVER=ON
    cmake --build build/memory-fabric --config Release --target hardware
    .\build\memory-fabric\Release\hardware.exe memory --scan-video --cuda-test

The test owns a 512x512 BGRA allocation and initializes every byte
before readback. It obtains and validates the CUDA allocation extent
using cuMemGetAddressRange. Each bounded read checks the logical range
and driver-reported allocation identity, then uses cuMemcpyDtoH into
reusable pinned host staging. The allocation and context remain alive
through the scan. The reported GPU VA is local to this process and
valid only while the allocation is live. No input accepts a raw
address or another process ID.

The default pass scans 64 KiB chunks, reports inferred video layouts
and the actual owned CUDA candidate address, verifies the complete
frame against its known source, checks out-of-range rejection and
reports measured synchronous transfer-call elapsed time. That metric
does not establish physical copy-engine or peer-DMA bandwidth.
Use --cuda-device N to select a CUDA ordinal (not a DXGI gpuN index).
The hardware CTest skips if CUDA is unavailable:

    ctest --test-dir build/memory-fabric -C Release -R hardware-owned-cuda-video-scan -V

This is a synthetic qualification fixture, not a scanner of existing
third-party VRAM. The generic scanner can accept another authorized
resource backend in the future. Neither the fixture nor named-pipe
backend assumes permission to read an unregistered native address.


### Native preview window for CUDA readback

With ROOTS_MEMORY_FABRIC_CUDA_DRIVER=ON, the Windows memory-fabric
project also builds the native fabric-video target:

    cmake --build build/memory-fabric --config Release --target fabric-video video-navigation-check
    .\build\memory-fabric\Release\fabric-video.exe --cuda-test

Optional --cuda-device N selects the CUDA ordinal. No separate owner,
pipe, Python or OpenCV is necessary for this qualification mode.
The window opens three initialized synthetic GPU allocations (512x512,
640x480, 1280x720), updates the selected test card on the CPU, uploads
it, and displays the actual validated CUDA readback, not the CPU source.
Known test-card dimensions are used rather than guessing pixel layouts.
The status line identifies the synthetic source, channel, live GPU
virtual address, resolution, format and frame sequence.

Left/Right move between allocation/offset groups with wraparound.
Up/Down change the selected group's pixel interpretation. R refreshes
the catalog; Space pauses; Q/Escape closes. Navigation requests are
queued (bounded at 128) rather than overwritten by the most recent key.
The portable video-navigation-contract tests group selection, alternate
layouts, wraparound and successive commands.

The normal fabric-video PIPE_NAME mode continues to use published
Fabric memory and the heuristic scanner. The owned CUDA fixture is
not a scan of existing third-party allocations. No raw address or
process selection is accepted by the fixture.


### Preview existing visible video (no application launch or injection)

    cmake --build build/memory-fabric --config Release --target fabric-video desktop-motion-check
    .\build\memory-fabric\Release\fabric-video.exe --desktop

The explicit desktop mode uses D3D11/DXGI Desktop Duplication on an
already attached display output. It does not start the Fabric owner or
create synthetic CUDA video. A GPU texture is copied to a CPU-readable
staging texture; reported BGRA format, dimensions and row pitch are
honored. The window displays actual visible pixels. It does not
identify or read private application GPU allocations.

Keep a video playing and press R to sample sustained motion again.
The motion detector samples 128x128 cells and groups adjacent cells
that change repeatedly; candidates are ranked by observed activity.
Left/Right cycles through the resulting crops (wraparound); Space
pauses, Q/Escape closes. If no sustained-motion regions are detected,
the whole output is offered as a fallback. Movement of other UI can
also be detected; candidates are not proof of video content.

--output N selects the zero-based attached display index, enumerated
across DXGI adapters (not the CUDA ordinal or GPU telemetry index).
Move the tuner to another monitor when possible, or out of the source
region. The tuner's own rectangle is excluded from motion scoring
and masked in the preview to avoid feedback. Protected pixels remain
masked by DXGI. No video is saved or sent over the network; capture
stops when the window closes. Rotated outputs are not supported in
this initial implementation. R reconnects after display changes.

    ctest --test-dir build/memory-fabric -C Release -R desktop-motion-contract -V

The portable contract checks sustained motion, distinct connected
regions, masking and rejection of static regions. Native DXGI
capture and GUI operation require Windows hardware qualification.


### VLC-backed source tuner (Windows)

Install the official 64-bit VLC 3.x desktop distribution. No SDK or
import library is needed: the tuner dynamically loads libvlc.dll from
the trusted VLC installation directory, checks the 3.x ABI and resolves
its media/player APIs. Other preview modes do not load VLC.

    fabric-video.exe --vlc-check
    fabric-video.exe --stream "R:\videos\sample.mp4"
    fabric-video.exe --stream "http://127.0.0.1:8090/stream" --stream "R:\videos\sample.mp4"

Optional --vlc-dir "C:\Program Files\VideoLAN\VLC" selects the trusted
installation directory. The default is ProgramFiles\VideoLAN\VLC.
File paths use the Windows process's narrow command-line encoding in
this initial implementation; network URLs should be ASCII/percent
encoded. VLC accepts supported HTTP(S), RTSP(S), UDP and RTP URLs.
Only explicitly selected sources are opened; there is no automatic
network discovery or interception of application streams.

LibVLC demultiplexes, decodes and renders the selected media in a
native child HWND. It handles the media's aspect ratio and codec
format; this path does not guess raw layout, perform CUDA readback
or claim hardware acceleration. Audio is disabled for preview.
Only one selected source plays at a time; channel switches stop and
reopen the source, so they may incur buffering. Left/Right tunes
with wraparound; click the parent status strip for keyboard focus
if the video child has it. Previous/Next buttons are also available.
R reconnects, Space requests pause/resume (where supported), Q/Escape
closes. The decoder is stopped before its target HWND is destroyed.
Local media can be previewed directly, or use VLC's documented stream
output to publish a stream you control at an explicit URL.

The desktop capture mode is still separate: it previews visible
motion and excludes the tuner window from capture where supported.
Neither mode acquires private application VRAM or protected media
by bypassing OS/decoder restrictions.


### GPU-only CUDA/OpenGL texture preview

The separate Windows executable does not link D3D11/DXGI, VLC or the
GDI pixel rendering path. Configure the memory-fabric CUDA driver build:

    cmake -S native/memory-fabric -B build/memory-fabric -DROOTS_MEMORY_FABRIC_CUDA_DRIVER=ON
    cmake --build build/memory-fabric --config Release --target fabric-video-gl
    .\build\memory-fabric\Release\fabric-video-gl.exe

Or configure the docker-fabric CMake project with
-DROOTS_VIDEO_CUDA_PREVIEW=ON and build the same target.
This requires a desktop OpenGL context backed by a CUDA-capable NVIDIA
GPU. The executable queries that context with cuGLGetDevices and uses
the matching device, not an arbitrary CUDA ordinal. If it reports no
CUDA device, select the NVIDIA high-performance GPU for the executable
in Windows graphics settings and reopen it.

Three owned, GPU-generated animated sources are used for qualification:
512x512 RGBA (direct), 640x480 BGRA (GPU channel swap), and 1280x720
tightly packed NV12 (GPU BT.601 limited-range conversion to RGBA).
The source ranges are owned and bounds-checked using cuMemGetAddressRange.
Each source has a persistent registered OpenGL RGBA8 texture.
The conversion is optional for RGBA, and conversion scratch is device
memory. CUDA maps the texture, performs cuMemcpy2DAsync from the
device allocation to the mapped CUarray, unmaps it, retires the stream,
and OpenGL presents the texture. No frame pixels are generated on,
uploaded from, or read back to CPU memory by this preview path.
The host only submits commands and handles the window.

Left/Right changes channels with wraparound, Space pauses, Q/Escape
closes. The title shows the selected source VA, dimensions, format and
copy-event throughput. To run a bounded interactive qualification:

    .\build\memory-fabric\Release\fabric-video-gl.exe --frames 90

This automatically presents 30 frames per source and reports the
number of frames, channels presented, texture copy bytes, CUDA event
copy interval and wall time. Event throughput excludes source generation,
pixel conversion and presentation; it is not a physical bus counter.
This is visual/interop qualification, not byte-for-byte display readback.
No existing third-party allocations are acquired; addresses are valid
only for the lifetime of these owned allocations. Arbitrary external
addresses and unknown tiled/padded/protected textures are not supported.
There is no automatic desktop or VLC fallback.


#### Pitched planes and alternating textures (GPU-only preview v2)

The default qualification now deliberately uses nonzero source-plane
offsets, padded pitches and a disjoint NV12 UV plane with its own pitch.
The owned descriptor validates each active row extent against the actual
allocation, rejects overlapping planes and malformed geometry, and
keeps allocation identity and lifetime separate from pixel metadata.
CUDA generation and conversion honor these pitches. RGBA uses a direct
2D GPU-to-array copy; BGRA/NV12 use a GPU-only conversion scratch buffer.
NV12 remains BT.601 limited range, not an inferred color space. The
descriptor describes linear planes, not arbitrary tiled surfaces.

Two persistent registered textures per channel alternate by default;
--single-buffer reuses one for comparison. The stream still retires
before a texture is presented: alternating storage alone is not proof
of concurrent conversion/copy/presentation. No frame pixels cross the
CPU. --tight restores the original tightly packed layout for comparison.
--uncapped removes the application's 16 ms pacing and sleep in the
active loop, but does not disable driver/display vertical sync.

    cmake --build build/memory-fabric --config Release --target fabric-video-gl gpu-video-layout-check
    ctest --test-dir build/memory-fabric -C Release -R gpu-video-layout-contract -V
    .\build\memory-fabric\Release\fabric-video-gl.exe --frames 90
    .\build\memory-fabric\Release\fabric-video-gl.exe --frames 90 --single-buffer
    .\build\memory-fabric\Release\fabric-video-gl.exe --frames 90 --tight --single-buffer
    .\build\memory-fabric\Release\fabric-video-gl.exe --frames 90 --uncapped

Compare per-channel generation, conversion and copy CUDA event times,
host map/unmap call time, synchronization wait, total update and
presentation-call times. The host subintervals are included in
host_update_ms; GPU timings and host timings overlap and must not
be added together. Present time includes draw/SwapBuffers calls, not
actual panel scanout. These measurements distinguish pacing and
synchronization from texture-copy bandwidth.

The portable geometry contract tests invalid plane bounds, alignment,
overlap and odd NV12 dimensions. Windows interoperability, pitched
texture copy and visual correctness require hardware qualification.
No arbitrary external addresses, acquisition of private video
allocations, GPU-side content discovery, or Vulkan backend are added
by this change.


#### Actual shared GPU video frames (RGV1)

The GPU-only OpenGL viewer accepts a cooperative producer's manifest:
fabric-video-gl.exe --shared video.rgv
Repeat --shared for up to eight explicitly selected channels. The
viewer imports the named dedicated opaque Win32 external memory and
two binary semaphores, verifies the CUDA/Vulkan device UUID, validates
plane extents and maps the exported linear buffer. The producer
releases queue ownership and completes its ready semaphore signal
before setting a local Win32 event. The viewer polls that event,
waits on the GPU semaphore, copies/converts the frame into its existing
GL texture, signals the done semaphore and completes the CUDA stream
before acknowledging the producer. A single viewer mutex protects
the handoff. The producer must be trusted and implement this protocol;
do not use manifests from untrusted sources. Objects are local to
the Windows session, with the publisher's default security attributes.
The consumer never writes the input buffer. Left/Right switches
sources, Space pauses, Q exits. Unselected producers wait for their
frame to be consumed; restart a producer after an interrupted handoff.
NV12 assumes BT.601 limited-range metadata.

For qualification with real content, build the optional Vulkan publisher:

    cmake -S native/memory-fabric -B build/memory-fabric -DROOTS_MEMORY_FABRIC_CUDA_DRIVER=ON -DROOTS_MEMORY_FABRIC_VULKAN=ON
    cmake --build build/memory-fabric --config Release --target fabric-video-gl fabric-video-publish shared-video-frame-check
    ctest --test-dir build/memory-fabric -C Release -R shared-video-frame-contract -V

In terminal one, with FFmpeg on PATH, select a real video you may play:

    cmd /c 'ffmpeg -hide_banner -loglevel error -re -i "R:\videos\sample.mp4" -an -vf scale=1280:720 -pix_fmt rgba -f rawvideo - | build\memory-fabric\Release\fabric-video-publish.exe clip 1280 720 clip.rgv'

After the publisher reports the manifest, run in terminal two:

    .\build\memory-fabric\Release\fabric-video-gl.exe --shared clip.rgv

Or supply a raw RGBA file as the publisher's fifth argument rather
than piping stdin. Use different unique names and manifest paths
for multiple producers. The publisher selects the first NVIDIA Vulkan
device supporting the required export extensions. It waits up to 120 s
for each frame acknowledgement. The preview freezes the last frame
on normal publisher exit. The sample publisher uploads decoded CPU
frames to GPU memory; the viewer does no host pixel upload/readback.
A GPU-native producer can instead fill and export its own buffer
under the same protocol, without the sample upload path. The manifest
RGV1 line is: magic, share name, lowercase 32-digit device UUID, format,
width, height, logical buffer bytes, plane0 offset, plane0 pitch,
plane1 offset, plane1 pitch, exported memory allocation bytes, 1
(dedicated). All numbers decimal. The shared mapping has its own
CUDA VA, not the producer's address. This does not discover or read
private application VRAM, nor intercept another application's video.
Native external-memory/semaphore interoperability and publisher
playback still need Windows GPU qualification.


#### Automatic GPU video channel discovery

A publisher now registers its explicitly exported GPU buffer automatically
in %LOCALAPPDATA%\Roots\VideoSources. A registration includes the
validated RGV1 descriptor, producer process ID and creation timestamp.
Registration is atomic and removed when the publisher exits normally.
The viewer ignores malformed records, dead producers and PID reuse.
The process query is limited to identity and liveness; it never reads
the process's address space. The catalog is intended for trusted,
cooperative producers in the current Windows user session.

    cmake --build build/memory-fabric --config Release --target fabric-video-gl fabric-video-publish video-source-registry-check
    ctest --test-dir build/memory-fabric -C Release -R video-source-registry-contract -V

Start the viewer without specifying a manifest:

    .\build\memory-fabric\Release\fabric-video-gl.exe

The viewer can be opened before or after the publishers. The default
mode and explicit --discover refresh the catalog every 750 ms, import
up to eight compatible sources, preserve the selected source across
catalog changes, and remove disconnected sources. Press R to refresh
immediately. Left/Right select the source, Space freezes the preview,
Q/Escape exits. The title displays the actual imported address, format,
resolution, source name and frame-arrival count. LIVE refers to recent
frame arrivals, not image-motion classification. Unselected and paused
sources have their handoff semaphores acknowledged without reading or
copying their pixels, preventing the discovery viewer from stalling
them. The selected source is rendered using the existing GPU-only
texture-copy path. No DirectX or desktop capture is used.

    .\build\memory-fabric\Release\fabric-video-gl.exe --list-sources

The explicit --shared manifest mode remains available. --frames N and
--demo retain the synthetic qualification modes; a bare invocation no
longer produces synthetic frames. Publisher processes built before
this change must be restarted with the updated registration support.
Independent GPU-native producers can use video_registration with an
RGV1 export and the existing ready/done protocol. This discovers
published GPU buffers, not private allocations of unrelated apps.
Chrome/VLC or other independent applications must explicitly export
a supported resource to appear in this catalog. Windows build, live
source switching and registry lifecycle qualification are pending.
