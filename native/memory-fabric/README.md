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
