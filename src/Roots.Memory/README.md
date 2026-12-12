# Roots.Memory (experimental)

A .NET 9 package for explicitly owned, reference-free byte allocations. Uses
stable managed buffer identities while moving payloads between ordinary RAM
and the existing Roots Vulkan memory fabric. No custom CLR or service is needed.
This is a source-stage alpha, not a published NuGet package.

```csharp
using Roots.Memory;
using var heap = new DmaHeap(new HeapOptions {
    RamBudget = 2L << 30, VramBudget = 4L << 30,
    GpuHeadroom = 1L << 30
});
using var buffer = heap.Allocate(1024 * 1024);
buffer.WithCpuSpan(span => span.Fill(42));
bool migrated = buffer.TryPromote();
using var http = new HttpClient();
var receiver = new DmaHttpClient(http, heap);
using var payload = await receiver.GetAsync("https://example.com/data", 64L << 20);
// Payload.Segments are stable, individually readable and migratable.
long remainingGpuBytes = heap.TrimGpuTo(0);
// Alternatively call heap.RebalanceGpu() periodically to recover headroom.
```

## Build / local package

```powershell
dotnet run --project tests/Roots.MemoryChecks -c Release
dotnet pack src/Roots.Memory -c Release -o artifacts/nuget
cmake -S native/dotnet-memory -B build/dotnet-memory
cmake --build build/dotnet-memory --config Release
$env:PATH = "$(Resolve-Path build/dotnet-memory/Release);$env:PATH"
dotnet run --project tests/Roots.MemoryChecks -c Release -- --gpu
dotnet pack src/Roots.Memory -c Release -o artifacts/nuget -p:RootsNativeRid=win-x64 -p:RootsNativeLibrary="$(Resolve-Path build/dotnet-memory/Release/roots_memory_native.dll)"
```

For the hardware check, copy the native DLL into the test output directory if
the loader does not search PATH. Linux: build with the Vulkan SDK and set
LD_LIBRARY_PATH to the build directory or pack the .so with linux-x64.
GPU selection is Vulkan enumeration order (DeviceIndex). RAM-only runs without
the native library. Check GpuEnabled and GpuUnavailableReason. RequireGpu turns
initialization failure into an exception.

## Ownership and performance contract

- RAM blocks use zeroed slices from bounded reusable native slabs, outside the GC. The heap owns their
  lifetime; dispose buffers and heap. The CPU callback is synchronous and
  exclusive: do not reenter any heap on the callback thread or retain
  pointers. The span is not an asynchronous lease.
- GPU backend reuses segmented arenas and coherent mapped device-local Vulkan
  memory; data is copied through CPU-visible mappings. Not physical peer DMA,
  not shader execution, not an independent GPU readback test.
- Promotion is transactional for the source; a failed upload leaves RAM
  authoritative. RAM pressure spills least-recently-used eligible buffers into GPU memory
  (configurable, no GPU eviction during spill). LRU demotion is attempted
  at the logical GPU limit; it is
  skipped if insufficient RAM. TrimGpuTo returns remaining logical GPU bytes;
  it cannot evict another application's allocations.
- VK_EXT_memory_budget is advisory and optional. Admission observes budget and
  configured headroom when supported. A background monitor calls RebalanceGpu every second by default; set
  GpuPressureInterval to TimeSpan.Zero to disable. TrimGpuTo proactively before launching another GPU workload. Native arena
  padding, shared slabs and driver usage differ from logical byte counts.
- GPU transfers and metadata use one heap lock; CPU callbacks on distinct
  buffers can run concurrently without that lock. Active CPU leases cannot
  migrate or be released. Same-buffer concurrent operations and disposal
  of a heap with active leases throw instead of invalidating pointers. RAM uses reusable bounded slabs; RamReservedBytes includes padding and cached slabs. TrimRam releases only empty slabs.
- HTTP/TLS uses two reusable host staging buffers by default (one read ahead,
  one being copied); set pipeline:false for single-buffer ingress. It writes into
  mapped VRAM when admitted, or falls back to heap RAM. No intermediate heap
  RAM copy on the GPU path. Limits apply to actual streamed bytes even without
  Content-Length. No NIC registration, TLS offload, or direct GPU receive.
- No arbitrary managed reference graphs, remote mesh transport, generic
  collections or GPU query dispatch in this version. These require explicit
  adapters and independent testing. Avoid using this as a general GC replacement.
- Bench output is a smoke comparison, not a fair allocator benchmark: zeroing
  differs; GPU verification above checks mapped bytes only.

## Standard .NET memory pool

```csharp
using var pool = new DmaMemoryPool<float>(budget: 64L << 20);
using var owner = pool.Rent(1024);
owner.Memory.Span.Fill(1.0f);
using var pin = owner.Memory.Pin();
```

The standard pool has an independent RAM budget and CPU-resident leases
(ordinary Memory<T> can escape, so automatic relocation is unsafe).
Disposal stops new rentals; outstanding owners and native pins retain their
backing until released. Do not use Memory or Span after its owner is disposed
or race access with disposal; keep the owner alive while using a native span.
Use stable DmaBuffer handles for migratable storage instead.

Store copies a complete initialized payload and skips redundant RAM zeroing;
Allocate and MemoryPool rentals still clear their exposed bytes. CI publishes
managed-only packages and a Linux native-inclusive package as workflow artifacts.
The Windows native-inclusive package is built locally with the commands above.

## Storage tier and current native fabric

Merged windows-native-gds at f431dea2100124f77491bd0d892e316ea3bfe884.
Vulkan readback uses the fabric's cached host staging and automatic transfer
queue selection; UsesGpuReadback reports whether the context was established.
Set GpuReadbackChunkBytes=0 to use mapped reads. Edge bytes may still use
mapped reads; no physical peer DMA or dedicated copy-engine claim.

On Windows, opt into the existing memory-mesh mapped file provider:

```csharp
using var heap = new DmaHeap(new HeapOptions {
    RamBudget = 2L << 30, VramBudget = 4L << 30,
    StorageBudget = 32L << 30, StorageDirectory = @"R:\roots-spill"
});
using var b = heap.Allocate(1 << 20);
b.TrySpillToStorage();
b.TryDemote(); // RAM
```

When RAM is full, eligible allocations spill to GPU then storage; GPU eviction
can spill to storage when RAM is full. GPU/storage transfers use bounded host
staging, independent of the heap RAM budget. Storage is temporary mapped files,
not guaranteed nonresident physical pages, direct NVMe DMA, durable storage or
an encrypted vault. Choose a private directory on a suitable local volume.
The OS manages file cache and can report disk-full or mapped I/O failures.
Storage is opt-in and currently Windows-only; configured storage initialization
errors are explicit. StorageBudget limits logical backing bytes. Per-buffer
length remains int-sized; storage is not a transparent CLR heap.

Storage-only build/test without the Vulkan SDK:

```powershell
cmake -S native/dotnet-memory -B build/dotnet-storage -DROOTS_DOTNET_VULKAN=OFF
cmake --build build/dotnet-storage --config Release
$env:PATH = "$(Resolve-Path build/dotnet-storage/Release);$env:PATH"
dotnet run --project tests/Roots.MemoryChecks -c Release -- --storage
```

Full native build includes both libraries on Windows. Pass
-p:RootsStorageLibrary=<path to roots_memory_storage.dll> together with the
existing Vulkan library packing options. Use --gpu --storage for the combined
hardware test. GPU readback staging and storage transfer staging are separate
from logical heap budgets.

The Windows storage CI builds the provider without Vulkan and runs the storage
contract, including automatic RAM spill and explicit storage release. Mapped
file I/O faults can be process-fatal; do not use on removable/unreliable media.

## Rolling file ingress (.NET, Windows)

Merged fabric revision a9c793b290f4f4f795172d0abf3374e2f8127f9f.
Use the current Windows rolling GPU loader for trusted local files:

```csharp
using var buffer = heap.TryLoadGpuFile(@"R:\data.bin", out var stats);
Console.WriteLine(stats);
heap.TrimFileIngress(); // release cached host ring, not the live allocation
```

The GPU context uses its existing transfer queue, exclusively synchronized
under the heap lock. The rolling path reads into reusable Vulkan-owned coherent
nonlocal host staging and submits GPU copies to device-local allocations.
Defaults: 32 MiB chunks, eight slots, 256 MiB payload ring. Set
FileIngressChunkBytes / FileIngressDepth to tune. The ring is lazily allocated
and reused, independently of the logical RAM budget. On unsupported ring
creation or non-four-byte file lengths, the existing mapped Windows ingress
is used instead. Runtime rolling transfer errors propagate rather than silently
reusing partial data. Mode, actual buffered/unbuffered and GPU-copy bytes,
submissions, timing and retained staging are reported. File inputs are limited
to Int32.MaxValue bytes per allocation; this is not the multi-GiB native
model loader. Null means unsupported platform/GPU or denied budget admission.
No direct NIC DMA, no GPU-only allocation claim, and no new Linux pager
interop yet. Ordinary HTTP still uses the separate double-buffered receiver.
The GPU hardware test now includes aligned and unaligned local file imports,
byte comparison and staging trim checks. Rebuild the native DLL for this API.
