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

- RAM blocks use zeroed native memory, outside the GC. The heap owns their
  lifetime; dispose buffers and heap. The CPU callback is synchronous and
  exclusive: do not reenter the heap, spawn work that waits on it, or retain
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
  configured headroom when supported. No background pressure monitor; call
  RebalanceGpu periodically or TrimGpuTo proactively before launching another GPU workload. Native arena
  padding, shared slabs and driver usage differ from logical byte counts.
- One global heap lock and synchronous native calls; this is a correctness
  baseline. CPU callbacks hold the lock. RAM currently allocates per object.
- HTTP/TLS uses one reusable host staging buffer, then writes directly into
  mapped VRAM when admitted, or falls back to heap RAM. No intermediate heap
  RAM copy on the GPU path. Limits apply to actual streamed bytes even without
  Content-Length. No NIC registration, TLS offload, or direct GPU receive.
- No arbitrary managed reference graphs, NVMe tier, mesh transport, generic
  collections or GPU query dispatch in this version. These require explicit
  adapters and independent testing. Avoid using this as a general GC replacement.
- Bench output is a smoke comparison, not a fair allocator benchmark: zeroing
  differs; GPU verification above checks mapped bytes only.
