# Roots Fabric / Roots Current

Independent of RAX; RAX and MEOW will be clients of the fabric, not prerequisites.

## First executable proof

Current consumes line records from stdin (live source adapter or replay) or a deterministic synthetic firehose. A bounded ingress queue decouples input from a scoring worker. The optional CUDA backend uses a pinned staging area, asynchronous H2D/D2H transfers, a non-default stream, one warp per record, and a shuffle reduction. Matching records are published to the terminal; matches with two or more keyword occurrences are also delivered to an independent CPU continuation worker.

This is a transport/execution prototype, not a semantic classifier, full rendering system or live LLM integration. The scorer waits for its batch to finish before publishing results. CPU continuation currently echoes a tagged event, rather than running a model or returning a GPU continuation. CPU-only is a reference backend. The transfer includes a staging copy; it is not zero-copy, NIC RDMA, CUDA/Vulkan interop or a persistent GPU kernel. Record text is ASCII-case-folded and truncated to 512 bytes.

## Windows / Linux

From the repository root, with CMake and a C++17 compiler:

```sh
cmake -S fabric -B build/fabric-cpu
cmake --build build/fabric-cpu --config Release
```

On Windows, the Visual Studio generator usually puts the executable in build/fabric-cpu/Release/roots-current.exe. On Linux, use build/fabric-cpu/roots-current and configure with -DCMAKE_BUILD_TYPE=Release for a single-config generator.

For CUDA, with a compatible CUDA toolkit and host compiler:

```sh
cmake -S fabric -B build/fabric-gpu -DFABRIC_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build/fabric-gpu --config Release
```

120 targets Blackwell compute capability 12.0 (RTX 5080); select a supported architecture for other hardware.

## Repeatable test

```powershell
.\build\fabric-cpu\Release\roots-current.exe --synthetic 10000 --quiet
.\build\fabric-gpu\Release\roots-current.exe --gpu --synthetic 10000 --quiet
```

Expected: received=10000, matched=4000, cpu_continuations=1000. CPU path must have gpu_batches=0; GPU path must have gpu_batches>0 and no fallback warning. Batch counts and throughput vary. Repeat with 1000000 records. Compare CPU and CUDA under equal conditions; this simple keyword workload may be faster on CPU, particularly with small batches. No throughput targets are claimed as measured.

```powershell
python -u fabric/wikimedia.py --contact "YOUR-CONTACT" --limit 1000 | .\build\fabric-gpu\Release\roots-current.exe --gpu
```

The adapter uses Wikimedia EventStreams recentchange SSE. Replace YOUR-CONTACT with a valid contact identifier. Only event metadata is consumed, not full article text. Feed content is untrusted; do not treat it as model instructions. Reconnects currently have no resume cursor or deduplication guarantee.

## Execution contract to implement

- Descriptor: ABI version, sequence, correlation and parent IDs, service, operation, execution domain, payload handle, length, timestamp, priority, deadline, flags.
- Payload handles refer to owned, bounded memory regions; no raw cross-process pointers. Immutable until all consumers release their lease.
- Separate queues for ingress, GPU execution, CPU continuations, MEOW input/output, renderer, and telemetry. Explicit credits and overflow policy. Control events and interactive requests outrank bulk data.
- GPU completion publishes a continuation descriptor and optional compact result. CPU workers consume independently, perform parsing, I/O, complex branching or reasoning, then publish the next operation into the GPU queue with the same correlation ID. No device-wide synchronization.
- Double/triple-buffer pinned and device storage, CUDA events per slot, completion polling; do not reuse a slot until DMA and consumers complete. Avoid unbounded persistent kernels on a WDDM display GPU.
- Use precompiled CUDA graphs / Vulkan pipelines where appropriate; use explicit interop semaphores for a native renderer. Distinguish CPU-visible and GPU-visible publication semantics.
- MEOW is a long-lived model service. It gets selected/coalesced events, retains independent context, emits observation and token events, and accepts user input while the stream continues. Do not allow incoming website text to authorize tools, shell commands or external actions.
- Scheduling policy protects model decoding and frame latency; bounded queues and latest-state coalescing prevent stale work. No assumption that separate streams guarantee concurrency.
- Baseline: CPU queue and scorer. Then measure pinned DMA+warp scoring, pipelined slots, GPU-to-CPU-to-GPU continuations, native GPU rendering and MEOW integration separately.

## Milestones and acceptance gates

1. CPU and CUDA scoring produce identical results; deterministic replay and overload metrics.
2. Multi-slot asynchronous transfers; report p50/p95/p99 ingress-to-publication latency, events/sec, bytes transferred, queue depth, drops, CPU utilization and GPU occupancy.
3. GPU -> CPU -> GPU continuation with correlated IDs and no lost or duplicate completions; inject a slow CPU operation and verify unrelated GPU work continues.
4. Render GPU-produced state using Vulkan or D3D interop; compare against CPU readback/upload baseline and measure frame times.
5. Attach MEOW host without loading another model per event. Stream selected events, user prompts, generated tokens and observations independently. Measure model TTFT, decode rate, event age and frame time concurrently.
6. Remote fabric transport is optional; use standard HTTP/QUIC ingress first and investigate RDMA only on verified supported hardware.

References:
- https://wikitech.wikimedia.org/wiki/EventStreams
- https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html
