# Roots Fabric / Roots Current

Independent of RAX; RAX and MEOW will be clients of the fabric, not prerequisites.

## First executable proof

Current consumes line records from stdin (live source adapter or replay) or a deterministic synthetic firehose. A bounded ingress queue decouples input from a scoring worker. The optional CUDA backend uses a pinned staging area, asynchronous H2D/D2H transfers, a non-default stream, one warp per record, and a shuffle reduction. Matching records are published to the terminal; matches with two or more keyword occurrences are also delivered to an independent CPU continuation worker.

This is a transport/execution prototype, not a semantic classifier, full rendering system or live LLM integration. Phase 2 has three reusable pinned/device slots, each with an independent stream and completion event. The scorer submits multiple batches before collecting the oldest; actual hardware overlap is not assumed. CPU continuation computes a text digest, then a separate return worker batches compact correlated continuations and launches a GPU resume kernel, validating the returned sequence and value. This is not MEOW reasoning yet. CPU-only is a reference backend. The transfer includes a staging copy; it is not zero-copy, NIC RDMA, CUDA/Vulkan interop or a persistent GPU kernel. Record text is ASCII-case-folded and truncated to 512 bytes.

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

Expected: received=scored=10000, matched=4000, escalated=cpu_continuations=resumed=1000, mismatches=gpu_failures=0. CPU path must have gpu_batches=gpu_resumed=0; GPU path must have gpu_batches>0 and gpu_resumed=1000. Any CUDA failure or correlation mismatch returns a nonzero exit code. Batch counts and throughput vary. Repeat with 1000000 records. Compare CPU and CUDA under equal conditions; this simple keyword workload may be faster on CPU, particularly with small batches. No throughput targets are claimed as measured.

```powershell
python -u fabric/wikimedia.py --contact "YOUR-CONTACT" --limit 1000 | .\build\fabric-gpu\Release\roots-current.exe --gpu --show-all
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

## Phase 2: pipeline and continuation acceptance

User-reported phase 1 RTX 5080 result: 1,000,000 synthetic events in 0.388317 seconds, 2,575,220 events/sec, 400,000 matches, 100,000 CPU continuations, 3,907/3,907 GPU scoring batches. This was the simpler echo-only continuation path, so compare phase 2 against its own CPU and one-slot controls.

```powershell
.\build\fabric-cpu\Release\roots-current.exe --synthetic 1000000 --quiet
.\build\fabric-gpu\Release\roots-current.exe --gpu --slots 1 --synthetic 1000000 --quiet
.\build\fabric-gpu\Release\roots-current.exe --gpu --slots 3 --synthetic 1000000 --quiet
```

Expect scored=1000000, matched=400000, escalated=cpu_continuations=resumed=100000, mismatches=0, gpu_failures=0. GPU mode should report gpu_resumed=100000. peak_gpu_inflight reports submitted-but-not-collected slots, not measured concurrent execution. gpu_bytes is successful H2D plus D2H payload bytes, not measured bus traffic. score_batch_latency_us_p50/p95/p99 samples the oldest admitted item in each batch until score collection (not the full end-to-end latency of every record). Samples are capped at one million batches. No timing result is guaranteed.

```powershell
python -u fabric/wikimedia.py --contact "YOUR-CONTACT" --limit 50 |
  .\build\fabric-gpu\Release\roots-current.exe --gpu --show-all --escalate-all
```

--show-all prints nonmatching events as well. --escalate-all sends every record through the CPU and return path, even with zero keyword matches; use it for a bounded test, not a high-volume production stream. Expect received=scored=escalated=cpu_continuations=resumed=gpu_resumed=50, with zero failures/mismatches. Matching count depends on actual feed content. A valid contact identifier is requested by Wikimedia.

To test backpressure, run --gpu --synthetic 10000 --cpu-delay-us 100 --quiet. The slow CPU worker is independent, but the finite queues intentionally backpressure ingress once full. The current prototype does not yet isolate interactive control lanes or guarantee frame latency under overload. No persistent kernel, GPU-native rendering, or MEOW adapter has been implemented yet.
