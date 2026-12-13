# Native address execution and promotion

The logical address contract (hardware ID, registration, generation and
offset) is the public interface. It does not itself execute instructions
or authorize physical DMA. Native provider code resolves it to valid
device memory under owner scope.

For NVIDIA, native-cuda-provider.h implements pinned system RAM,
device allocations, native RAM-to-VRAM copies on a dedicated CUDA
driver stream, and a read-only PTX reduction on a separate compute
stream. The transfer retires before publishing the region. No Vulkan,
CUDA runtime library, nvcc or cuBLAS is linked. The CUDA driver and
toolkit headers/import library are required to build. Normal provider
code never maps raw hardware addresses. The native context is shared
and restored on the calling thread.

    cmake -S native/memory-fabric -B build/memory-fabric-native -DROOTS_MEMORY_FABRIC_VULKAN=OFF -DROOTS_MEMORY_FABRIC_CUDA_DRIVER=ON
    cmake --build build/memory-fabric-native --config Release --target roots-native-cuda-residency-check
    ctest --test-dir build/memory-fabric-native -C Release -R memory-fabric-native-cuda-residency --output-on-failure

Optional size sweep (Windows):
    .\build\memory-fabric-native\Release\roots-native-cuda-residency-check.exe 256

Test: two synthetic immutable regions, one GPU slot, RAM retains both.
GPU reduction validates contents via a known sum, repeated GPU hits
avoid copies, and evicted regions re-promote from pinned RAM without
source reload. Only scalar results are read back. Sum validation is not
an exhaustive byte comparison. Transfer bandwidth includes host-side
submission/event wait, excludes allocation, source population and
kernel execution; not measured physical copy-engine utilization.

The tiered owner currently serializes operations. A separate transfer
stream is in place but compute/transfer overlap, event-backed leases
and asynchronous eviction are future work. Native provider supports
NVIDIA only. Other hardware needs a compatible provider/runtime, with
CPU or Vulkan as optional alternatives. No claim of arbitrary GPU
execution or direct storage peer DMA. This does not replace the
qualified llama Vulkan path; the llama adapter still needs native
backend integration and model-specific graph/KV correctness.

## Completion-gated native batch pipeline

The standalone batch path now retains all pinned sources and two distinct
GPU slots until both CUDA streams retire. Copy and compute use separate
streams; per-region events order consumers and prevent a slot overwrite
until its previous consumer finishes. Compare identical serial and
pipelined graphs, with matching transfers, kernel counts and allocations.

    cmake --build build/memory-fabric-native --config Release --target roots-native-cuda-pipeline-check
    ctest --test-dir build/memory-fabric-native -C Release -R memory-fabric-native-cuda-pipeline --output-on-failure
    .\build\memory-fabric-native\Release\roots-native-cuda-pipeline-check.exe 64 16 8 3

Arguments: region MiB, reduction rounds per stage, number of stages,
paired repeats. Test both transfer-dominated and compute-heavy cases.
Every stage must return the exact expected integer sum. CUDA event
interval intersection estimates concurrent activity; it is not a
hardware utilization counter. Wall time includes submission and stream
drain, excludes allocations, input initialization, JIT warmup, result
readback and event reporting. The scalar output has its own timing.

This is a scoped batch operation under the existing fabric owner lock.
It does not yet implement a general concurrent residency lease scheduler
or llama inference, and its measured speedup must not be extrapolated
directly to tokens per second.

## Scoped retained-region scheduling

A pure address-based planner now optionally retains immutable region
contents inside a known ordered batch. It chooses an empty slot first,
then the region with the farthest next use. A hit avoids the copy
entirely. A slot overwrite waits on its last consumer (including hits).
All source addresses and slot lifetimes remain scoped to the batch;
the plan is not a persistent cache across calls. The backend still
validates each range and drains both streams.

The original overlap test now changes contents on every slot reuse.
The previous 0,1,0,1 pattern did not independently test this hazard.
The cache benchmark compares two pipelined schedules with identical
kernels, two GPU slots, and three immutable RAM regions. Its known
0,1,0,2 pattern yields three hits and five transfers in eight stages.
The checksum is a reduction, not a proof of every byte.

    cmake --build build/memory-fabric-native --config Release --target roots-native-cuda-pipeline-check roots-resident-batch-plan-check
    ctest --test-dir build/memory-fabric-native -C Release -R "memory-fabric-(native-cuda-(pipeline|cache)|resident-batch-plan)" --output-on-failure
    .\build\memory-fabric-native\Release\roots-native-cuda-pipeline-check.exe 256 16 8 3 cache

This does not yet connect batch slots to the cross-request residency
controller or a real model. It provides a bounded policy for a later
event-backed lease scheduler. For arbitrary workloads without future
knowledge use a different eviction policy.

## Timing-aware residency policy qualification

The 64 MiB retained batch won, but short 256 and 512 MiB retained
batches lost despite fewer transfers. Avoided bytes are not equivalent
to avoided critical-path time. The optional timing-aware planner
models copy and compute streams, slot consumer retirement and hits.
A bounded beam searches alternative slot choices, compares both
established policies, and minimizes modeled completion time. It is
not a guarantee of fastest hardware execution.

The adaptive benchmark calibrates on the same uncached workload,
rotates three modes (uncached, retained, timed), validates exact sums
and transfer counts, and selects by measured median paired wall plus
plan time with majority wins and at least 1% reduction. Results
exclude common setup, event creation and scalar readback as before.
The selection is benchmark-local, not an installed global policy.
A third-slot variant tests the VRAM capacity/latency tradeoff; all
three modes use the same slot budget in each invocation.

    .\build\memory-fabric-native\Release\roots-native-cuda-pipeline-check.exe 256 16 8 3 adaptive 2
    .\build\memory-fabric-native\Release\roots-native-cuda-pipeline-check.exe 256 16 8 3 adaptive 3

Three slots can hold all three synthetic regions; this is still scoped
batch residency, not a claim of persistent model caching across calls.

## Exclusive cross-request residency session

native-cuda-resident-session.h owns a private fabric, pinned immutable
RAM regions, fixed-size GPU slots, streams and execution module. Slot
identities survive across completed requests; the first hit of a new
batch needs no earlier batch event because both streams have drained.
Only the exclusive session can seed the warm planner. Errors clear
all GPU tags, and source version invalidation clears matching tags
before releasing RAM. trim_device frees GPU slots without reloading
the RAM backing. The caller supplies trusted immutable source versions
and an initializing loader (a RootsMap region loader is compatible with
the nonqueued path); pinned allocations do not opt in to direct disk IO.
RAM budget is fixed with explicit invalidation, not automatic eviction.
No arbitrary external writes or borrowed addresses are permitted.

    cmake --build build/memory-fabric-native --config Release --target roots-native-cuda-session-check roots-resident-batch-plan-check
    ctest --test-dir build/memory-fabric-native -C Release -R "memory-fabric-(native-cuda-session|resident-batch-plan)" --output-on-failure
    .\build\memory-fabric-native\Release\roots-native-cuda-session-check.exe 256

The synthetic test uses three RAM regions and three GPU slots. After
device trim, three promotions populate the working set; the next
request has eight hits and no promotion. It checks changed version
contents and stale key rejection. Cold/hot timing is batch wall time
excluding setup, allocation and readback; not end-to-end model latency.
The first version uses the inexpensive warm retention planner, not the
timing-aware search for oversubscribed working sets. It is a single
process, synchronous request owner, not a cross-process daemon or
general execution graph/KV implementation. Existing cold benchmark
policies remain unchanged.
