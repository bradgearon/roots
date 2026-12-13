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
