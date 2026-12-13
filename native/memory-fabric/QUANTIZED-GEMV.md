# Native quantized K-block GEMV

Standalone primitive for the subgraph lowering layer. No changes to
the tensor ISA, graph planner, llama adapter or existing execution owner.
Q4_K (144 bytes per 256 weights) and Q6_K (210 bytes per 256 weights)
match the packed K-block layouts in pinned GGML b11960. FP32 input/output;
row-major weights; columns divisible by 256. One block of 256 threads
per output row, decode each weight in a register, FP32 FMA accumulation
and fixed shared-memory reduction. No whole-weight FP16 expansion,
tensor payload transfers inside execution, CUDA runtime or Vulkan.
This is a first correctness kernel, not an optimized Tensor Core MMQ.

The input and weight regions are read-only for the duration of execution.
Fabric validates the addresses and retains their registrations under its
owner lock until the CUDA event retires. Output must not share a
registration with either input. This is synchronous at the graph boundary
and does not yet lower an entire subgraph or implement asynchronous
cross-kernel dependencies. The graph integration should reuse these
operations and later share the execution stream and modules.

Build:
    cmake --build build/memory-fabric-native --config Release --target roots-quantized-gemv-check
    ctest --test-dir build/memory-fabric-native -C Release -R "memory-fabric-quantized-(reference|gemv)" --output-on-failure
    .\build\memory-fabric-native\Release\roots-quantized-gemv-check.exe 4096 4096
    .\build\memory-fabric-native\Release\roots-quantized-gemv-check.exe 11008 4096

Tests encode synthetic independently generated logical values with
varying scales, minima, nibbles, high bits and signed scales; compare each
decoded value, then GPU output against a double-accumulation CPU reference.
All values in the fixtures are exactly representable dyadic fractions.
This is not yet parity on real GGUF weights or GGML's quantized dot-product
accumulation. Trial 0 includes module JIT in wall time; kernel time is
event-bracketed and excludes upload and verification. Packed GB/s counts
logical weight bytes only, not actual memory-controller traffic. GPU
check skips with code 77 if no device; CPU fixture test still runs if
the driver import library is available. Other quantizations, mixed
precision, batched matmul, normalization, attention and actual token parity
remain to be integrated. Keep GGML as a reference until qualified.
