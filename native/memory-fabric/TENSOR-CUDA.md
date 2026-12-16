# Native CUDA tensor execution prototype
Uses the CUDA driver provider and synchronous Fabric ownership callback.
No CUDA runtime, NVRTC, nvcc, or Vulkan dependency. Instructions are fixed
trusted PTX templates; no client-provided code. A local trusted adapter maps
logical IDs to authorized Fabric addresses. No new RPC or Docker capability.

Routes: interpreted (one kernel per fused pass), compiled (straight-line PTX
specialization), automatic (first pattern interpreted, second can compile).
Cache: 32 modules, 64 observed patterns, <=64 ops per specialized pass;
automatic stays interpreted when the cache/shape limit prevents compilation.
No eviction, no background compilation. Interpreter supports 8192-op programs
within the portable work limit. Copy is device-to-device, ordered sum is
one GPU thread and limited to 65536 elements to preserve f32 order.
Exp/log use PTX approximations; numerical tolerance is qualified only by
the explicit tests. No parallel reduction, matrix, quantized or Vulkan
tensor provider in this milestone. No implicit fallback after submission.

Build with ROOTS_MEMORY_FABRIC_CUDA_DRIVER=ON. Run:
```powershell
cmake --build build/memory-fabric-native --config Release --target roots-tensor-cuda-check roots-tensor-cuda-ptx-check
ctest --test-dir build/memory-fabric-native -C Release -R "memory-fabric-tensor-(cuda|assembly)" --output-on-failure
$bench = ".\\build\\memory-fabric-native\\Release\\roots-tensor-cuda-check.exe"
foreach ($mib in 64,256,1024) { & $bench $mib }
```
The hardware test checks CPU parity on odd-size views, 5001-op interpreted
fusion, native copy, rejected bindings and promotion/cache hits. Benchmark
uses identical add/scale/relu work, preloads two inputs, and compares unfused,
fused interpreter and specialized kernels. 1 GiB inputs use four bounded
256 MiB chunks to respect the portable work budget. Trial 0 is warmup;
compare later trials. Kernel timing includes all queued copies/kernels,
wall includes plan and metadata/JIT. logical_GBps counts nominal tensor
reads/writes per executed pass, useful_GBps counts input/output bytes only;
neither is a physical memory controller measurement. Payload upload during
setup and full output verification readback are excluded from compute
timing and reported separately; no tensor payload transfers in execute().
Next: Vulkan implementation of the same plan, parallel reduction with
explicit numerical policy, and persistent owner/Docker graph integration.
