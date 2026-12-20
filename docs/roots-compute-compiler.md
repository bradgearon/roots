# Roots compute compiler (CUDA phase 1)

The compute compiler is a separate lifecycle from model weight compression,
RAX numerical operation memo, KV reuse, mesh memo, and sampling. It reuses
the checked-in exact CUDA projection source generator rather than maintaining
a second implementation of the arithmetic. The cache contains executable
CUBINs and small qualification records, not prompt/activation/weight data.

## Stage A: build the host

Windows / Visual Studio 2022, with CUDA and the pinned clean llama.cpp
b11960 checkout. Adjust the checkout path and architecture for the device.

    cmake -S native/roots-llama -B build/roots-compute -G "Visual Studio 17 2022" -A x64 -DROOTS_LLAMA_SOURCE=U:/llama-roots-stock -DROOTS_LLAMA_CUDA=ON -DROOTS_LLAMA_VMM=ON -DROOTS_LLAMA_LIVE_GRAPH=ON -DROOTS_LLAMA_RAX_PROBE=ON -DROOTS_RAX_NATIVE_EXECUTABLE_CACHE=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DROOTS_COMPUTE_HOST_IPO=ON
    cmake --build build/roots-compute --config Release --target roots roots-rax-host --parallel 4

The native CUDA translation unit is compiled once into the existing
numerical library, separately from the C++ host. ROOTS_COMPUTE_HOST_IPO
enables supported Release C++ link-time optimization for the two executable
targets. It is off by default and does not turn on fast math or device LTO.
If using ROOTS_LLAMA_RAX_RUNTIME_LIB, rebuild the external numerical archive
from this same revision first: it now exports compile_compute_kernel.

## Stage B: compile model compute programs

    $roots = ".\build\roots-compute\Release\roots.exe"
    $model = "R:\models\llm\model.gguf.rootsmap"
    $env:ROOTS_RAX_NATIVE_CACHE_DIR = "U:\RootsCache\ComputeCompiler"
    & $roots compile-compute --model $model --plan-only
    & $roots compile-compute --model $model --device 0

Direct equivalent:

    .\build\roots-compute\Release\roots-rax-host.exe --compile-compute --model $model --device 0

The planner reads the GGUF tensor directory through the existing GGUF /
RootsMap metadata reader. It does not load all weights or allocate model VRAM.
It deduplicates by quantization, rows, columns, expert count, active slots,
input vectors, arithmetic route, and direct/indirect/dense ABI. Only
legal Q5_0/Q8_0/Q4_K/Q5_K/Q6_K projection geometries whose byte extent
matches metadata are included. Q4_K/Q5_K shared and paired variants are
included. Compilation uses the selected CUDA device's actual SM, not the
build's assumed architecture. Unsupported tensors remain on the existing
runtime. Plan-only requires no device initialization.

NVRTC produces CUBINs from the same generated source as runtime discovery.
An existing checksummed image with the same key is reused. Run the command
twice: the second run should report disk_hits for the same candidates, zero
new compiled images and zero failed. A partial build returns nonzero rather
than claiming full success. The compiler is explicit and synchronous; it
does not run during ordinary model startup. The .rax extension is the
existing CUBIN archive format, not a numerical RAX memo file.

Alternatively configure with -DROOTS_COMPUTE_MODEL=<absolute model path>
and -DROOTS_COMPUTE_DEVICE=0 and invoke the explicit roots-compile-model
CMake target. It depends on the host build and is not part of ALL.

## Stage C: qualify and select programs, separately from normal inference

Compilation proves the compiler accepted the code, not numerical parity.
The existing verification path requires two real non-memoized bitwise
matches to the reference output and, for fused candidates, the existing
two-sample timing gate. Perform this in an explicit qualification session:

    $env:ROOTS_RAX_NATIVE_CACHE = "1"
    $env:ROOTS_COMPUTE_USE_QUALIFIED = "0"
    $env:ROOTS_COMPUTE_QUALIFY = "1"
    & $roots run --model $model --context 8192 --elastic-kv --tokens 256 --prompt "Explain how a shader compiler specializes GPU instructions."

Use a fresh prompt or a separate test numerical memo directory if needed;
memo hits do not qualify a kernel. Only reached and successfully audited
shapes get a qualification receipt. A qualification run can also compile
previously unobserved shapes. Look for roots_compute_admission=persisted.
This flag is independent of ROOTS_RAX_VERIFY_STARTUP, which controls broader
model verification and can change runtime placement/prefill policy.
The explicit qualification session can be slower. It is not the performance
benchmark.

## Stage D: reuse during normal execution

    Remove-Item Env:ROOTS_COMPUTE_QUALIFY -ErrorAction SilentlyContinue
    $env:ROOTS_COMPUTE_USE_QUALIFIED = "1"
    & $roots run --model $model --context 8192 --elastic-kv --interactive

This experimental opt-in is load-only. The worker loads checksummed CUBINs
with a matching qualification receipt, bound to source/shape, binary
checksum, GPU UUID, driver API version and CUDA runtime version. Existing
compiler source and toolkit identifiers remain in the executable key.
No production shadow checks, NVRTC compilation or timing trials are
performed on this route. Missing/incompatible/corrupt/unqualified entries
fall back to the compiled reference. The host binds device modules outside
graph capture; asynchronous publication can trigger graph recapture.
Look for roots_compute_admission=restored and rax_native_dispatch=yes.
The original default route stays unchanged if the opt-in is unset.
Disable with ROOTS_COMPUTE_USE_QUALIFIED=0.

The default cache remains %LOCALAPPDATA%/Roots/RaxExecutableCache/v1 on
Windows (XDG cache on Linux). ROOTS_RAX_NATIVE_CACHE_DIR overrides only
this executable cache, not numerical memo/KV. Existing local archives are
checksummed for accidental corruption, not authenticated against malicious
local modifications. A changed generator or toolkit produces a new key;
this branch changes the generator identity, so previously generated images
will not be reused under the new key. GPU-specific receipts are separate
from shareable SM-specific images.

## Validation and limitations

- The restart GPU regression now includes an explicit qualification and
  a third process with load-only reuse for dense and routed fixtures.
  It requires real native dispatch, no new compilation or qualification,
  and unchanged cached image/receipt file timestamps.
- Build the standalone reference suite with ROOTS_RAX_CUDA=ON and run
  ctest -C Release -R "rax-(native|dense|glu)-cache-restart" --output-on-failure.
- These changes have not yet been compiled or tested on the target GPU.
  Compare novel prompts with and without ROOTS_COMPUTE_USE_QUALIFIED
  under the same model, context, sampling and memo policy.
- Current support is limited to the existing CUDA packed projection
  kernels, including their fused activation variants. GLU group-specific
  qualification is not restored in production; those groups retain their
  previous fallback. Attention, Vulkan and general arbitrary graph
  compilation, broader kernel search and full model-level autotuning are
  subsequent work. A compiled cache alone is not a throughput guarantee.
- Two real parity samples are a practical qualification gate, not formal
  proof of arithmetic correctness for all inputs. Use the opt-in only
  after checking end-to-end output/logit parity on target models.
