# Roots Android native adapter
Android uses the existing `Roots::Runtime`, memory fabric, RCP/RCT
assembly and RAX Plan. No separate llama inference frontend, allocator,
tensor instruction set or model runtime is built by this target.

## Build
From the existing Windows checkout:

    .\scripts\Build-AndroidModelApi.ps1 -Sdk G:\sdk -Vulkan -Push

The script builds in build/mobile-native-vulkan (or mobile-native-cpu),
not the previous llama-based build directory. The NDK supplies Vulkan
headers and library; a desktop Vulkan SDK is not required. -Push deploys
the native binaries and runs on-device packed, DMA, GGUF and mixed
assembly checks. It does not install an APK or replace the existing app.

GGUF requires only the pinned b11960 `ggml-base` metadata dependency.
No llama target, model definitions, tokenizer, sampler, GGML CPU backend,
KleidiAI or GGML Vulkan backend is configured. -GgmlDir accepts an existing
pinned ggml directory; the script reuses the prior cached checkout when
present. Otherwise CMake fetches the pinned source but only builds ggml-base.
Use -NoGguf for RCT/RAX raw ranges and ONNX without any GGML.
The HTTP/JSON headers are independently pinned. ONNX uses the matching
official ONNX Runtime Android 1.23.2 AAR; -OrtRoot supplies a cached
extraction, -NoOnnx explicitly omits it.

## Existing native API
- roots/dma.hpp binds symbolic objects to the existing fabric, reads model
  ranges through a bounded or direct RAM ingress, and executes mixed programs.
- roots/vulkan.hpp registers the existing Vulkan provider and copy context.
  The same fabric Move uses native Vulkan copy when compatible; the
  mapped reference TensorProvider executes CPU tensor operations on
  coherent mapped Vulkan buffers. This is not GPU tensor computation.
- roots/gguf.hpp uses GGML-base for metadata only, the existing RAX
  checked source for named tensor ranges, and existing GGML metadata
  lowering for the Roots tensor dtype and dimensions.
- roots/projection.hpp emits existing matmul_quantized or dense instructions.
- roots/rax.hpp implements the existing mixed::TensorProvider interface.
  Single supported packed projections use the shared RAX Plan and CPU
  runner on borrowed RAM spans. Other supported assembly uses the existing
  mapped reference. No hidden activation quantization or dense weight copy.
- RCT MatrixProgram, RCP page directories and packed execution remain
  in the computational-tensor library. RAX Plan, direct packed arithmetic,
  and CPU/NEON paths remain in rax-reference. Android headers only alias
  these shared implementations.

Example with caller-owned registrations:

    auto op = roots::runtime::projection(rows, cols, roots::runtime::isa::dtype::q4_0);
    roots::runtime::MixedRaxCpuProvider provider(4);
    runtime.execute_mixed(owner, {op}, bindings, {}, &provider);

The existing tiered and intent APIs can use the same TensorProvider.
Native GPU tensor submission is a separate hardware backend task:
CUDA instructions cannot execute merely by replacing their pointers.

## Service
One resident projection or ONNX model per process. Local immutable model
files only; authenticated loopback. Set ROOTS_RESIDENT_API_KEY to a strong
local secret and run from /data/local/tmp/roots-model-api with LD_LIBRARY_PATH=.

    ./roots-mobile-api gguf /data/local/tmp/plamo.gguf --tensor TENSOR_NAME --threads 4
    ./roots-mobile-api rax /data/local/tmp/plamo.gguf --tensor TENSOR_NAME --threads 4
    ./roots-mobile-api rct /data/local/tmp/package --id 0 --threads 4
    ./roots-mobile-api rwm /data/local/tmp/weights/0.rwm --threads 4
    ./roots-mobile-api onnx /data/local/tmp/model.onnx --provider auto --threads 4

Use the actual GGUF tensor name. gguf accepts FP32 activations and runs
the existing typed assembly with RAX CPU dispatch for supported quantized
matrices. rax accepts explicit signed int8 codes and selects Q4_0/Q4_K
from the named GGUF tensor. Raw RAX modes rax-q4_0/rax-q4k also accept
--offset, --rows and --cols. RCT uses the existing packed archive decoder
and shared CPU matrix runner, not the raw GGUF base.

GET /health, GET /v1/models and POST /tensor require Bearer authentication.
POST /tensor for RCT/RAX/GGUF accepts {"data":[...]}. ONNX accepts
{"inputs":[{"name":"input_ids","dtype":"int64","shape":[1,3],"data":[1,2,3]}]}.
ONNX typed numeric/bool and FP16/BF16 bit-pattern inputs are supported,
using ONNX Runtime graph optimization with CPU/XNNPACK selection.
ONNX graph import into native Roots assembly is not implemented.

## Qualification boundary
The previous experimental llama-backed generation path is deliberately
removed from this standalone build. Full native PLaMo text generation
requires its graph and tokenizer implementation in Roots; full RCT/RAX
model orchestration and native Vulkan compute remain unfinished.
POST /completion explicitly returns 501 rather than silently falling
back to llama or claiming generation from a single projection.
The existing production overlay is not switched until those paths pass
full model qualification. Device parity, throughput and memory measurements
are still required. No Android speedup is asserted from host fixture tests.
