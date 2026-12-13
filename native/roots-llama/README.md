# Roots llama adapter (experimental stock-compatible package)

The first small CLI uses the public GGUF reader and llama user-tensor
callbacks in pinned b11960 (8642541b255bfb5dc39cd351a178be09013a55d6).
RootsMap is the byte source, not a llama-specific file format. Its
seekable reader is in ../memory-fabric/rootsmap-reader.h and has no
llama or accelerator dependency. The original GGUF need not be present
when running from a complete immutable ROOTS_STRIPE_1 generation.

Stock llama still owns model placement, allocations, quantized kernels,
activation and KV state. The CUDA backend executes natively without
Vulkan, but may link the CUDA runtime and other upstream CUDA libraries.
This is distinct from the driver-only synthetic memory fabric.
The wrapper does not yet attach GGML allocations to the persistent
Roots native address owner, implement asynchronous batched model loading,
or migrate weights during decode. It uses bounded 1 MiB metadata and
8 MiB tensor staging, synchronous GGML tensor writes, a single resident
model/context and cleared decoder memory between independent requests.
Metadata paging may read a small amount past the metadata boundary.

## Build against a separate clean upstream checkout

    git clone --branch b11960 --depth 1 https://github.com/ggml-org/llama.cpp.git U:\llama-roots-stock
    cmake -S native/roots-llama -B build/roots-llama -DROOTS_LLAMA_SOURCE=U:/llama-roots-stock -DROOTS_LLAMA_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
    cmake --build build/roots-llama --config Release --target roots-llama

Use the RTX 5080 architecture value above only on compatible Blackwell
hardware. For a CPU-only compatibility build use a separate build folder,
-DROOTS_LLAMA_CUDA=OFF, and --device CPU. No changes to the existing
qualified Vulkan engine or model profiles. The initial package is a
build target, not an installer or published binary distribution.

## Qualify

    $rootsLlama = ".\build\roots-llama\Release\roots-llama.exe"
    & $rootsLlama inspect --map $tunedMap
    & $rootsLlama verify --map $tunedMap --model $model --device CUDA0 --gpu-layers 31 --context 2048 --threads 20 --threads-batch 24 --prompt "Write a short C++ hello world." --tokens 32 --repeat 3
    & $rootsLlama run --map $tunedMap --device CUDA0 --gpu-layers 31 --context 2048 --threads 20 --threads-batch 24 --prompt "Write a short C++ hello world." --tokens 32 --repeat 3

Prefer a small decoder-only GGUF for initial testing, with a map from
that exact model and an appropriate layer count. Verify loads the stock
original and mapped model sequentially (not simultaneously) and compares
greedy token IDs for the raw prompt. No chat template, server, sampler
configuration, profile tuner or network source in v1. Repeated requests
retain the actual llama model; their KV metadata is cleared before each
request. Report model load, context setup, per-request first token and
elapsed time separately. Zero RootsMap reads after load is a measured
wrapper counter, not proof of zero all-system memory traffic.

## Compatibility and safety boundaries

The upstream user loader is intended for user-initialized tensors. It
can synthesize optional tensors or request reshaped layouts differently
from the ordinary file loader. The wrapper rejects absent, noncontiguous,
shape/type/size-mismatched and split tensors rather than inventing data.
Some architectures may therefore fail or hit upstream assertions before
the callback, and Devstral/DeepSeek compatibility is not yet established.
Use verify before promoting a model. No silent fallback to another GPU
or model. The pinned C++ source catches tensor callback exceptions; the
wrapper is statically linked to avoid crossing foreign ABI boundaries.
RootsMap geometry and shard lengths are validated and Windows shard
handles deny writes/deletes while open; trusted source identity is not
a cryptographic content check. On other platforms callers must enforce
immutable generations. Do not load untrusted manifests.

Next: negotiate a general batched tensor-source interface upstream, use
the existing address/native memory provider for device destinations and
completion-backed ranges, integrate the per-model profile tuner, and
qualify real tensor/KV execution before replacing the fast loader.
