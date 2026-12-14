# Roots native Android model API
This feature is based on the current native Roots C++ sources, including
the RCT/RAX worker, memo and residency updates merged from
`feature/windows-native-gds` at a13904badcce3ff7512b8d3834d3e739b2dc6cba.
It is experimental and not enabled in the production overlay.

## Build and run
From Windows with Android SDK, NDK, Ninja and CMake installed:

    .\scripts\Build-AndroidModelApi.ps1 -Sdk G:\sdk -Push

The default provisions ONNX Runtime 1.23.2 (matching official AAR headers
and ARM64 library). Use `-OrtRoot` to supply an already extracted AAR,
`-NoOnnx` for an explicit core-only build, and `-Vulkan` to use the
existing Android llama.cpp Vulkan build (host Vulkan SDK required).
The script builds and, with -Push, executes the device's packed parity
and shared Roots::Runtime mixed-assembly tests. It does not install an APK.

Standalone CPU build:

    cmake -S native/android-model-api -B build/mobile-ref -DCMAKE_BUILD_TYPE=Release
    cmake --build build/mobile-ref --config Release
    ctest --test-dir build/mobile-ref -C Release --output-on-failure

ADB shell model service (copy the model to a directory accessible to the
ADB shell user; use a strong locally generated secret, not the example):
    
    cd /data/local/tmp/roots-model-api
    export LD_LIBRARY_PATH=.
    export ROOTS_RESIDENT_API_KEY=<local-random-secret>
    ./roots-mobile-api gguf /data/local/tmp/model.gguf --ctx 512 --threads 4 --port 18083

For a PLaMo GGUF, supply the publisher's exact PFML3-formatted prompt.
Existing app-side PLaMo formatting and JNI remain unchanged; the same
pinned b11960 ingress is used. Do not pass an arbitrary chat template
as a PLaMo formatted prompt.

    ./roots-mobile-api rct /data/local/tmp/package --ctx 512 --threads 4 --packed-budget-mib 512 --verify-base 0 --port 18083
    ./roots-mobile-api onnx /data/local/tmp/model.onnx --provider auto --threads 4 --port 18083
    ./roots-mobile-api rwm /data/local/tmp/weights/0.rwm --threads 4
    ./roots-mobile-api rax-q4k /data/local/tmp/model.gguf --offset 1234 --rows 256 --cols 512 --threads 4
    ./roots-mobile-api rax-q4_0 /data/local/tmp/model.gguf --offset 1234 --rows 256 --cols 512 --threads 4

The RAX offset examples are placeholders. Use actual GGUF data offset
plus the selected tensor's offset, and its exact shape/type.

One process owns one resident model; multiple model IDs in a single
owner, Android service/JNI session routing, remote TLS/mesh, and GPU
compressed execution are follow-up work. API binds only 127.0.0.1,
requires a bearer key, and has bounded serialized requests. No HTTP
model path, executable, remote native address or arbitrary command input.

Forward a port from the computer:

    adb forward tcp:18083 tcp:18083

GET /health, GET /v1/models, POST /completion accept Authorization:
Bearer <key>. Completion accepts {"prompt":"...", "prompt_mode":
"formatted", "n_predict":64, "temperature":0}. The response includes
prefill/decode timings and compressed-dispatch counts. Raw or formatted
greedy completions only; streaming and chat rendering not yet exposed.

POST /tensor for RWM/RCT-projection and RAX accepts {"data":[...]}.
RAX activation data must be signed int8; no implicit activation
quantization. ONNX POST /tensor accepts ordered named inputs:

    {"inputs":[{"name":"input_ids","dtype":"int64","shape":[1,3],"data":[1,2,3]}]}

ONNX supported IO: float32 (default), float64, int8/16/32/64,
uint8/16/32/64, bool, float16_bits and bfloat16_bits. Half formats are
raw 16-bit patterns, not decimal values. Static shape, rank, type,
finite floats and aggregate request/response bounds are checked.
Positive dimensions and scalar tensors are supported. String,
sequence, map, sparse and zero-sized tensor IO are not yet supported.
ORT graph optimization is enabled; auto selects XNNPACK if available
or CPU otherwise. XNNPACK can partition unsupported ops to CPU.

## Compressed CPU execution
- The latest native RWM1, RCP page view and RVQ contracts are reused.
  CPU row workers persist per model, LUT scratch grows on demand,
  dictionary IDs are read directly from packed words, and weights are
  never expanded into dense floating-point matrices.
- RAX Q4_K/Q4_0 use exact integer dot products on packed nibbles, with
  ARM64 baseline NEON and a portable scalar oracle. They are standalone
  primitives, not yet replacements for the PLaMo GGML kernels.
- The experimental full RCT route reuses the pinned desktop graph
  scheduler's fail-closed omission checks. Selected tensors are
  registered as read-only CPU mmap placeholders. The loader rejects
  copied selected buffers, disables full-file prefetch for RCT, checks
  selected geometry, and refuses incomplete omission coverage.
  Unsupported consumers, routed experts, transformed/Hadamard models,
  non-contiguous activations or GPU placement fail rather than fall back
  to the selected raw weights. The ordinary GGML CPU path handles the
  remaining graph, tokenizer and KV cache.
- RCT verifies the selected archives and selection manifest SHA-256
  against the trusted package. By default it does not rehash the base
  or its individual blocks at startup; `--verify-base 1` enables a
  whole-file check. Compact RCZ1 ranges are checked for exclusive
  selected-tensor coverage. Artifacts must be app-owned, immutable and
  prepared by a trusted producer. Manifest digests are not signatures.
- Mapped selected virtual ranges are not claimed as freed physical RAM;
  Linux/Android page cache and neighboring ordinary reads can fault pages
  in. Report actual PSS and storage telemetry before claiming savings.
  The packed budget limits resident packed data, not all process memory.
- Windows CUDA executable caches are device-specific and cannot be
  reused as Android executable code. Do not use a Windows CUDA plan or
  map paths directly on Android. Requalify the local package and device.

## Validation and remaining work
The portable fixture exercises sparse and dense RVQ residuals, multiple
column tiles, persistent parallel execution, SHA-256 known answers and
current RAX packed reference arithmetic. Host CI and ARM64 build profiles
are independent of the ONNX AAR download. Device parity and matched-model
translation/decode latency, memory, thermal behavior and energy still
need qualification. Report `packed_dispatches>0` for RCT completions;
a successful loader alone does not establish model generation or quality.

Remaining: Vulkan/SPIR-V packed RCT/RAX projections sharing GGML's
actual buffer/queue owner, Android AHardwareBuffer/DMA interoperability,
full model and tokenizer qualification, automatic measured route admission,
resident multi-model owner and production application integration.
No measured Android speedup is claimed.
