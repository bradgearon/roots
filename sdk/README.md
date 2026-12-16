# Roots SDK — multi-platform development distribution

The SDK has one source tree and separate platform/backend builds. Canonical
CLI and resident host sources are in apps, with model, RAX, storage and KV
implementations in src. The existing RCT, memory fabric, Roots::Runtime and
platform adapters are built directly, not copied into another runtime.

## Profiles

| Platform | CPU | CUDA | Vulkan |
| --- | --- | --- | --- |
| Windows x64 | stock GGUF and tensor runtime | resident RAX, RCT, experimental mesh | stock GGUF and tensor runtime |
| Linux x64/arm64 | stock GGUF and tensor runtime | resident RAX port (qualification required) | stock GGUF and tensor runtime |
| macOS arm64/x64 | stock CPU GGUF and tensor runtime | unsupported | requires a compatible Vulkan SDK/loader; unqualified |
| Android arm64-v8a/x86_64 | native projection API | unsupported | Vulkan memory/copy plus CPU projection |

CPU/Vulkan desktop paths do not provide CUDA memo/mesh parity. Android's
native projection API does not provide complete GGUF generation; it explicitly
rejects completion. Optional ONNX Runtime requires the matching extracted AAR.
The Windows RCT full decoder is not included on Linux yet. iOS is not included.

## Build

CMake 3.24+, a C++20 compiler, Python 3 (build orchestration only), plus the
appropriate backend SDK. Desktop GGUF requires a clean pinned llama.cpp
b11960 checkout (8642541b255bfb5dc39cd351a178be09013a55d6). CUDA default
architectures are 86 and 120; override for other GPUs/toolkits.

Windows CUDA (from repo root):

    .\sdk\Build.ps1 -LlamaSource C:\src\llama.cpp

Linux CUDA or CPU:

    python3 sdk/Build.py --backend cuda --llama-source /src/llama.cpp
    python3 sdk/Build.py --backend cpu --llama-source /src/llama.cpp

Vulkan desktop (stock GGML backend):

    python3 sdk/Build.py --backend vulkan --llama-source /src/llama.cpp

Portable tensor-only (no llama dependency):

    python3 sdk/Build.py --backend cpu --tensor-only

Android NDK cross-build from Windows, Linux or macOS:

    python3 sdk/Build.py --backend vulkan --ndk /path/to/ndk --abi arm64-v8a

Add --llama-source for local GGUF metadata sources or --ort-root for ONNX.
Use adb to push bin and run roots-mobile-packed-check, roots-mobile-dma-check
(and roots-mobile-dma-check vulkan), roots-mobile-gguf-check and the API on
the actual device. Cross compilation does not establish device performance.

Each build has separate intermediates at build/roots-sdk-PLATFORM-BACKEND and
a staged package at dist/roots-PLATFORM-BACKEND. A tensor-only package has
a -tensor suffix. The publisher never deletes a previous working package
before the replacement has built, installed and passed applicable smoke tests.

## End-user usage

Copy the entire package. CPU and native CUDA inference are C++; raw CUDA
HTTP serve uses the bundled standard-library Python transport. Linux expects
compatible system libraries and CUDA toolkit runtime; Windows packages
redistributable CUDA DLLs and requires the NVIDIA driver/MSVC runtime.
CUDA runtime specialization requires matching toolkit headers; compiled
kernels remain as fallback. Vulkan requires the platform loader and driver.

    bin/roots run --model /models/gemma.gguf --prompt "Hello"
    bin/roots runtime info

CUDA resident profile:

    bin/roots run --model /models/gemma.gguf --interactive --elastic-kv --context 8192 --attention mesh
    bin/roots serve --model /models/gemma.gguf --elastic-kv --port 18083

Stock attention remains default. Model data and user caches are never bundled.
Release metadata records actual target platform/backend and model capability.
Compile/optimize/treemap and legacy named plans still require the source tree.
See INTEGRATION.md for the remaining live KV integration and qualification gates.
