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

## Smaller CUDA distribution

The default full package preserves runtime shape specialization and its native
executable cache. The opt-in compact package compiles RAX without NVRTC-based
shape specialization and does not add optional compiler DLLs to the Windows
install. It retains AOT RAX kernels, numerical operation/routing memo code,
VMM, mesh, and the ordinary CUDA/GGML math dependencies. These routes still
require real-model performance and parity qualification: removing specialization
may reduce throughput or change numerical build identity.

    .\sdk\Build.ps1 -Backend cuda -CudaProfile compact -LlamaSource C:\src\llama.cpp
    python3 sdk/Build.py --backend cuda --cuda-profile compact --llama-source /src/llama.cpp

The compact package has its own -compact suffix. It does not overwrite the
full package or intentionally delete a user's cache. A numerical build change
can conservatively invalidate exact operation records. Routing hints retain
their separate identity. Windows still packages any directly/transitively
imported DLLs, including cuBLAS. A toolkit/driver dependency that is actually
needed must not be removed. Linux continues to use installed system/toolkit
runtime libraries; this is not a self-contained Linux CUDA bundle.

For a single GPU family, add --cuda-architectures 120-real (RTX 5080) or
86-real (RTX 3070), or pass -Architectures '86-real;120-real' on PowerShell
to retain both without PTX for other architectures. Such builds have narrower
hardware coverage. The default remains 86;120.

The package-size.json inventory records actual staged payload bytes and the
builder prints the largest ten installed files. Compare both packages from
the same toolchain and GPU architecture settings. The NVIDIA component
archives include development files and are not the actual installed size.
Do not prune or modify NVIDIA binary libraries; distribute only licensed
runtime components with their applicable notices. A truly cuBLAS-free
package requires a separately implemented and qualified native math path,
not simply GGML_CUDA_FORCE_MMQ or deleting DLLs.
