# Roots SDK — Windows x64 CUDA (development release)

The SDK is the production-oriented build area. Canonical application entry points are in
`apps/cli` and `apps/rax-host`; resident model ownership is in `src/model`;
the KV page, index, retrieval, activity, quantization and attention code is in `src/kv`.
RAX numerical kernels, plans and memo layout are in `src/rax`; persistent archives
and CPU/audio projection memo owners are in `src/storage`.
Old native entry files and KV headers are compatibility includes, not duplicate implementations.

The relocated RAX numerical library, existing RCT compiler, memory fabric, Roots::Runtime,
GGML adapter and qualification targets are intentionally built from their existing
source projects. Do not copy them into another cache or graph implementation.

## Build

Requirements: Windows x64, VS 2022 C++ tools, CMake 3.24+, CUDA toolkit supporting
the requested architectures (default 86 and 120), and the clean pinned llama.cpp
b11960 checkout (commit 8642541b255bfb5dc39cd351a178be09013a55d6).
Use a separate clean checkout; the existing adapter's numerical identity and
upstream pin remain in force.

From the repository root:

    powershell -ExecutionPolicy Bypass -File sdk/Build.ps1 -LlamaSource C:\src\llama.cpp

Build intermediates: `build/roots-sdk`. The publish directory is
`dist/roots-windows-x64`. The installer stages and smoke-tests the binaries
before replacing the package. A previous package is retained as a backup.
Do not distribute the build directory.

## End-user usage

Copy the whole publish directory, including bin and share, to any location.
A compatible NVIDIA driver and Microsoft Visual C++ runtime are required.
Model files are user-supplied; no weights or persistent user caches ship.
Raw run requires no Python. Shape-specialized NVRTC compilation requires the matching build toolkit headers; if absent, the runtime falls back to compiled kernels (existing compatible cached images may still be reused). Raw serve uses the bundled loopback HTTP transport
with a Python 3 installation (standard library only). No API key is invented.

    bin\roots.exe run --model D:\models\gemma.gguf --interactive --elastic-kv --context 8192
    bin\roots.exe serve --model D:\models\gemma.gguf --elastic-kv --port 18083
    bin\roots.exe runtime info
    bin\roots.exe rct --help

Stock attention is the safe default. Use `--attention mesh` explicitly for
experimental CUDA qualification. Use `--auth key` with ROOTS_RESIDENT_API_KEY
to require a supplied local credential. The HTTP adapter binds loopback only.

Raw GGUF run and serve, direct RCT engine and the runtime CLI are the package
scope. Source-tree compile/optimize/treemap and legacy named model management
remain development workflows, not advertised as standalone packaged features.
Android/Vulkan and speech/audio are separate existing projects, not included
in this first Windows package. A stable installable C++ SDK/ABI is follow-up;
source consumers still use Roots::Runtime.

## Release gates

CPU reference checks, CUDA arithmetic checks, native CLI fixture and package
smoke tests are separate from actual model qualification. A GPU skip is not
a hardware pass. Run stock, RAX-only, mesh-only and joint tests on the target
models. Verify full logits/tokens, first-token latency, memory, restart
restoration and effective GPU execution. See INTEGRATION.md.
