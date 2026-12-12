# Standalone Vulkan NVMe loading contribution

This source-only contribution is independent of the product engine. It
targets llama.cpp b11960 (8642541b255bfb5dc39cd351a178be09013a55d6).
It preserves the latest bounded aligned system-RAM staging path,
sector-compatible placement, coalescing, per-load queue settings and
optional GPU byte readback. It does not read file data directly into
device memory or claim peer-to-peer storage DMA.

## Prepare a clean upstream patch

From the repository root, in PowerShell:

```powershell
git clone --depth 1 --branch b11960 https://github.com/ggml-org/llama.cpp.git llama-nvme-clean
python native/llama-vulkan-nvme-upstream/apply.py llama-nvme-clean --check
python native/llama-vulkan-nvme-upstream/apply.py llama-nvme-clean --patch vulkan-nvme.patch
git -C llama-nvme-clean diff --stat
git -C llama-nvme-clean diff --check
```

The exporter requires a pristine pinned checkout, validates every exact
anchor and all new files before writing, then emits an ordinary Git
patch. No existing product patches, environment compatibility aliases,
external SDK other than the Vulkan SDK, or runtime package is required.
The generated patch, not this exporter or its manifest, is the upstream
review artifact. A new clone is needed for a second application.

## Build and test

```powershell
cmake -S llama-nvme-clean -B llama-nvme-build -A x64 -DGGML_VULKAN=ON -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_SERVER=ON
cmake --build llama-nvme-build --config Release --target llama-server llama-bench test-arg-parser test-nvme-overlapped-read test-nvme-sector-layout --parallel 4
ctest --test-dir llama-nvme-build -C Release -R "^(test-arg-parser|test-nvme-overlapped-read|test-nvme-sector-layout)$" --output-on-failure --no-tests=error
```

```powershell
.\llama-nvme-build\bin\Release\llama-server.exe -m model.gguf --device Vulkan0 -ngl all --load-mode vulkan-nvme --nvme-chunk-kib 16384 --nvme-queue-depth 16 --nvme-inflight-mib 256 --nvme-verify 0
```

The first three tuning options are in KiB, request count, and MiB.
The native default is 16 MiB per request, derived queue depth 16, and
256 MiB in-flight budget. The maximum request is 64 MiB; maximum depth
is 32; configured in-flight budget is 64–256 MiB. Readback is optional
and off by default. The C API leaves the existing model parameter
layout intact. Ordinary mmap and dio retain their default behavior.
The acceleration is Windows x64 Vulkan only; other builds accept the
mode with an explicit mmap fallback. The GPU backend is independently
selected.

## Scope and evidence

This first patch deliberately excludes GPU allocation retention, metadata
and vocabulary caching, server idle/wake changes, special shader builds
and KV state extensions. Those are separate changes requiring separate
review. The product build still provides its compatibility layer.

The clean build workflow compiles the actual standalone Vulkan engine
and checks ordinary-file/sector layout and CLI correctness. A Linux CPU
build checks the non-Vulkan fallback configuration. Neither is a GPU
performance test. Previous 5.09 GB/s results from the superseded direct
mapping path do not qualify this safer staging implementation. Hardware
tests must compare exact bytes and deterministic token IDs before using
fast timings; compare 8/16/32/64 MiB at a fixed 256 MiB budget.

Before any upstream submission, rebase on current upstream, review the
complete diff, check for duplicate work, discuss the new approach with
maintainers, and follow upstream contribution and AI-disclosure rules.
