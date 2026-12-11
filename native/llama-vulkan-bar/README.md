# Experimental native Vulkan NVIDIA backend and mapped NVMe reads

Build the patched pinned b11960 engine with the Vulkan SDK, Visual Studio
C++ and CMake. CUDA and DirectStorage are not linked in this build.

    .\scripts\Build-PoeticQuest.ps1 -Backend Vulkan

The default output tree is %LOCALAPPDATA%\Roots\engines\llama-quest-b11960-vulkan-build.
CUDA remains the default backend and the build trees are isolated.
Use the printed server path and select the NVIDIA GPU from --list-devices.

    $env:WDS_LLAMA_VULKAN_BAR='1'
    & "<Vulkan llama-server.exe>" -m "<local NVMe GGUF>" --device Vulkan0 --load-mode mmap -ngl all --host 127.0.0.1 --port 18081

This adapter uses the existing upstream Vulkan allocator's host-visible,
host-coherent, device-local memory on a discrete NVIDIA GPU. There is no
CUDA import or duplicate backing allocation. It accepts only original
owned contiguous weights, not CPU, lazy, views, imported host memory or
other vendors. It reopens the actual read-only GGUF handle unbuffered
and checks a single physical NVMe extent, identity, alignment and bounds.
Only the sector-aligned interior of a tensor is submitted. Unaligned
edges use the normal mapped bytes. Incompatible allocations or offsets
fall back to the original loader; a failed synchronous read is overwritten
by the full tensor on that path. Explicit opt-in disables eager mapping
prefetch but leaves normal mapped fallback intact. No production readback.

WDS_LLAMA_VULKAN_BAR_VERIFY=1 enables independent Vulkan device readback
of accepted aligned ranges, with bounded host scratch. A mismatch fails
the model load. Transfer logs distinguish accepted, edge and verified
bytes and always report native_p2p_qualified=false. The Windows I/O stack
may reject BAR memory or internally stage the request; Vulkan device-local
flags and byte parity do not prove physical residency or SSD peer DMA.
GGUF offsets may not match GPU sector residues, so accepted coverage can
be zero even when the standalone BAR experiment succeeds.

Use exact native slots; Roots CUDA-specific paired sparse KV kernels
and automatic CUDA device routing are not ported. Hardware qualification
uses an explicit Vulkan device. No automatic change to the current CUDA
installation. The installed NVIDIA driver and Vulkan runtime remain
necessary. The Vulkan SDK is a build dependency; package size and
inference performance must be measured from actual built binaries.

References:
https://learn.microsoft.com/windows/win32/fileio/file-buffering
https://docs.vulkan.org/spec/latest/chapters/memory.html
https://docs.vulkan.org/guide/latest/synchronization_examples.html

## Full-model hardware acceptance

    python .\tests\directstorage-hardware-check.py --vulkan-bar --device Vulkan0 --engine "<Vulkan llama-server.exe>" --model "<local NVMe GGUF>"

The test starts only its own server, checks the GPU-readback byte counters
and greedy token IDs against normal Vulkan mapped loading. It fails if
fewer than 1 MiB was accepted, any submitted read failed, verification
did not cover all accepted bytes, or the token comparison failed. The
threshold can be increased with --minimum-vulkan-mib. No hardware success
is claimed until the test is run; native_p2p_qualified is always false.

The managed model residency policy recognizes the patched engine marker
and explicitly opts into BAR reads on confirmed NVMe when requested,
with mapped restart/quarantine support. The managed path disables full
readback. Exact native slots only: the Roots host rejects paired CUDA KV
and CUDA-assigned GPU IDs for a Vulkan engine instead of silently using
the wrong device. Use the standalone explicit-device command until
Astro can identify the same physical GPU across the two backends.
