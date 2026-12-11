# Local Windows NVMe-to-Vulkan weight memory experiment (v2)

The first reported physical RTX 5080 run confirmed NVMe disk 4 and
an exportable host-visible, host-coherent, device-local allocation
(memory flags 0x7, reported heap 16753098752 bytes), then failed the
CUDA pointer-type/device guard. It did not attempt the file read.
This result is not a physical DMA qualification.

The default probe now uses Vulkan only, matching the portable llama.cpp
backend. No CUDA toolkit, external memory handles, external semaphores
or DirectStorage are required. It selects a physical discrete or
integrated Vulkan 1.1 GPU, creates an ordinary HOST_VISIBLE |
HOST_COHERENT | DEVICE_LOCAL weight allocation, and attempts
sector-aligned unbuffered ReadFile directly into the mapped address.
It prints the actual read attempt, exact Win32 error if rejected,
and completed bytes if accepted. Only after timing, an independent
Vulkan queue copy and fence plus buffered reference read compare the
entire requested range. No application staging in the timed read.
Integrated GPU device-local memory may be shared system RAM.

Prerequisites: Windows x64, Vulkan SDK, CMake, Visual Studio C++ and
a working Vulkan driver. Reconfigure the existing build directory:

```powershell
cmake -S native/windows-nvme-bar -B build/windows-nvme-bar -A x64
cmake --build build/windows-nvme-bar --config Release
.\build\windows-nvme-bar\Release\roots-nvme-bar-check.exe "U:\models\model.gguf"
```

Optional arguments: Vulkan enumeration index (not CUDA ordinal), byte
offset, byte count. Default picks the first discrete GPU, then an
integrated GPU; offset and count are 4194304 bytes. Max count 16 MiB.
The candidate list and selected GPU are logged. Select the actual
5080 index if multiple GPUs are present. Use an idle GPU and a regular,
uncompressed, non-sparse, unencrypted GGUF on a confirmed local NVMe.

If unbuffered I/O rejects the address, run the same command with
--buffered appended. This explicitly tests buffered ReadFile into
the same type of device allocation, with independent GPU verification.
It never counts buffered bytes as unbuffered. No silent substitution.

For historical CUDA interoperability diagnosis, configure with
-DROOTS_NVME_BAR_CUDA_CHECK=ON and run roots-nvme-bar-cuda-check.exe
with the original CUDA device index arguments. The legacy pointer
guard is retained and now prints the actual attributes.

A successful read and Vulkan GPU copy demonstrate accepted file I/O
into a Vulkan mapping and matching GPU-visible bytes, not physical
SSD-to-VRAM DMA. FILE_FLAG_NO_BUFFERING bypasses the OS file data cache,
but not necessarily kernel staging. WDDM may relocate device-local
memory. Physical DMA mapping/residency must be independently established.
The program always reports native_p2p_qualified=false. No raw disk
commands, kernel driver modifications, physical-address guessing or
changes to model data. This is a bounded slice test, not model inference.

After the slice test, qualify the complete model with the patched
Vulkan llama.cpp engine and tests/directstorage-hardware-check.py
--vulkan-bar. The default threshold requires unbuffered bytes;
--allow-buffered-only tests the broader final mapped destination route.
The full-model loader remains experimental.

References:
https://learn.microsoft.com/windows/win32/fileio/file-buffering
https://docs.vulkan.org/spec/latest/chapters/memory.html
https://docs.vulkan.org/spec/latest/chapters/synchronization.html
https://github.com/NVIDIA/gds-nvidia-fs


## Physical test 2 and diagnostic v3

The RTX 5080 accepted a 4 MiB aligned unbuffered read in 5.080 ms
but its Vulkan verification copy differed at offset 2 (expected e6,
actual 00). Do not use this result to qualify the storage mechanism.

v3 initializes a nonzero varying pattern, verifies normal CPU writes
through a Vulkan queue copy, then performs the read. It counts matching,
zero and retained canary bytes for GPU copy and CPU mapping. It repeats
after an explicit host-store fence and Vulkan mapped-memory flush.
A final CPU copy control runs only on a failed transfer; it cannot
qualify that transfer. Both modes remain separate, and the NVMe file
is never written. The driver-reported VK_NV_external_memory_rdma
extension/feature and memory types are printed for capability research;
they are not a storage-controller DMA mapping.

Use the same command and optionally repeat with --buffered. If
host_write_control_gpu succeeds but the ReadFile checks fail, the
normal Vulkan copy/visibility path works for CPU stores and the file
I/O path is suspect. If CPU mapping matches and GPU verification fails,
investigate driver visibility instead. An explicit flush can publish
ordinary host writes but is not an external PCIe DMA fence.

Full-model experimental storage now requires both WDS_LLAMA_VULKAN_BAR=1
and WDS_LLAMA_VULKAN_BAR_VERIFY=1. The managed host uses conventional
mapped loading until qualified. The hardware acceptance script already
sets both flags. No unverified experimental data is admitted.
