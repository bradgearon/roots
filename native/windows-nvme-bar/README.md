# Local Windows NVMe-to-VRAM research

The SSD controller, not a network adapter, is the DMA requester. NVIDIA's
Linux [nvfs-core.c](https://github.com/NVIDIA/gds-nvidia-fs/blob/master/src/nvfs-core.c)
uses `nvfs_get_dma_address` to call `nvfs_nvidia_p2p_dma_map_pages` with
the requesting PCI device and the registered GPU page table.
`nvfs_get_dma` supplies the relevant DMA page address and offset to the
storage stack, while the callback/lifetime logic prevents teardown with
outstanding IO. CUDA 12.8+ can alternatively use Linux PCI P2PDMA.
Neither Linux kernel interface is a Windows NVIDIA export.

## New isolated experiment

NVIDIA's [2026 Vulkan driver notes](https://developer.nvidia.com/vulkan-driver)
list host-visible device-local external buffer support starting with
Windows 596-series beta releases. CUDA's
[external resource interoperability](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__EXTRES__INTEROP.html)
documents import of Vulkan Win32 external memory and coherence requirements.
Unlike D3D12 GPU upload heaps, which cannot be shared with CUDA, this is
a candidate for a single allocation visible to both the file-read API
and CUDA. No network, DirectStorage, raw NVMe commands, unsigned driver
installation, physical address guessing or changes to disk data.

`roots-nvme-bar-check` selects the same physical NVIDIA CUDA/Vulkan GPU
by UUID and LUID, allocates only an exportable HOST_VISIBLE + DEVICE_LOCAL
buffer, imports it into CUDA, and attempts sector-aligned unbuffered
ReadFile of an existing GGUF directly into the mapped allocation.
The Vulkan release barrier and exported semaphore precede CUDA verification.
A separate buffered file read and CUDA device-to-host readback after the
timed transfer compare every requested byte. If any condition fails the
program exits nonzero without substituting a host buffer or DirectStorage.

Prerequisites: Windows x64, current NVIDIA driver, Vulkan SDK and CUDA
Toolkit, CMake and Visual Studio C++ toolchain. Run on an idle GPU with
a regular local NVMe GGUF (at least 8 MiB for the defaults):

```powershell
cmake -S native/windows-nvme-bar -B build/windows-nvme-bar -A x64
cmake --build build/windows-nvme-bar --config Release
.\build\windows-nvme-bar\Release\roots-nvme-bar-check.exe "U:\models\model.gguf"
```

Optional arguments are CUDA device index, byte offset and byte count (decimal,
sector aligned, bounded to 16 MiB). Default device 0, offset 4194304,
size 4194304. No production or llama.cpp changes are made by this experiment.

A successful read establishes only that Windows accepted the mapped
destination and CUDA saw the right bytes. `FILE_FLAG_NO_BUFFERING`
bypasses the file data cache, not necessarily every kernel bounce buffer.
WDDM may also relocate GPU allocations. Neither a successful read nor
its speed proves native SSD-to-VRAM DMA. The program always reports
`native_p2p_qualified=false`. It is possible Windows rejects the mapped
address at the I/O manager, or the driver rejects host-visible external
memory. A valid negative result is useful. The prototype is unbuilt and
untested on physical Windows hardware as of this commit.

## Required next gate

The Linux mechanism requires a storage-controller-specific pinned GPU
mapping, coherent publication, revocation and storage submission. A
supported NVIDIA Windows kernel interface plus Windows storage-stack
cooperation (including filesystem, filters, IOMMU and allocation
lifetime) are still needed for a true nvidia-fs port. A CUDA virtual
address, Vulkan host pointer or opaque Win32 sharing handle is not
itself an NVMe DMA address. Do not infer physical addresses or disable
DMA protection. To qualify the candidate alternative, establish actual
DMA destination/residency with supported driver telemetry or PCIe
measurement before integrating a final weight allocator or calling it
GPUDirect Storage. A model slice is not a full inference test.
