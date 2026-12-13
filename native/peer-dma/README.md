# Roots address-based peer transfers

The public native contract is independent of Vulkan, CUDA, DirectStorage,
NetworkDirect and vendor NIC SDKs. An address names hardware, registered
region, generation and byte offset. A provider resolves the region to
driver-approved addresses/scatter-gather mappings; a caller cannot pass
arbitrary physical addresses. Generation prevents stale registration
reuse; the submitter must retain the registration until DMA is complete.

The same contract can describe NVMe, a network stream, RAM and VRAM.
The initial implementation is a validated transfer planning contract,
not a DMA provider. Peer routing is disabled until the provider has
registered both regions, established a supported topology and mapping,
and physically qualified the specific route. Existing bounded RAM-staged
Vulkan storage remains unchanged. Do not replace Windows storage buffer
addresses with a CPU mapped VkDeviceMemory pointer.

## Inventory without installing another SDK

    .\scripts\Test-PeerDma.ps1 -Drive R

Collect Windows storage/NIC/PCI paths and optional Vulkan and NVIDIA
capability output using tools already installed. No elevated driver
changes, DMA, writes to devices or raw disk access. The RDMA extension,
NIC RDMA enablement and a shared root are necessary clues, not proof
that peer DMA works. Windows may not expose NVIDIA topology; absence
of a capability tool is unknown, not an unsupported verdict.

## Address contract tests

    cmake -S native/peer-dma -B build/peer-dma
    cmake --build build/peer-dma --config Release
    ctest --test-dir build/peer-dma -C Release --output-on-failure

## Provider milestones

1. Inventory actual SSD, GPU, NIC, drivers and PCI paths. Identify
   vendor-supported mapping/export mechanisms. Do not assume consumer
   RTX or Windows supports a Linux GPUDirect route.
2. If available, register a dedicated scratch GPU buffer using a driver
   export (e.g. VK_NV_external_memory_rdma), then establish a supported
   peer mapping through the producer driver. Opaque driver addresses
   are not generic bus addresses.
3. Separate NVMe and NIC scratch transfers with exact byte comparison,
   untouched guards, completion and cancellation, registration revoke
   tests, and independent evidence of no host bounce path.
4. Only then implement an adapter for the existing Vulkan weight loader
   or Roots Axon transport. Requalify each source/device/driver route.
   Network authentication, range authorization and remote keys remain
   provider-managed, never raw addresses broadcast over the mesh.

References:
https://docs.vulkan.org/refpages/latest/refpages/source/vkGetMemoryRemoteAddressNV.html
https://docs.nvidia.com/cuda/gpudirect-rdma/

## Compressed executable routes

See [COMPRESSED-EXECUTION.md](COMPRESSED-EXECUTION.md) for the combined
CPU/GPU and DMA endpoint design. The deterministic planner test uses
synthetic link costs, not physical DMA or measured hardware.
