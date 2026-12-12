# Roots Memory Fabric (header-only C++17)

A local, process-owned, hardware-addressed byte object store. The core
does not include Vulkan, CUDA, or network SDKs. Reuses the peer-dma
address contract; addresses are logical region addresses, not physical
DMA addresses or remotely valid credentials.

```cpp
#include "memory-fabric.h"
using namespace roots::memory;

fabric memory;
memory.add_device("ram", std::make_shared<ram_provider>(), 1ull << 30);
auto data = memory.load_file("ram", "knowledge.bin");
memory.publish("knowledge", data);
auto first = memory.resolve("knowledge");
unsigned char byte;
memory.download(first, &byte, 1);
memory.release(data);
```

Add a second device/provider and use allocate, upload, download,
transfer, replicate, offset, publish, resolve and release with the
same API. Memory is reclaimed on release or fabric destruction.
Logical budgets account for requested payload bytes, not driver padding
or physical residency; allocate can still fail below the budget.
Names are process-local aliases, not a distributed index. Newly
allocated GPU bytes are undefined until initialized. Do not publish
partly written data after a transfer error.

## Optional Vulkan backend

Include vulkan-provider.h only in the backend composition layer.
Pass an existing matching VkPhysicalDevice and VkDevice:

```cpp
memory.add_device("gpu0",
    std::make_shared<vulkan_provider>(physical, device), 4ull << 30);
auto object = memory.load_file("gpu0", "knowledge.bin");
memory.with_allocation(object, 4096,
    [&](allocation& a, bytes offset, bytes length) {
        auto buffer = dynamic_cast<vulkan_allocation&>(a).buffer();
        // Bind the requested range and perform synchronous GPU compute.
        // Wait for completion and establish host visibility before return.
    });
```

The first adapter uses real Vulkan buffers with coherent host-visible
device-local memory, and fails explicitly if unavailable. UMA may use
shared RAM; device-local is not proof of discrete physical VRAM.
It is an allocation-per-object prototype, not a Vulkan suballocator.
The trusted composition layer owns the Vulkan device and must ensure
proper queue-family ownership, external synchronization and device/host
visibility barriers. Never keep native handles beyond the scoped
callback; the callback must finish all use even if it throws. The device
must outlive the fabric. No shader dispatch implementation is included.

File loading uses bounded ordinary host staging (default 8 MiB), not
the optimized Windows overlapped NVMe reader yet. The synchronous core
serializes calls per fabric; providers may perform their own parallel
work internally but must finish before returning. Generic transfers
use bounded staging unless the destination provider implements a
completed copy. provider_copy does not mean peer DMA. Neither network
transport, persistent writes, eviction policies, asynchronous prefetch,
nor physical peer DMA are implemented in v1.

## Build and test

    cmake -S native/memory-fabric -B build/memory-fabric
    cmake --build build/memory-fabric --config Release
    ctest --test-dir build/memory-fabric -C Release --output-on-failure

Optional actual Vulkan allocation smoke test (requires existing SDK):

    cmake -S native/memory-fabric -B build/memory-fabric-vk -DROOTS_MEMORY_FABRIC_VULKAN=ON
    cmake --build build/memory-fabric-vk --config Release
    ctest --test-dir build/memory-fabric-vk -C Release --output-on-failure

The Vulkan test checks mapped host byte round-trip and buffer ownership,
not GPU-side execution or independent GPU readback. Skips if no suitable
device. Next: integrate the qualified Windows reader as an efficient
file ingress provider, add device-native copies and GPU compute tests,
then add bounded async leases and authorized Axon ingress.
