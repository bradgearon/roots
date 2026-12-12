# Windows Memory Mesh — engineering plan

Branch: feature/windows-native-gds, as requested. Standalone CMake project until the parent transfer engine has been inspected. Do not modify or replace the parent transfer engine blindly.

## P0: initial runtime (this starter)
- C++20 provider capability descriptors and policy validation; 4 KiB to 64 MiB power-of-two transfer recommendations.
- Windows scratch file arena, stable CPU pointer for the arena lifetime, OS-managed demand paging, explicit flush; configurable per-arena size cap, not a global quota.
- Native Win32 settings app with local INI persistence and an actual mapped-arena self-test. RAM, GPU and transfer policy inputs are advisory; the settings app applies the arena cap and directory to its self-test. No service consumes settings yet. Default directory is per-user LocalAppData; choose an NVMe volume manually.
- Portable policy test plus Windows-specific mapped-memory smoke benchmark. No GPU operations, custom page fault handler, kernel binary, pagefile changes or admin install in P0.
- Scratch files are deleted on close; not encrypted or securely erased. Do not use for secrets. Access may raise Windows in-page exceptions on storage failure; do not deploy as a general allocator until failure containment is implemented.

## P1: import existing transfers
Inspect the existing public headers, benchmark, file ingress, Vulkan buffer lifetime and submission/fence paths. Wrap them rather than duplicate them. Preserve standalone builds and existing ABI. A provider returns opaque allocation handles, capacity, alignment and supported domains; async copy returns completion/fence and status. Use explicit byte ranges and per-owner handles. No arbitrary physical/GPU address reads or freeing other clients' allocations. Use the existing hardware inspector for adapter identification and budgets. Compare current optimized transfer results against the adapter before adopting defaults. Record backend actual bytes, copies, staging allocations, time and native-P2P qualification; never label staged transfer as native P2P.

## P2: residency and adaptive paging
Use independent CPU virtual address and device allocation handles. Add a range table with states unmapped/loading/resident/dirty/evicting/failed and generation counters. Track valid copies, writers, readers and in-flight fences. Begin with explicit acquire/release/prefetch/evict and quiesce consumers before unmapping; do not promise pointer access while unmapped. Use 4 KiB random accesses, contiguous-run detection and bounded prefetch. Later prototype placeholder remapping using VirtualAlloc2/MapViewOfFile3; VEH is not a production paging mechanism and must be tested for reentrancy, fault containment and deadlocks. Keep Windows-managed ordinary file mappings as safe fallback.

## P3: WDK kernel control plane
Create KMDF control-device project with restrictive device ACL, versioned fixed-size IOCTLs, buffered status/config messages and per-file ownership. Kernel-owned bounded nonpaged metadata; use documented MDL and DMA APIs only with a qualifying device. Start with query/status and bounded RAM buffers. Validate sizes/overflow, access, process ownership, cancellation, cleanup, IRQL and power transitions. Never expose raw physical addresses, arbitrary mappings or MMIO access. NVIDIA allocations are managed by supported graphics APIs and their driver; separate kernel control plane from user-mode GPU transfers. WDK builds, Driver Verifier, signed package, HVCI compatibility and VM snapshot before any deployment. No boot-start driver initially.

## P4: system-wide paging experiment
Implement a separate Storport virtual miniport on a VM. Start with a normal virtual disk using a supported, independent backend; qualify paging-path requirements, nonpageable code/data, bounded preallocated resources, concurrency, cancellation, forward progress, power, reset and failure handling. A paging backend cannot depend on a pageable user-mode Vulkan/CUDA broker or recursively enter the same filesystem/pagefile path. Keep ordinary Windows pagefile until independent paging qualification and crash/recovery tests pass. GPU caching is a later experiment only if an appropriate supported nonpageable transfer path exists; no claim that VRAM is system RAM.

## P5: distributed providers
Authenticated encrypted opt-in remote backing, lease/version tracking, local fallback, failure budget and recovery. Initially immutable or replicated content, never sole backing for live dirty pages or system paging.

## Acceptance gates
- Baseline: Windows 11 x64 VS2022 CMake build and CTest; settings persistence and arena cleanup; verify bounds and disk-full handling.
- DMA: verify existing optimized settings on RTX 5080; compare cold/warm, random/sequential and concurrent consumers; measure throughput, p50/p95/p99 latency, useful/fetched bytes and GPU/CPU residency. Tune from measurements, not assumed universal chunk sizes.
- Kernel: test VM only, Driver Verifier, stress and unload, no unauthorized access and no leaked buffers. No pagefile integration until storage qualification.
- Production: conservative opt-in, fail closed, never auto-install driver or modify paging configuration.

Microsoft references:
https://learn.microsoft.com/windows/win32/api/memoryapi/nf-memoryapi-mapviewoffile3
https://learn.microsoft.com/en-us/windows/desktop/api/memoryapi/nf-memoryapi-mapviewoffile
https://learn.microsoft.com/en-us/windows-hardware/drivers/storage/initialization-of-storage-virtual-miniport-drivers
https://learn.microsoft.com/en-us/windows-hardware/drivers/storage/restrictions-on-pageable-code-in-storage-drivers

## P1 progress
The existing native/memory-fabric provider API, RAM provider, Vulkan provider, segmented provider and Windows ingress have been inspected. The mesh owns the existing fabric, adds a mapped file provider and stable logical handles across whole-object migration. It uses fabric.replicate (staged unless provider copy is supported), releases the previous allocation only after success, and offers metrics and trim. Existing optimized overlapped ingress is reused by the synthetic benchmark; the 32 MiB/QD8 profile is explicit, not a new engine default. Contract test covers budget and write failures, rollback and stale handles; Windows test covers complete synthetic byte comparisons. Vulkan benchmark is opt-in. These additions have not yet been compiled or run on Windows. GPU-native copy context, async/predictive residency wiring, range-level migration and kernel driver remain pending. The settings application queries hardware counters, not a separate runtime's live mesh counters.
