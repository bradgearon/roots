# Virtual intelligence residency — production runtime plan

The always-used Roots desktop and Six Stars launcher policy is ModelResidencyManager. Roots applies it in the owned PLaMo server and Poetic/native Lotus server startup paths. PLaMo uses supported direct I/O on confirmed SSD for GPU cold starts and retries mapped mode on readiness failure; patched Lotus selects compatible mapped loading until direct-I/O parity is qualified. Externally managed servers and Android JNI remain outside this process-launch policy. Astro remains the admission and revocation authority in resident mode. Standalone and resident llama-server launches use the same policy; the existing server remains the single immutable weight owner shared by authorized callers. Do not fork a second server just for another Lotus.

## Implemented runtime path
- Resolve the actual opened model file's Windows volume GUID and physical disk extents. Query bus and seek penalty. Distinguish NVMe, other SSD, rotational, mixed, remote and unknown. Unknown or mixed never automatically selects direct I/O. No elevation or drive-letter heuristics. Probe the projector and all GGUF shards independently.
- Inspect the actual installed engine's --help before adding flags; cache capabilities by executable identity. Preserve explicit flags/environment. Old engines retain native defaults if neither syntax is available. No unverified upstream feature is assumed present in Prism.
- Default mapped loading (reclaimable OS cache and engine-managed weight residency); for a confirmed all-SSD cold load of at least 1 GiB, select supported native direct I/O and native pinned-upload path. A failed readiness check retries standard mapped loading. An Astro warm hint favors mapping and bounded prefix prefetch. Rotational storage avoids direct I/O, warms sequentially in a bounded window. Prefetch is at most 512 MiB by default and at most one eighth of RAM above a 2 GiB reserve. Do not pre-read every model or lock the file in RAM. Warm status is a hint, never proof that pages remain resident. Keep GPU admission conservative, including every shard and the projector. Explicit external model selection bypasses auto-tuning because its file identity cannot be guaranteed.
- Optional native MoE expert caching is production-wired but disabled by default until a measured GPU budget is configured: allowMoeHostExperts=true and moeCacheMiB>0. Require GGUF expert metadata and actual engine flags. Keep host expert mode mapped, disable automatic MoE disk tier on unverified media, preserve explicit operator overrides. Dense model path unchanged. Astro currently estimates full weights plus overhead plus configured expert cache: a model exceeding admission is not silently accepted.
- Logging includes chosen storage class, bytes, loading mode, configured cache and fallback. Native readiness remains mandatory. Cancellation propagates through policy, prefetch and supervised launch.

## Native implementation gates (not completed by launcher flags)
1. Benchmark cold and warm starts, file-cache pressure, read bandwidth, model-ready latency, first-token latency, generation throughput, VRAM and RAM on HDD/SATA/NVMe and RTX 5080/3070. Compare mmap, native direct I/O, native buffered async upload and engine defaults. Persist a per-engine/model/device measured policy only after repeatable tests, never assume the SSD path wins.
2. Extend the actual pinned llama/Prism native source (not a launcher shim): tensor offset directory with validated GGUF alignment and bounds; reusable pinned staging ring and CUDA transfer events; layer-aware read/upload scheduling with explicit graph dependencies; cancellation and lifetime fencing. For dense decoding keep needed weights GPU resident when possible; do not promise SSD-per-token streaming at VRAM speed. Add measured per-device allocation accounting, share immutable buffers only within compatible backend/device/model/quantization identity; keep KV per context.
3. Adopt upstream expert-cache implementation only after pinning and qualifying the native revision: host/disk expert residency, cache hit/miss, CPU share, pinned slots, pressure-aware eviction and prefetch. Astro needs measured per-device weight/KV/workspace/cache budgets before automatic large-model partial admission.
4. DirectStorage/D3D12/CUDA external memory requires a real backend allocator, shared resource compatibility, adapter LUID matching, fence ordering, error handling and numerical parity. Do not claim that a launcher flag uses DirectStorage. Gate on actual SSD/filesystem/device capabilities; preserve native mapped and buffered fallback. Native compression only after throughput and tensor integrity qualification; avoid compressing quantized data without evidence.
5. Roots native Lotus/PLaMo process paths now apply the equivalent storage policy without changing existing KV ABI or pinned engine. The portable policy sources and checks are synchronized from Six Stars commit 3853572f03f34df1b4a001589fafe0246fa55d5b (namespace adjusted); consolidate as a versioned shared package before divergent changes. Android JNI and other native engines require their own backend integration. Astro demand hints already drive Six Stars warm/load decisions. Extend capability reports to expose verified tier residency and transfer timings, not estimates labeled as observations.
6. Acceptance: Windows production build, device storage classification (including mounted volume, network, unknown), cancellation and revocation, fallback recovery, no duplicate model process, output parity, stress GPU pressure and concurrent Lotus usage. No benchmark claims before hardware measurements.

## Configuration
Six Stars config/runtime-manifest.json modelResidency is loaded by its launcher automatically. Roots desktop owns safe defaults in its PLaMo and Lotus process paths; no manual configuration is required. Explicit existing engine flags win. preferDirectIoOnSsd defaults true; maxPrefetchMiB defaults 512; allowMoeHostExperts defaults false; moeCacheMiB defaults 0. This is not a demo mode. No new process serves inference and no dependency on Python, CUDA toolkit or DirectStorage for baseline loading.

## Roots native DirectStorage integration
Synced native code from Six Stars 8cf9f6adc776625271244b789aeb3c84964c12a5. The standard Build-PoeticQuest.ps1 applies the native hooks after Roots Quest, KV, paired GPU pages and native append patches, on the same pinned b11960 source. Windows CUDA builds include DirectStorage 1.3.0 by default; -NoDirectStorage disables, -Cpu excludes interop. Build advertises wds-directstorage-cuda-v1 in its own --help only for eligible builds. Local runtime inspects that capability, actual model/shard storage and GPU settings, chooses non-mapped load mode and sets WDS_LLAMA_DIRECTSTORAGE=1. Mapped fallback resets the environment to 0 and retires the owned process before retry. Spark (spark2_5) is accepted for exact native slots, never assumed to support Roots sparse KV. Existing explicit model mappings remain unchanged. No model-name-specific loader or required new model download. PLaMo and standalone intelligence use the same policy if configured with the patched engine; existing verified stock release packs are not silently replaced. GPU acceptance remains outstanding; use tests/directstorage-hardware-check.py with the actual installed GGUF and patched server to compare final, staged and mapped modes.

### FunctionGemma and Development Lotus
Both explicit DevelopmentSpark and DevelopmentSelector mappings resolve through CognitiveNativeProvider and PoeticBackend.StartAsync. The patched native engine capability and physical media are evaluated on every launch, including FunctionGemma's smaller GGUF. Exact native slots remain in use; no sparse KV assumption for Spark or FunctionGemma. The user still chooses the actual local model and engine paths. FunctionGemma's selector now evaluates each permitted operation independently using its own tool-bearing template and a finite token grammar for a complete parameterless include/skip call. Native n_predict remains -1; context exhaustion, malformed calls and incomplete output are rejected. A failed or empty selection uses a recorded minimum host plan (staged implementation only if authorized; otherwise read-only architecture). No partial classifier output is executed. An empty source snapshot is a valid starting state for authorized creation.

### Native access-violation containment
Windows 0xC0000005 is a native process failure, not a context limit. The final shared-weight allocator is opt-in via WDS_LLAMA_DIRECTSTORAGE_FINAL=1 until physical GPU validation; staged DirectStorage remains the automatic eligible SSD route. WDS_LLAMA_DIRECTSTORAGE=0 selects conventional loading. After native direct startup, a real single-token decode and slot erase are required before declaring the private engine ready; failure stops the owned child and retries mapped. A process exit detected during HTTP requests quarantines that engine/model file identity for the host lifetime. Read-only development understanding/selection may restart once using mapped loading; staged implementation is never replayed automatically. Rebuilds change the identity. The exact crashing native instruction requires the diagnostic tail and crash dump; no claim of root cause without these.

### Native loader v2 correctness audit
The earlier loader changed the load mode to non-mapped and mixed a second CUDA stream with the native asynchronous upload path. The v2 staged path instead intercepts only contiguous, allocated GPU weight tensors with an exact original metadata size/type in the ordinary mapped loader. This leaves the stock mapped allocation, lazy tensors, padding, CPU weights and backend semantics intact. DirectStorage queue batches use a status array plus the completion fence. Qualification defaults to byte-for-byte GPU readback against the mapped GGUF for every transferred tensor, bounded to 4 MiB host scratch. A byte mismatch fails the model load. The new capability marker distinguishes incompatible v1 engines. Until actual hardware verification, the Roots launcher defaults to normal mapped loading; opt in with WDS_LLAMA_DIRECTSTORAGE=1 after rebuilding. WDS_LLAMA_DIRECTSTORAGE_VERIFY=0 is only for subsequent measured benchmark runs after correctness qualification. Final allocations are not automatically selected; direct-to-final qualification remains incomplete. No claim that the access violation was definitively caused by any particular native instruction.

The v2 release disables the final shared allocator at compile time (not merely via environment). Microsoft documents that Close stops further queue completion; it is not a drain. If an outstanding GPU read has indeterminate completion, terminate only the owning native child rather than free possibly live GPU resources. The hardware acceptance script now requires verified GPU bytes to equal all staged bytes and checks generated token parity against mapped baseline. This is a qualification mode with additional disk/cache and GPU readback cost, not a performance benchmark.

### Fast production transfer path
GPU readback and GGUF byte comparison are excluded from ordinary model loading. The native verification flag is off unless explicitly set to 1; the managed Roots loader sets it to 0. The standalone hardware qualification script alone explicitly enables it and verifies the counters. Normal transfers still check tensor metadata, source/destination bounds, request completion status and the CUDA/D3D12 ownership fence. Those checks are necessary for correct transfer completion and do not copy weights back from VRAM. The v2 staged path remains opt-in pending physical hardware qualification; the unqualified final allocator remains disabled.


### Windows native GDS research (driver qualification, not a transfer backend)

Reference: NVIDIA [gds-nvidia-fs](https://github.com/NVIDIA/gds-nvidia-fs/blob/master/src/nvfs-core.c), [DMA mapping](https://github.com/NVIDIA/gds-nvidia-fs/blob/master/src/nvfs-dma.c), [GDS architecture](https://docs.nvidia.com/gpudirect-storage/overview-guide/software-architecture.html), [CUDA driver attributes](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__TYPES.html). Linux pins GPU pages and establishes storage-controller DMA mappings through the NVIDIA/OS peer-memory interface (newer kernels also use PCI P2PDMA). This source is not a Windows display miniport. No documented Windows NVMe provider is available to this implementation. NVIDIA's Windows WinOF-2 PeerDirect interface is for supported NICs, not local NVMe. A CUDA pointer, BAR size, NT shared memory handle or D3D12 resource address is not a storage-controller DMA mapping.

Set WDS_LLAMA_GDS_PROBE=1 in the environment of a rebuilt Windows CUDA engine. The existing mapped GGUF hook queries the installed nvcuda.dll using the active CUDA context and actual allocated contiguous GGML weights, once per representative allocation/shard, and checks the opened file's disk extents for NVMe. It reports driver version, PCI ID, driver mode, GPUDirect RDMA/VMM capability, DMA-BUF capability, pointer capability and write visibility requirements. Unknown attributes are -1. No privilege escalation, raw BAR writes, raw disk commands, kernel driver replacement, weight mutation or extra readback occurs. Ordinary mapped loading still owns weights. The probe neither selects nor qualifies native P2P. It is compiled with the existing Windows CUDA DirectStorage hook but runs with that transfer path disabled. Production defaults are unchanged.

Rebuild with `powershell -ExecutionPolicy Bypass -File scripts/Build-PoeticQuest.ps1` (normal CUDA build; not -NoDirectStorage). Confirm the rebuilt server help advertises wds-gds-probe-v1. Run:

```
python tests/directstorage-hardware-check.py --gds-probe --engine "<rebuilt llama-server.exe>" --model "<existing local GGUF>"
```

The test starts only its owned engine twice, first in mapped mode with the probe and then a mapped baseline. It checks actual driver queries and generated greedy token IDs. Success is explicitly `probe_completed`, never native peer DMA qualification. Logs contain `provider=absent native_peer_bytes=0`. A negative or unknown driver capability is a valid observation and not a failed model load. Run with the GPU idle and a model that fits, on the NVMe volume. Physical hardware and Windows build validation are required.

Remaining native port gate: obtain a supported NVIDIA Windows kernel peer-memory registration and revocation interface for the storage controller, as well as an OS-authorized file-to-NVMe DMA submission interface honoring filesystem extents, encryption, IOMMU, allocation residency, DMA visibility and cancellation. Then add the read-only direct-to-existing-weight-buffer path with registered allocation lifetime, bounded file reads, completion fencing, and fail-closed status before publishing the model. Qualification must prove byte integrity and inference parity plus real native DMA telemetry (not a CUDA copy or DirectStorage destination counter). Do not enable a fake provider or overwrite NVIDIA's signed driver.


### Persistent Vulkan lifecycle integration boundary

Hardware-qualified packed NVMe loading and the exclusive same-process
allocation pool are now available in the native branch. The latest
native metadata cache is deliberately not a second model owner.
The existing resident Six Stars adapter borrows a live server and
must not start/stop or replace it. Roots-owned process launchers
currently release a process on revocation; that destroys its pool.

Pinned b11960 server-context already has load_model(), destroy(), and
handle_sleeping_state() called from the main server queue loop. A
persistent integration should reuse that exclusive lifecycle rather
than expose arbitrary model path changes over HTTP. The next gate is
a host-authorized local lifecycle command that distinguishes warm
park (retain bounded capacity) from real pressure/lease revocation
(trim idle allocations and destroy live contexts), reports observed
released bytes, and preserves generation/session identity. Contexts,
samplers, pending tasks, speculative/projector state and native KV
must be safely retired or checkpointed under their existing contracts
before transferring any weight allocation or tokenizer ownership.
Initial scope should be the qualified decoder-only, local NVMe Vulkan
path. Do not automatically enable server sleep retention or claim
reclaimed VRAM from a logical unload. Independent initialization
overlap and predictive chunk paging must be justified by measured
phases and explicit graph/fence dependencies; dense inference may
not read an entire model from NVMe for each token.


### Implemented standalone server retention

The b11960 standalone Windows Vulkan server now has an opt-in native
owner (WDS_NVME_SERVER_POOL_MIB) and finite post-park allocation lease
(WDS_NVME_SERVER_WARM_SECONDS). It uses the actual server queue idle
sleep/wake thread, excludes live/deferred slots and releases idle
allocations on lease expiry. With zero lease it keeps only parsed
metadata while asleep. The process guards the original single-file
model until shutdown. This is an incremental prerequisite for the
Astro controller, not a new remote model-management endpoint.
Existing Astro unload/native-switch/pressure decisions remain hard
process release; no new parked-state protocol is sent to a controller
that has not implemented it. Existing Roots exact-slot processes retain
--sleep-idle-seconds -1. Use the new physical server-residency acceptance
before enabling a controller's warm policy. Runtime model A/B swapping
through HTTP, independently evicting active layer weights, and predictive
inference hydration remain separate work. The latest 35.757 ms
nonstorage residual does not justify introducing unsafe concurrent
initialization solely for the earlier 290 ms estimate.

## Actual resident-model prefetch (explicit GPU experiment)

The latest synthetic preparation took 1433.223 ms before a 1021.914 ms
actual model load. Instead, prefetch one real GGUF with the existing
fast native GPU publication loader, keep its inference context alive,
and route demand to that same owner. No synthetic fill or byte readback.

    python tests/vulkan-server-residency-check.py --engine <llama-server.exe> --model <GGUF> --device Vulkan0 --fast --gpu-publication-cache --resident-prefetch

This mode starts only its own authenticated loopback server, disables
idle unload, waits for real model readiness, holds it for a configurable
interval, then runs three equal deterministic requests. It requires
complete admitted unbuffered accounting, actual GPU publication, a
dedicated transfer queue, token parity, and unchanged storage counters
across demand. Preparation and request timing are separate. The test
terminates its own process afterward. It is explicit eager prefetch,
not an automatic predictor or live concurrent paging implementation.

For manual or supervised startup, Start-VulkanResidentModel.ps1 accepts
an explicit GGUF, engine and Vulkan device. Set a private
ROOTS_RESIDENT_API_KEY first. It runs one foreground authenticated
loopback server with the real weight loader enabled, no synthetic
profile, no byte readback, and no idle unload. Call /health to establish
readiness; submit completion requests to the same process. The caller
or service supervisor owns termination and VRAM admission. Native
loader fallback can still occur on unsupported storage or layouts;
use the resident-prefetch benchmark to establish actual GPU publication.
Do not start another server on the same port or over an admitted GPU
budget. Automatic Astro/Poetic model prediction is not wired by this
launcher; existing qualified-only defaults are unchanged.
