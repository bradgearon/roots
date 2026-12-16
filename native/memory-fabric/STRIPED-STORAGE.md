# Addressed multi-channel storage

Opt-in version 1 of a local striped cache. Preparation assigns each logical
byte to a channel and explicit file offset using throughput weights, and
writes independent shards concurrently. It never modifies the original.
Each lane has one bounded staging buffer; total scratch is at most 256 MiB
by default. Windows uses explicit-offset overlapped ReadFile/WriteFile,
tries unbuffered aligned reads, and uses unbuffered writes for an entire
eligible shard (otherwise buffered). Unbuffered writes that fail abort
preparation; no partial manifest is published. Flushes precede publication.
No raw physical-device writes or direct GPU-to-NVMe DMA are claimed.

The small versioned .rootsmap lists absolute shard paths and logical/
physical offsets. It is a snapshot, not automatically invalidated if the
original changes later. Do not mutate shard files. The original can be
retained for fallback. Use distinct physical NVMe drives, not just drive
letters or partitions. Channel weights are relative measured throughput;
the caller chooses them. No automatic device discovery or probing in v1.

Build:
    cmake -S native/memory-fabric -B build/memory-fabric -DROOTS_MEMORY_FABRIC_VULKAN=ON
    cmake --build build/memory-fabric --config Release --target roots-striped-hello
    ctest --test-dir build/memory-fabric -C Release -R striped-hello --output-on-failure

Run the tiny C++ test with RAM or an actual mapped discrete Vulkan device:
    .\build\memory-fabric\Release\roots-striped-hello.exe hello .
    .\build\memory-fabric\Release\roots-striped-hello.exe hello-gpu .

The fixture intentionally splits the 16-byte greeting across two directories,
deletes the original, reads it through the fabric, tests a cross-stripe range
and rejects a truncated shard. Tiny reads use buffered IO. The GPU test
also submits a real GPU-to-GPU Vulkan copy before printing the greeting;
this is not a shader computation or proof of NVMe-to-VRAM peer DMA.
For aligned I/O and actual unbuffered-byte counters, run:
    .\build\memory-fabric\Release\roots-striped-hello.exe hello-io . R:\roots-cache U:\roots-cache
This writes and loads an 8 MiB temporary fixture through two real paths.
If both directories are on the same disk it still tests addressing but
not independent channel throughput. CTest runs it using local directories.

Prepare a real model, using existing directories on distinct physical disks:
    .\build\memory-fabric\Release\roots-striped-hello.exe prepare R:\models\devstral.gguf R:\models\devstral.rootsmap R:\roots-cache 7 U:\roots-cache 5
    .\build\memory-fabric\Release\roots-striped-hello.exe load R:\models\devstral.rootsmap 0 5368709120

The load CLI imports the requested logical range into RAM and reports
elapsed time and completed unbuffered bytes. The library can target any
registered fabric provider, including Vulkan. Provider uploads serialize
within the existing fabric lock; other lanes can read concurrently.
No automatic llama.cpp interception yet: the existing Vulkan model loader
still opens its original GGUF, and needs a separate map-aware adapter.
No readback or content comparison in production preparation or loading.

## Manage existing Windows caches

Prepare on C:, R:, U: by default:
    .\scripts\Prepare-StripedModel.ps1 -Model "<original.gguf>"

Inspect, move only the S: shard to C: (same map and offsets), or remove:
    .\scripts\Manage-StripedModel.ps1 "<model.rootsmap>"
    .\scripts\Manage-StripedModel.ps1 "<model.rootsmap>" -Action Move -From S -To C -WhatIf
    .\scripts\Manage-StripedModel.ps1 "<model.rootsmap>" -Action Move -From S -To C
    .\scripts\Manage-StripedModel.ps1 "<model.rootsmap>" -Action Remove -WhatIf

Stop all readers before changing a cache. The move copies the existing
shard using ordinary Windows file copy, checks its length, flushes it,
atomically replaces the manifest and then deletes the old shard. It
does not reconstruct the GGUF or change the other lanes. Remove deletes
only exact standard cache shard paths, their empty generation directories,
and the selected map; it never deletes the original GGUF. No recursive
cleanup or content verification. Use trusted locally generated manifests.

## Queued Windows loads

The existing load command now defaults to aligned VirtualAlloc system RAM
and one independent overlapped reader per lane. No application staging
copy is needed in this route. The old load-staged command preserves the
previous baseline. Default 8 MiB requests, depth 8, aggregate 256 MiB
outstanding/staging budget (effective depth may be clamped per lane).
Optional depth and chunk MiB follow the byte count.

    roots-striped-hello.exe load model.rootsmap 0 5368709120
    roots-striped-hello.exe load-staged model.rootsmap 0 5368709120
    roots-striped-hello.exe load model.rootsmap 0 5368709120 4 16
    roots-striped-hello.exe load-gpu model.rootsmap 0 5368709120 8 8

load-gpu allocates segmented device-local host-visible Vulkan buffers
on the first suitable discrete GPU, and publishes completed reads via
bounded ordinary RAM staging and CPU streaming stores to their mappings.
Never issue ReadFile directly to GPU memory. This is not native GPU copy
queue publication or peer DMA. No model readback for these benchmarks.
The existing 8 MiB hello-io test now also checks queued aligned and
unaligned RAM loading. Report fields distinguish direct_ram_bytes,
staged_gpu_bytes, request count, sum of lane peak pending (not a
simultaneous global peak), staging capacity and allocation_ms separately
from ingress elapsed_ms. No hardware speed claim until measured.

## Shared native Vulkan queue (Windows)

    roots-striped-hello.exe hello-gpu-native .
    roots-striped-hello.exe load-gpu-native model.rootsmap 0 5368709120 24 8 3 auto

The native route uses the existing rolling Vulkan host ingress engine,
extended to accept multiple file handles in one request plan. Chunks are
interleaved across lanes and completed reads are submitted directly as
Vulkan buffer copies from a coherent non-device-local host ring. No CPU
payload memcpy into the GPU destination. A dedicated transfer family is
preferred in auto mode; graphics selects a general-purpose queue.
The host ring, open shard handles and segmented VRAM allocation are reused
within this process across all repeats. No model verification or prefill.
The fixture explicitly tests a 16-byte GPU round trip; it is not a model
verification. Native route supports four-byte-aligned destination extents;
unaligned storage ranges use buffered reads. Read failures invalidate the
load, with no silent fallback to another route. Allocation/setup costs are
separate from trial wall_ms and rolling ingress elapsed_ms. Slots are
TOTAL across all lanes (even 2..32), not per drive. No interprocess pool,
no llama.cpp striped integration, and no physical peer DMA claim.

Tune the native queue automatically on the current cache:
    .\scripts\Tune-StripedGpu.ps1 model.rootsmap -Probe

The tuner ranks median repeat throughput after discarding the first trial
of each configuration. It does not change the layout, and recommendations
are hardware/run specific. The optional probe measures up to 1 GiB of
each shard independently with direct unbuffered RAM reads. Use those
numbers as initial relative preparation weights, not as an assertion of
concurrent bandwidth. Automatic redistribution is not enabled.

Optional first-use experiment: append prewarm to load-gpu-native. It fills the actual
unused GPU allocations and samples the host copy ring before real data loading.
Prewarm time is reported separately; include it when comparing total cold latency.
No readback. The default remains no synthetic warmup.
Poetic Quest: rebuild Vulkan, then run tests/devstral-striped-smoke.py --engine
<server.exe> --model <original.gguf> --map <matching.rootsmap> --host-layers 16.
The explicit map and model pair must correspond to the exact original snapshot.
Eligible native GPU startup publication reads from stripes; fallback and pinned
host weights still read the original. No live NVMe paging or cross-process pool.

### Read-only NVMe saturation diagnostic (Windows)

The original probe drains every 64 MiB. The new probe-saturation command
compares that batched baseline with one continuous overlapped read queue
per shard, independently or simultaneously. Direct mode reads into
ordinary aligned RAM without a CPU staging copy; staged mode measures
an additional streaming publication copy. It checks I/O completion and
length only, not weight content. Anonymous scratch pages are touched
before timing; this setup is separately reported and is not model warmup.
The full-sample RAM destination is diagnostic only (8 GiB total limit,
4 GiB per lane). No writes, repartitioning or cache replacement.

    roots-striped-hello probe-saturation <map> 1073741824 all 16 1024 direct
    roots-striped-hello probe-saturation <map> 1073741824 0 8 8192 batched

scripts/Test-StripedSaturation.ps1 sweeps depth/chunk settings on each
lane and on all lanes together, saves raw logs and CSVs, and proposes
relative stripe weights from the fastest concurrent configuration.
Per-lane rates in simultaneous tests are average rates until each
lane finishes; they are not an independent proof of sustained concurrent
bandwidth. The aggregate uses total bytes divided by common wall time.
The suggested weights must be validated by a later end-to-end layout
test. Optional -Gpu runs the existing native Vulkan publication test
separately. No production loader changes in this diagnostic.

### Adaptive physical-lane admission (experimental)

Set WDS_NVME_STRIPED_SCHEDULE=adaptive to compare completion-driven lane
admission against the original round-robin order. Both the standalone
native GPU benchmark and RootsMap GPU publication use the same path.
Raw and buffered reads share a lane ID; each lane keeps its FIFO order.
The scheduler uses actual requested bytes per lane as relative admission
weights, and reevaluates outstanding read slots on each refill. It does
not measure bandwidth online or enlarge the global staging ring.
Only multi-lane combined ingress is affected; original order remains the
default. Per-lane peak pending and completed bytes are logged to stderr.
This assumes the caller's destination extents are disjoint, as in the
existing striped publication paths. No extra storage reads, readback,
or prewarm. Hardware qualification pending.

### First-use GPU destination experiment

For the standalone native striped benchmark set WDS_NVME_GPU_DESTINATION=local
to allocate non-host-visible, device-local buffers without mapping them.
Default remains the original mapped device-local allocation. This is a
benchmark A/B, not a change to the production llama allocator, which already
has a separate local-memory route. Native-only buffers reject CPU reads and
writes; fixture readback continues using the original mapped provider.

WDS_NVME_GPU_TIMESTAMPS=1 adds per-slot GPU timestamps if the selected
queue family supports them. Query results are collected only after the
existing retirement fence signals, without an extra wait. Sum of timestamp
intervals and submit-to-retirement ages are not exclusive GPU busy time;
they may overlap and include scheduling delays. The first-retired copy
is not necessarily the first submitted copy. Zero samples means timing
unavailable. Use the same map/slots/chunk for both destination modes and
separate processes, compare actual first transfers including allocation
and ring setup. No synthetic prewarm or weight readback.

### Larger native GPU staging rings

The load-gpu-native command supports up to 32 even slots at up to 64 MiB each (2 GiB maximum). Its budget grows to match the explicitly requested slot capacity. For example, 8 64 uses 512 MiB and 16 64 uses 1 GiB. Other benchmark and striped cache preparation defaults remain unchanged. Actual allocation failures still fail the requested operation.
