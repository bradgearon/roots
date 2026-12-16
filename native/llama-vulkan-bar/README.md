# Portable Vulkan engine and experimental local NVMe weight reads

The default new build is Vulkan on this branch. Explicitly select CUDA
for existing CUDA-specific kernels or Cpu for a CPU-only engine.

    .\scripts\Build-PoeticQuest.ps1
    .\scripts\Build-PoeticQuest.ps1 -Backend Cuda

Build with the Vulkan SDK, Visual Studio C++ and CMake. Vulkan does not
link CUDA or Microsoft DirectStorage. The default output tree is
%LOCALAPPDATA%\Roots\engines\llama-quest-b11960-vulkan-build; existing
CUDA installation and engine mappings are not overwritten.

Upstream b11960 Windows x64 ZIP asset sizes (official GitHub release):
Vulkan 37,345,851 bytes (35.62 MiB); CUDA 12.4 engine 279,763,224 bytes
plus 391,443,627 bytes redistributable (640.11 MiB total); CUDA 13.4
engine 164,986,387 bytes plus 423,535,356 bytes redistributable
(561.26 MiB total). Approximately 94% download reduction. Models and
installed vendor display drivers are excluded. Roots build size must
be measured separately.
https://github.com/ggml-org/llama.cpp/releases/tag/b11960

## Qualified Devstral startup baseline

See [qualified profile and ownership boundaries](QUALIFIED-DEVSTRAL.md)
for the reproducible RTX 5080 option set, resident launcher and measured
qualification. This is opt-in; older examples below are historical.

## Current transfer correctness policy (supersedes historical results below)

Direct Win32 ReadFile into Vulkan device-local host-visible memory is no
longer used by the model loader. On RTX 5080, successful completion
returned incorrect zero bytes at page-aligned offsets, including a
64 MiB outstanding configuration. A verified load could pass while its
subsequent fast load failed token parity. This does not prove which
Windows/driver/DMA component failed; it disproves the destination's
reliability. Vulkan HOST_COHERENT is not a Windows storage DMA contract.

All model reads now target ordinary aligned VirtualAlloc system RAM
with one reusable slot per outstanding operation. On exact completion,
only returned bytes are copied to that request's original destination.
A slot is reused only after the copy finishes. Errors cancel and drain
before reuse or whole-range fallback. A store fence precedes publication.
The ring payload is bounded by the configured 64–256 MiB budget
(plus alignment padding); no full-model staging allocation is added.
Other reads remain overlapped during each CPU copy. No verification
readback is required on fast loads; full qualification remains required
for tuning. The standalone raw device-mapping probes remain experimental.

The `WDS Vulkan NVMe staging` record reports physical bytes copied,
ring payload capacity, CPU copy time and zero direct-GPU I/O bytes.
Unbuffered coverage means unbuffered **file** reads, not direct writes
from NVMe to VRAM. Storage wall time includes the copies. The request
sweep requires the new route marker and exact staging counters. Direct
peer DMA remains unqualified. Hardware correctness and performance
must be retested on the rebuilt Windows engine.

## Experimental storage path

Enable once in the environment of the Roots host or standalone server:

    $env:WDS_LLAMA_VULKAN_BAR='1'
    & "<Vulkan llama-server.exe>" -m "<local NVMe GGUF>" --device Vulkan0 --load-mode mmap -ngl all --host 127.0.0.1 --port 18081

Use --list-devices to select the actual physical GPU. Unqualified
unbuffered reads remain opt-in, not a production default. Set the flag
to 0 to restore upstream loading. The manager admits every model size
on confirmed NVMe in v2, including warm reloads and eligible shards of
mixed-media models. Each actual file is independently checked by the
native reader; a non-NVMe file retains mapped fallback. Explicit
operator flags, lazy/CPU experts, mlock/check-tensors, CPU allocations
and native state compatibility remain authoritative.

The capability gate now checks owned contiguous Vulkan weight storage
with DEVICE_LOCAL + HOST_VISIBLE + HOST_COHERENT on either a discrete
or integrated GPU. There is no NVIDIA vendor-ID gate. Software Vulkan
devices, host imports, unsupported memory and tensor views do not enter
the experimental path. A unified-memory GPU shares system RAM; its
allocation must not be reported as discrete VRAM.

1. Prefer unbuffered reads into aligned system RAM, then copy into the
   exact sector-aligned mapped destination.
2. Use buffered ReadFile into the same bounded RAM ring for incompatible
   alignment or rejected unbuffered I/O, then copy completed bytes to
   the final Vulkan mapping. This route is not unbuffered or peer DMA.
3. If the file, allocation or I/O is unsupported, the upstream loader
   overwrites the entire tensor. Partial synchronous failures never
   publish a partial tensor. No raw disk access or writes.

The native adapter verifies actual source file identity and confirmed
single-extent physical NVMe. Unaligned edges on successful unbuffered
reads use existing mapped source bytes. Coverage counters account for
unbuffered, buffered, edge, fallback, candidate, shared-memory and
verified bytes separately. Experimental mode suppresses eager file
prefetch. Production loading does not copy GPU bytes back for testing.

## Hardware qualification

    python .\tests\directstorage-hardware-check.py --vulkan-bar --device Vulkan0 --engine "<Vulkan llama-server.exe>" --model "<local NVMe GGUF>"

Verify every accepted tensor byte and greedy token IDs versus ordinary
Vulkan loading. The default requires 1 MiB of successful unbuffered reads;
--minimum-vulkan-mib adjusts this. --allow-buffered-only permits
qualification of the broader final-destination path while keeping
unbuffered qualification separate. On UMA, upstream verification can
read the shared mapping rather than a dedicated GPU-to-CPU copy.
No report claims native P2P qualification. Even successful unbuffered
reads may use kernel staging or nonresident allocations. Actual SSD DMA
addresses and physical residency still require hardware/driver evidence.

The current adapter is Windows x64-specific. Vulkan compute itself is
portable to other supported GPUs and OSes, but Linux/Android storage
backends, CPU-only paths, separate GPU selection/admission and the Roots
CUDA-specific paired sparse KV kernels require their own implementation
or fallback. Exact native slots are supported; never silently translate
CUDA device ordinals to Vulkan ordinals. Existing explicitly configured
engines are preserved. Full GPU inference, package size and performance
of the patched build require separate hardware validation.

References:
https://learn.microsoft.com/windows/win32/fileio/file-buffering
https://docs.vulkan.org/spec/latest/chapters/memory.html
https://docs.vulkan.org/guide/latest/synchronization_examples.html


## Hardware safety gate (RTX 5080 observation)

A real 4 MiB unbuffered ReadFile completed but returned incorrect
GPU-visible bytes. Until this is resolved, the native experimental
loader requires BOTH WDS_LLAMA_VULKAN_BAR=1 and
WDS_LLAMA_VULKAN_BAR_VERIFY=1; an accepted tensor must pass byte
comparison. Without verification it falls back to upstream mapped
loading. Roots managed residency deliberately suspends experimental
storage reads, keeping Vulkan inference and the normal no-readback
path available. Run the standalone hardware check for diagnostics.


## Queued storage experiment

The loader now shares the standalone probe's overlapped queue. Set
WDS_NVME_QUEUE_DEPTH (1..32, default 8) and WDS_NVME_CHUNK_KIB
(4..16384, default 1024). Actual depth is capped by the tensor size
and 64 MiB outstanding budget. Unbuffered chunks obey the confirmed
sector alignment; buffered fallback uses exact ranges. Failures drain
all requests before any whole-tensor fallback. Queue stats report
requests and peak pending operations. Parallelism is within a tensor,
not across tensor allocation/verification boundaries. The verification
gate remains mandatory; this does not enable production reads.


## Cross-tensor batching (supersedes per-tensor queue limitation)

The shared queue can now read up to 64 distinct tensor ranges from one
GGUF shard per batch, sorted by source offset. No application data
staging allocation. The caller retains all mapped model allocations
through the synchronous batch completion. Destinations must be distinct;
overlap, file change, batch capacity and noneligible upstream work force
a drain. Unbuffered and buffered phases are separate. The 64 MiB in-flight
cap remains; this is different from the logical batch size, which can
contain more bytes. All I/O is drained before verification/fallback.
Every completed experimental tensor must match the reference; an invalid
tensor aborts the experimental load. Production remains disabled.

Configuration:
- WDS_NVME_QUEUE_DEPTH: 1..32 (default 8)
- WDS_NVME_CHUNK_KIB: 4..16384 (default 1024)
- WDS_NVME_BATCH_TENSORS: 1..64 (default 64, 1 reproduces per-tensor scheduling)
- WDS_NVME_BATCH_MIB: 1..1024 (default 256; a larger individual tensor runs alone)

Logs distinguish peak batch size, peak outstanding requests, and actual
simultaneously outstanding distinct tensors, including separate
unbuffered and buffered peaks. A batched tensor list alone does not
prove concurrency. End-to-end readiness includes full verification,
model startup and cache effects; read_ms measures only queue operations.

```powershell
$env:WDS_NVME_QUEUE_DEPTH='32'
$env:WDS_NVME_CHUNK_KIB='1024'
$env:WDS_NVME_BATCH_TENSORS='64'
python .\tests\directstorage-hardware-check.py --vulkan-bar --require-parallel-tensors --compare-single-tensor --device Vulkan0 --engine "<patched Vulkan llama-server.exe>" --model "<local NVMe GGUF>"
```

For the 16 KiB / 0.176 ms observation, the single-read throughput is
about 88.8 MiB/s. To isolate request size while holding total transfer
constant, use e.g. 1 MiB total, --qd 32 --chunk-kib 16 (64 requests),
rather than 16 KiB total and one effective request. These are latency
and queue-depth tests, not evidence of physical peer DMA.


The standalone v5 diagnostic no longer scans the uncached BAR byte-by-byte.
Full-model verification still uses ggml_backend_tensor_get with exact comparison;
its scratch buffer is reused across batches and verification/fallback time is
logged separately from IO. Managed production remains disabled pending qualification.


## Optimized parallel model-weight loading

Physical RTX 5080/NVMe v5 slice runs at 64 MiB, QD32, 1 MiB requests
measured 2478.228, 2459.864 and 2470.890 MiB/s, with full GPU equality.
The experimental actual tensor loader now defaults to QD32/1 MiB
(standalone probe default remains QD8), 64 tensors per batch and
256 MiB logical batch capacity. It never exceeds 64 MiB in flight.

The loader sorts actual weight ranges and joins only exactly adjacent
file offsets AND mapped destinations within the same backend buffer,
before splitting the group's aligned middle and edges. This can
reduce the request count and admit sector-compatible groups of small
tensors without changing their layout, overwriting any gaps, or
allocating application staging. Every member tensor is still fully
verified. Distinct allocations and gaps never merge. All reads drain
before fallback, verification or release. WDS_NVME_COALESCE=0 disables
merging for an A/B check; WDS_NVME_BATCH_TENSORS=1 restores per-tensor
scheduling. WDS_NVME_VERIFY_MIB (1..64, default 16) bounds the reused
GPU readback scratch and reduces small fence/copy overhead.

Logs separately report aligned eligibility, planned spans/tensors,
merges, read throughput per route, GPU verification, edge and fallback
copy time. Peak pending tensor counters are conservative counts of
distinct outstanding spans: a joined span can represent multiple
tensors. They do not claim controller hardware queue depth. No
guarantee all original GGUF offsets match Vulkan alignment; unsuitable
spans still use safe buffered or ordinary loading. The hardware
acceptance script reports route coverage and only attributes a raw
read-time ratio to scheduling when byte coverage is identical.
The production safety gate remains; full-model qualification is
required. Slice throughput is not a measured full-model startup time.


## Fast-v3 experimental loading (supersedes mandatory readback policy)

The v5 standalone runs confirmed three complete, matching 64 MiB GPU
copies at about 2.59 GB/s. The first whole-model benchmark, however,
recorded zero experimental tensors in both requested modes. Do not
attribute its startup times to the NVMe path. A new runtime marker in
llama.dll reports activation, mmap/validation context and rejection
counts synchronously to stderr, independent of normal logger filtering.
The help capability marker is wds-vulkan-bar-fast-v3; select the actual
Release exe and its matching DLLs.

WDS_LLAMA_VULKAN_BAR=1 explicitly opts into this experimental loader.
WDS_LLAMA_VULKAN_BAR_VERIFY=1 enables exhaustive readback for diagnostics.
Without it there is no GPU readback or verification scratch allocation.
The source mmap is not eagerly prefetched; only unaligned edges/fallback
need source bytes. File identity, exact byte count, safe mapped bounds,
coalescing and cancellation/drain are unchanged. Counters distinguish
verified_bytes from fast_bytes. The earlier failed slice and absence
of full-model qualification mean successful fast-mode inference is not
proof that all weights match. Managed Roots admits this mode only with
the explicit opt-in, new engine marker, NVMe storage and no strict
qualification requirement. Ordinary loading remains the default.

```powershell
python .\tests\directstorage-hardware-check.py --engine "<patched Release llama-server.exe>" --model "<GGUF>" --vulkan-fast --device Vulkan0
```

Use --vulkan-bar for full readback qualification, optionally --compare-fast
and --compare-single-tensor. Fast mode checks actual activation, transfer
coverage and deterministic inference tokens, but intentionally never
sets byte qualification. All comparisons are uncontrolled-cache timings.
No GGUF rewriting or CUDA dependency is introduced.


## Sector-layout v4: direct weight envelopes, no extra model file

The first successful Gemma E4B whole-model run loaded 719 tensors /
4,064,368,808 candidate bytes, but only 26,271,744 bytes (0.6464%)
unbuffered. The remainder was buffered file IO into mapped GPU
weights. The GGUF weight index already contains exact file offsets
and lengths. Use it to plan per-tensor private GPU slots before binding
the model weights, instead of creating a second GGUF or cached index.

Each compatible slot reserves the complete sector-rounded file
envelope, with its tensor at the matching offset inside the slot.
The actual mapped Vulkan base, logical allocation bounds, descriptor
alignment and file geometry are checked. Full sectors are queued
straight into these final allocations, including tensor head/tail
bytes. The user-visible tensor retains exactly its original type,
shape and length. Adjacent exclusive sectors can coalesce only within
one allocation; padding is counted separately, never as useful weight
bytes. An isolated final short EOF sector is attempted with an exact
expected byte count; only that tail falls back if unsupported.

If a Vulkan descriptor alignment is incompatible with the source
residue, the context has views/synthetic weights, the actual mapping
is not compatible, memory is tight, or IO fails, retain the safe
existing paths. Ordinary allocation remains the default without the
explicit storage opt-in. WDS_NVME_SECTOR_LAYOUT=0 restores the old
allocation for comparison; QD32 and 1 MiB requests remain defaults.
No disk cache, raw disk reads, GGUF modification, additional SDK or
persistent GPU addresses. Padding is bounded to 64 MiB per context
(and ordinarily less than 8 KiB per tensor on a 4 KiB sector drive).
Coverage refers to admitted Vulkan weight bytes, not metadata, CPU
tensors, or physical SSD peer DMA.

First validate the new layout on hardware (the previous full-byte
qualification was for the older allocation). Then benchmark fast mode.

```powershell
python .\tests\directstorage-hardware-check.py --engine "<patched Release llama-server.exe>" --model "<GGUF>" --vulkan-bar --device Vulkan0 --minimum-unbuffered-fraction 0.99 --compare-fast
```

Use --minimum-unbuffered-fraction 1 for an exact 100% candidate-byte
requirement. Check sector_allocation, envelopes, unbuffered_candidate_fraction
and all_candidate_bytes_unbuffered. Any incompatibility or rejected
last sector can make strict 100% fail; do not round it up or infer it
from a successful inference. The fast path does not require readback.
Full-engine compilation and GPU qualification are separate from the
pure planner and ordinary-file queue tests.


## Startup regression diagnostic

The first v4 hardware attempt exited with Windows fail-fast status
0xC0000409, even with WDS_NVME_SECTOR_LAYOUT=0. That status alone
does not identify the native fault. The sector metadata is now scoped
to load_tensors on the invoking thread rather than stored in an added
llama_model_loader member. The patch also removes that member on an
existing v4 checkout. This restores the upstream loader object layout;
it is a defensive change, not a confirmed root-cause diagnosis.
WDS_NVME_TRACE=1 writes synchronous phase markers before and after
metadata parsing, allocation, and storage batches, including when
ordinary mapped mode is selected. The acceptance script prints native
log tails and exit codes on failures, and --mapped-only isolates startup
with experimental storage disabled. Disable trace logging for subsequent
performance runs (WDS_NVME_TRACE=0). Rebuild all matching binaries after
the layout migration; no model or user data is modified.


## Mixed tensor planning and admission diagnostics

The next physical report completed the old 719-tensor route with byte
and token equality, but had no sector allocation records. The previous
planner could silently reject a whole context for one incompatible
tensor or a tensor larger than the GGML grouping target. The planner
now preserves ordinary slots for unsuitable owners, supports bounded
same-context views of already enumerated owners, and treats the
suballocation limit as a grouping target rather than a hard single
tensor limit. Actual backend allocation still enforces device limits.
Unsupported preallocated/foreign view layouts fall back as a context.
Every refusal logs a reason, buffer type, and optional tensor name
and byte count; the acceptance report includes these records. The
physical cause of the earlier empty plan is not yet established.
The patch copier preserves unchanged Vulkan source timestamps; this
does not change upstream shader generator dependency rules.


## Stream v5: fewer drain boundaries and packed immutable sectors

The physical Gemma E4B test of v4 achieved 100% unbuffered loading:
719 tensors, 4,064,368,808 useful bytes, 15 batches, 4,468 requests,
4 GPU allocations, 2,914,136 bytes padding, 1,582.849 ms fast transfer,
2.422 s to ready, and full verified-byte plus greedy-token parity.
This is the hardware baseline, not a v5 measurement.

v5 plans contiguous source sectors in the same GPU allocation.
Two logical weight ranges are still disjoint; shared leading/trailing
sectors are permitted only when their original file bytes map to
identical GPU addresses. Envelopes are unioned before submission,
including deduplication of matching short EOF sectors. No unrelated
file bytes are mapped onto other tensors. Old layout remains available
with WDS_NVME_PACK_SECTORS=0. WDS_NVME_COALESCE=0 also disables packing.

Whole compatible contexts can be gathered into one submission (up to
8192 metadata ranges / 16 GiB of logical weights by default). File,
noneligible tensor, logical overlap and size barriers still drain.
The real in-flight limit is unchanged: QD32 with 1 MiB requests and
at most 64 MiB in flight; the scheduler already replenishes each
completed request. The final short sector is isolated as before.
No IO is allowed to outlive the loading call or publish incomplete
weights. The queue validates destination intervals in O(n log n).
WDS_NVME_STREAM=0 restores legacy 64-tensor/256 MiB batches. Explicit
batch settings remain available; for a large non-envelope context
the legacy policy is retained.

The log includes actual submitted physical bytes, transfer call count,
peak submitted spans, allocation planning/allocation/binding time, batch
wall time and native tensor-phase time. Historical peak_pending_tensors
counts outstanding merged ranges, not individual tensors; after packing,
one range can contain many weights. The benchmark polls readiness at
25 ms rather than 250 ms. Trace defaults off during measurement.

    python .\tests\directstorage-hardware-check.py --engine <exe> --model <gguf> --vulkan-bar --device Vulkan0 --minimum-unbuffered-fraction 1 --compare-fast --compare-private-sectors

The A/B uses one engine and compares optimized fast loading with the
previous private allocation/short batch mode, requiring identical 100%
unbuffered coverage and greedy tokens. It does not control OS cache
state or prove physical peer DMA. To compare a larger request size
separately, set WDS_NVME_CHUNK_KIB=2048 (still within the 64 MiB bound);
do not assume it improves the already-measured 1 MiB setting.
No GPU-inference overlap, runtime weight eviction, driver-level
transfer profiling, or physical cold-cache speedup is established by
this change. Those require separate integration and hardware testing.


## Request-size tuning and native allocation reuse

The v5 physical report achieved 719/719 tensors and 100% unbuffered
coverage, 6 spans, one model batch, 3880 requests and 22360 bytes of
allocation padding. Useful weight throughput was 2.990 GB/s in fast
mode (1359.140 ms), versus 2.572 GB/s for the same-binary v4-style
private-sector comparison. Both verified and fast output matched the
mapped baseline. The allocation phase varied from 6.670 ms to
182.029 ms; it is not yet a reproducible 182 ms cost.

Use the repeatable hardware sweep instead of picking a request size by
one observed run:

    python .\tests\vulkan-stream-tune.py --engine <exe> --model <gguf> --device Vulkan0 --repeats 3

Default configurations are 1 MiB/QD32, 2 MiB/QD32, 4 MiB/QD16 and
8 MiB/QD8, each within 64 MiB outstanding IO. Each is first fully
readback-verified against the same mapped baseline. Then fast runs
are shuffled by round and measured with median/min/max timings.
The report selects best observed storage and ready medians separately.
No runtime default changes until measured. Use --config 2048:16 etc.
The OS/device cache state and competing GPU use are uncontrolled.

The patched native engine now exposes an explicit allocation-reuse
session via wds-vulkan-pool-api.h. This is NOT a global or automatically
enabled pool. An embedding host must call llama_wds_vulkan_pool_begin
with an explicit idle-byte budget on its exclusive model-lifecycle
thread, after enabling WDS_LLAMA_VULKAN_BAR. Synchronize and destroy
every context/sampler/graph using a model before freeing that model.
Keep that same thread and session for successive loads; end the
session before backend shutdown. Idle buffers can be trimmed explicitly.
The budget bounds retained idle GGML capacity, not active weights,
KV/workspace or physical VkDeviceMemory allocation size.

Only successfully loaded sector-weight buffers from that session can
be returned. The backend checks ordinary owned, mapped, coherent
discrete Vulkan memory and unique backing-buffer ownership. Best-fit
reuse requires identical backend buffer type/device and alignment,
with at most 4 MiB (and at most 1/64) capacity excess. All new logical
weight bytes are reloaded. No old model identity or KV is restored;
idle allocation memory can contain residual old weight bytes and must
remain in the same trusted process. Unmatched idle buffers are released
before the new model's context allocation; allocation failure can
release idle capacity and retry. Failed/aborted loads do not recycle.

Build the acceptance executable with the normal shader cache:

    .\build-poetic-quest.cmd -ResidencyCheck

Then:

    python .\tests\vulkan-residency-check.py --engine <bin/Release/roots-vulkan-residency-check.exe> --model <gguf> --device Vulkan0 --pool-mib 4096

Optional --other-model supplies a second compatible decoder model.
The test runs A -> B -> A -> A twice in separate processes: control
without the pool and experimental with the pool. Inside each process
the backend remains live and model contexts are synchronized and freed
before models. The wrapper requires all admitted bytes to be read
unbuffered and GPU-verified on every pass, per-pass token parity, real
allocation hits, and the idle budget. It reports actual allocation
and load times, including full verification; no speedup is assumed.
Native compile checks are not physical qualification.

The normal llama-server executable does not activate this explicit
session; restarting a process cannot retain its Vulkan allocations.
Production Roots/Astro integration needs a persistent in-process
model owner with exclusive lifecycle and budget control, not an
environment flag on separately restarted servers. Runtime chunk
eviction/reload during inference, predictive prefetch, overlapping
context initialization with I/O, cold-cache and physical DMA profiling
remain separate work. This avoids invalidating the proven loader or
using buffers while an inference graph is still executing.


### Pool v7: explicit retirement and checkout diagnostics

The first physical pool test returned zero buffers after four successful
verified reloads. 16 misses, 0 hits; actual eligible allocation capacity
4,064,391,168 bytes was within the 4096 MiB idle budget. The v6 logs did
not identify which recycling gate rejected the buffers. This change
does not claim to have proved the root cause.

v7 validates the loaded backend registry before starting the residency
test and explicitly changes the backend C++ translation unit on upgrade
so stale incremental builds do not silently leave an old callback.
The Release build wrapper probes the actual loaded backend when
-ResidencyCheck is requested. An older or mismatched DLL fails early.

The model ownership release record identifies session, readiness,
tracked buffers and contexts. Every return/checkout decision reports
its reason, byte count and backing reference count. GGML usage ANY is
allowed only for explicitly tracked successfully loaded sector owners;
COMPUTE remains rejected. A buffer with shared backing references can
be retired into a bounded quarantine, but no memory is reset, written
or lent out until a later checkout revalidates exclusive backing
ownership, device, mapping and alignment. Budget/trim account for
quarantined buffers too. This is not a substitute for the exclusive
lifecycle API contract or context synchronization/destruction.
Unmatched/quarantined buffers are released normally before the new
context needs memory. No pool is enabled by default.

    .\build-poetic-quest.cmd -ResidencyCheck
    python .\tests\vulkan-residency-check.py --engine <residency-exe> --model <gguf> --device Vulkan0 --pool-mib 4096 --pool-only

Pool-only mode avoids repeating the no-pool control while diagnosing
release. It cannot set full A/B qualified=true. Run without --pool-only
for full qualification. Failed return on the first pass stops early
rather than doing three more allocations with no retained memory.
The verified NVMe reader and packed layout are unchanged. The 8 MiB/QD8
setting won the measured request-size sweep, but no global defaults
are changed by this fix.


### Hardware-tuned streaming and fast pool reload measurement

Two independent pool-v7 runs returned all four weight buffers on the
first release and reused them all on the next three passes: 12 hits,
4 initial misses, 4,064,391,168 bytes retained and 12,193,173,504
cumulative reused bytes. Every pass read 4,064,368,808 candidate
weight bytes unbuffered and GPU-verified, with repeat greedy token
parity. Median warm allocation took 0.024 ms. The 4096 MiB and 16384
MiB idle budgets gave warm load medians of 3074.953 and 3066.718 ms
respectively; no evidence that retaining more capacity helps this
model. These were pool-only reports, not fresh no-pool A/B runs.

Packed streaming now defaults to 8 MiB / QD8, based on the repeatable
U: and R: request-size sweeps. Historical standalone and private-sector
defaults are unchanged. The 4 MiB / QD16 configuration was marginally
faster on R:; 8 MiB / QD8 was nearly identical there and won the U:
sweep. Explicit WDS_NVME_CHUNK_KIB and WDS_NVME_QUEUE_DEPTH still win.
With no explicit depth, packed mode chooses a depth within 64 MiB.
The existing 64 MiB safety cap always applies, so a requested 16 MiB /
QD32 is effectively at most QD4, not 512 MiB outstanding. New logs
include effective depth, effective chunk size and actual upper bound
on outstanding IO across the transfers. The tuning sweep now includes
16 MiB / QD4 as a separate candidate.

    .\build-poetic-quest.cmd -ResidencyCheck
    python .\tests\vulkan-residency-check.py --engine <residency-exe> --model <gguf> --device Vulkan0 --pool-mib 4096 --pool-only --fast-reloads

Fast-reload measurement verifies every distinct model on its first
load in the same process; repeat loads skip the optional GPU readback,
not the actual NVMe transfer or completion checks. Require 100%
unbuffered coverage, correct verification/fast counters and matching
tokens against the verified first load. With the same model four
times, the final three passes measure fast reuse. The default test
without --fast-reloads still verifies every pass. Omit --pool-only
for full same-binary control comparison with the same verification
schedule. Fast observations/qualification are reported separately
and never set the all-readback "qualified" flag. The report includes
storage, verification, context, inference, release and allocation
timing, configured/effective queue settings and warm medians.

No new runtime integrity policy is imposed: ordinary engine fast mode
already has optional readback disabled unless explicitly requested.
This update changes the packed loader's IO defaults and exposes
same-process fast-reload measurements. It does not persist a model
server across Roots model switches or implement runtime weight
eviction. The actual pool is still explicitly activated via its API.
A faster warm reload is a target, not a new hardware measurement.


### Parsed GGUF directory and tokenizer cache (exclusive residency session)

The physical fast-reload report on R: recorded 1,160.344 ms median
native model load, 870.350 ms median storage, 0.023 ms allocation,
zero GPU readback and 1,295.802 ms through eight generated tokens.
All three warm passes transferred every admitted byte and reused all
four buffers. The remaining approximately 290 ms is measured residual
time, not yet attributed to a particular CPU subsystem. The test used
one model path and skipped the separate no-pool control.

The new cache only operates on the explicit pool lifecycle thread.
It stores at most two parsed single-file GGUF entries with at most
32 MiB raw header per entry (64 MiB total raw prefixes), plus parsed
metadata and audited SPM/BPE tokenizer state. Token count is capped at
524,288 and BPE merges at 1,048,576 for tokenizer retention. The raw
header cap is not a cap on total heap use; parsed tables and token
strings incur additional RAM. No disk sidecar is created.

On admission, reopen the actual loader file object with a read share
mode that denies writing/deletion; keep the guard through that load.
Require a local volume identity, matching file identity and size, and
compare every byte of the cached GGUF metadata prefix. No timestamp-only
hit or filename-only identity. A changed prefix invalidates the entry.
If a guard cannot be obtained or metadata exceeds limits, use the
ordinary path. Shards, unsupported tokenizer families, explicit metadata
overrides and tensor-placement overrides are not tokenizer cache hits.
Each reuse creates a fresh GGML metadata context from the validated
GGUF tensor directory; tensor bounds, sector packing and all GPU
weight reads still run. The cache stores no model weights, file handles
between loads, tensor addresses, context, KV or active inference state.
Vocabulary retirement transfers the audited value fields, not the
impl object containing the original owner's reference. Cache lifetime
ends with the pool. Disable with WDS_NVME_METADATA_CACHE=0.

Separate phase logs now measure GGUF parsing, model/device selection,
hyperparameters, vocabulary, model info and tensor loading. Compare
cache on/off while keeping both allocation pools enabled:

    .\build-poetic-quest.cmd -ResidencyCheck
    python .\tests\vulkan-residency-check.py --engine <residency-exe> --model <gguf> --device Vulkan0 --pool-mib 4096 --pool-only --fast-reloads --compare-metadata-cache

A successful comparison requires real directory AND tokenizer cache
hits on repeated model paths, no hits in the disabled control, identical
weight routes, queue settings, pool capacity reuse, first-load byte
verification and repeat greedy tokens. Optional --other-model tests
two compatible single-file models. --no-metadata-cache permits a
separate disabled run. Report includes warm medians for total, storage,
residual initialization, GGUF and vocabulary phases. Physical speedup,
different-model correctness and cache invalidation still require testing
on the real engine; synthetic parser checks alone do not establish them.

The upstream server already has a main-thread idle sleep/wake lifecycle.
That is a useful integration point, but its sleep currently releases
VRAM; retaining the GPU pool indiscriminately would break that contract.
Do not enable it implicitly in Roots or Six Stars. A production lifecycle
needs an explicit idle-retention vs pressure-release distinction, an
acknowledged trim/end before Astro reports reclaimed memory, and safe
context/slot retirement before moving weights or vocabulary. External
servers remain outside Roots ownership. No new server wake API, automatic
model switching, concurrent CPU/GPU initialization, or live per-layer
weight eviction is claimed by this cache patch.


### Real server idle/wake pool and bounded retention

The latest physical metadata-cache run measured median 880.388 ms
model load (844.631 ms unbuffered IO, 35.757 ms remaining overhead),
4.812 GB/s useful bandwidth, 13.449 ms GGUF phase and 0.002 ms
vocabulary phase. Three warm reloads had directory and vocabulary
hits, all four GPU buffers reused and matching greedy tokens.
The separate cache-disabled control exited with code 1 before a
completed pass; that A/B is not qualified. The report tool now
includes a failed child's exit code, hex code and final log lines.
A later report can diagnose the control without guessing at its cause.

The real pinned llama-server instance now has an explicit native
pool owner, on the same main thread that owns stock sleep/wake.
It is disabled unless WDS_NVME_SERVER_POOL_MIB is set to a positive
budget. WDS_NVME_SERVER_WARM_SECONDS=0 (default) trims the idle GPU
pool immediately upon sleep while retaining CPU metadata. A positive
value (1..3600) retains at most the configured GGML byte budget for
that many seconds after idle park. A single deadline on the existing
queue condition variable trims the idle pool, with no new polling
thread or HTTP control endpoint. A wake before expiration may reuse
idle allocations; a wake after expiration must allocate again. In
both cases weights are still read from the original NVMe file.
The pool never loans a live weight allocation or preserves old KV.
Admission checks explicit single Vulkan device, fixed fit-off,
mapped mode, local decoder-only single-file GGUF, no projector,
speculative model, LoRA, KV overrides or tensor placement overrides,
no saved slot path, RAM prompt cache or Roots sparse-KV modes, and
positive idle sleep timeout. Default parsed sentinel arrays are allowed.
The original read-only model is guarded for the server lifetime and
its path pinned to the resolved volume-GUID path, so stock cached
chat templates cannot accidentally refer to a changed model on wake.
This may change the model_path in /props; the configured alias is
unchanged. Model-file replacement requires stopping this owner.
Managed router children and embedded CLI are excluded.

Before recycling, the server checks there are no processing or
deferred slots, synchronizes its context and destroys old slot
samplers/batch and context before model destruction. An active
realtime slot prevents idle park. On normal instance shutdown,
destroy server/context first, trim/end the pool, then call backend
shutdown. Logs distinguish begin, parked, woke, idle_trimmed,
idle_expired and shutdown_trimmed; retained_bytes is actual idle
GGML buffer capacity, not proof of physical WDDM free VRAM.

    .\build-poetic-quest.cmd -ResidencyCheck
    python .\tests\vulkan-server-residency-check.py --engine <llama-server.exe> --model <absolute.gguf> --device Vulkan0 --pool-mib 4096 --idle-seconds 2 --warm-seconds 8

The acceptance starts one authenticated loopback server, generates
tokens, waits for native park, wakes within its warm lease, then
parks and waits for expiry before waking again. Require real pool
hits before expiry, zero retained capacity after trim, new allocations
on the cold wake, CPU metadata hits on both wakes, complete unbuffered
GPU verification and matching greedy tokens. --fast measures the same
cycle without readback and sets a separate observed flag only. It
stops only its owned server. Hardware testing remains necessary.

The Roots Astro controller's existing hard unload/revocation still
stops the owned process. No controller may report an unloaded model
merely because the server is sleeping. Roots exact native Lotus
processes currently explicitly disable sleep to preserve their slot
checkpoint contract, so this change does not silently enable sleep
or retain allocations in them. The standalone server integration
is an actual native lifecycle, not automatic Six Stars adoption.
The external Six Stars controller must opt in and report park vs
release correctly before using warm retention in production.


### Configurable in-flight experiment (64/128/256 MiB)

The standalone server acceptance passed physically: four weight buffers
reused on warm wake, zero idle capacity after expiry, four new allocations
on the next wake, metadata/tokenizer hits on both wakes, exact weight
readback and identical tokens on all three loads. Warm storage transfer
803.432 ms / 4,064,368,808 bytes = 5.06 decimal GB/s. This verified
wake's 5,438 ms completion request includes other phases and is not a
fast-mode wake measurement. No physical peer DMA or independently
measured WDDM release is established.

The model reader now accepts WDS_NVME_INFLIGHT_MIB=64..256, default 64.
The request-size ceiling remains 16 MiB and the queue ceiling remains
32; effective depth is min(requested depth, budget/chunk, number of
requests). No separate staging buffer is allocated. Invalid environment
values fall back to 64 MiB, and explicit invalid native settings fail
before issuing I/O. Actual outstanding bytes are tracked, and cancellation,
EOF and fallback behavior are unchanged. The standalone ordinary probe
keeps its historical settings; private-sector comparisons explicitly
match the selected budget.

    python .\tests\vulkan-stream-tune.py --engine <llama-server.exe> --model <gguf> --device Vulkan0 --inflight-sweep --repeats 3

This compares 16 MiB/QD4/64 MiB, QD8/128 MiB and QD16/256 MiB, on the
same engine. Every candidate requires full byte readback and matching
tokens before shuffled fast timings. Reports include configured budget,
effective depth, upper bound and observed peak pending bytes; a silently
clamped queue does not qualify. Custom configurations use
--config 16384:8:128 (KiB:depth:budget-MiB). No automatic default change.
Pool and server acceptance also check the explicitly chosen budget.
Server reports now include readback timing and queue records.
To measure normal fast wake, add --fast to the server acceptance.
Larger outstanding transfers may increase pinned/mapped I/O pressure
or driver latency; validate on the real hardware before deployment.


### Fixed 256 MiB request-size sweep

On the R: Gemma E4B run, all three 16 MiB request profiles passed
full GPU byte verification, zero fallback, 100% admitted unbuffered
coverage and mapped-baseline token parity. With three shuffled fast
samples per configuration, median storage was 834.818 ms (64 MiB/QD4),
828.089 ms (128 MiB/QD8), and 797.898 ms (256 MiB/QD16).
The latter measured 5.093845 GB/s median, 5.122323 GB/s peak,
245 requests and an actual 256 MiB peak outstanding. Median fresh
server readiness was 1703 ms vs the single mapped baseline 3156 ms.
These are machine-specific observations, not a universal default.

The main model reader now permits explicit requests up to 64 MiB.
The 256 MiB outstanding ceiling, 32-slot limit, alignment validation,
destination interval bounds, byte accounting, EOF and drain behavior
are unchanged. Packed defaults remain 8 MiB/QD8/64 MiB; the standalone
historical probe's command line and environment request cap remain
16 MiB. Private-sector comparisons can use the same explicitly chosen
model request size. No extra staging buffer is introduced.

    .\build-poetic-quest.cmd -ResidencyCheck
    python .\tests\vulkan-stream-tune.py --engine <llama-server.exe> --model <gguf> --device Vulkan0 --request-size-sweep --repeats 3

The fixed-budget sweep uses 8 MiB/QD32, 16 MiB/QD16, 32 MiB/QD8 and
64 MiB/QD4, all 256 MiB. The reference is remeasured in this run,
not taken from an old log. The test checks actual effective chunk,
depth and pending-byte telemetry, full verification, identical tokens
and fast coverage. Reports include verification timing, inference
timing returned by the server and per-profile differences against
16 MiB/QD16. Synthetic checks reject out-of-range sizes, silently
clamped queues, fallback and mismatching tokens. Ordinary-file tests
exercise all four profiles, exact byte equality, guards and large-read
EOF recovery; actual storage-stack/GPU behavior still needs testing.
If a large request is rejected by Windows or the driver, it is not
eligible to win. The benchmark never writes a new settings profile.

For a subsequent warm native model reload, select the winning profile
explicitly with WDS_NVME_CHUNK_KIB, WDS_NVME_QUEUE_DEPTH and
WDS_NVME_INFLIGHT_MIB, then run the residency checker with
--pool-only --fast-reloads. Do not compare fresh server ready times
directly to warm native load_ms. The previously measured ~35.8 ms
non-storage overhead and the new 797.898 ms transfer imply a
projected ~834 ms warm native load, not a measured combined result.
Recent inference was ~7.4 tokens/s on both the conventional and NVMe
paths; no causal link to the expanded queue has been established.
Investigate that separately with matched hardware utilization, clocks,
device placement and idle conditions.

### Qualified RAM-staged request sweep and next copy experiment

RTX 5080 / R: Gemma E4B Q6_K: after removing direct ReadFile into VRAM,
all four request profiles verified every admitted weight byte and all 12
fast runs matched baseline greedy tokens. Median storage at 8/16/32/64 MiB
was 850.303/809.320/794.843/786.395 ms; median readiness was
1641/1625/1594/1579 ms, vs one mapped baseline of 2734 ms. The 64 MiB/QD4
profile issued 63 reads, reached 5.168 GB/s and used 256 MiB staging.
This is hardware-specific; default queue settings remain unchanged.

Select the measured profile explicitly: WDS_NVME_CHUNK_KIB=65536,
WDS_NVME_QUEUE_DEPTH=4, WDS_NVME_INFLIGHT_MIB=256. Existing CPU copy
work is about 490 ms, overlapped with reads, not an additive overhead.
Optional WDS_NVME_STREAMING_COPY=1 uses x64 SSE2 non-temporal stores
for complete 64-byte destination lines on copies >=256 KiB, with
ordinary memcpy for edges and small copies, and a store fence before
return. It does not bypass the RAM ring or change file I/O semantics.
Default remains memcpy pending hardware A/B. Compare via:

    python .\\tests\\vulkan-stream-tune.py --engine <llama-server.exe> --model <gguf> --device Vulkan0 --copy-sweep --repeats 3

Both variants use the same request profile and mapped control; full
byte verification precedes randomized fast timing and token parity.
The report requires actual streaming-store bytes for that variant and
zero for the control; no automatic promotion. Requalify warm native
reload and real server park/wake using the selected environment.

## Verified-only GPU publication integration (experimental v1)

Opt in with WDS_NVME_GPU_PUBLICATION=1 and WDS_LLAMA_VULKAN_BAR_VERIFY=1
alongside the existing WDS_LLAMA_VULKAN_BAR=1 gate. Only standalone,
exclusive model loading is supported; do not enable on a live shared
compute device. This initial adapter uses the engine's existing device
and queue handles and existing sector-allocated weight buffers, with no
duplicate model arena. Only allocations requested by the sector allocator
use concurrent sharing across compute and transfer families. The GPU
route uses the qualified mapped system-RAM rolling scheduler, defaults
64 MiB / QD4 / 256 MiB, and submits through GGML's queue handle wrapper.
A binary semaphore transfer-to-compute handoff completes before the
loader publishes progress or performs verification. CPU route remains
for unsupported layout, short EOF sectors, older allocations and setup
failure. A failure during GPU ingress is fatal, not silently accepted.
Existing fast mode remains CPU-based; GPU fast mode is not yet enabled.
The staging context is currently per submitted batch, not a persistent
engine-wide ring. Physical peer DMA remains unqualified.

    python tests/directstorage-hardware-check.py --vulkan-bar --vulkan-gpu-publication --minimum-vulkan-mib 1024 --device Vulkan0 --engine "<rebuilt llama-server.exe>" --model "<GGUF>"

The test requires actual GPU publication bytes/submissions, existing full
admitted-tensor verification and greedy token parity against mapped
loading. It does not yet prove production concurrency, engine-wide
residency or safe inference overlap. GPU and CPU staging bytes are
accounted separately and must sum to physical file bytes.

## First engine hardware qualification and experimental fast mode

RTX 5080: 719 admitted tensors, 4,064,368,808 verified weight bytes,
4,064,387,072 GPU-published physical bytes, 3,200 CPU-staged EOF bytes,
62 GPU submissions, zero fallback and storage failures; two greedy
prompts matched mapped loading. GPU publication 1167.210 ms, total
storage 1356.788 ms, verification 1570.786 ms, ready 3562 ms versus
2672 ms ordinary mapped. A single verified run is not a speed benchmark.
The earlier peak_pending_bytes counter omitted GPU IO; v2 reports the
actual maximum outstanding read payload. The new per-batch detail logs
queue family/flags, staging setup, rolling time and semaphore handoff.

An explicit WDS_NVME_GPU_PUBLICATION_FAST=1 permits skipping readback
only when WDS_NVME_GPU_PUBLICATION=1 and WDS_LLAMA_VULKAN_BAR=1 are
also enabled. No default changes. Still exclusive standalone loading;
no engine-wide ring reuse or concurrent live inference guarantee.

    python tests/directstorage-hardware-check.py --vulkan-fast --vulkan-gpu-publication --minimum-vulkan-mib 1024 --minimum-unbuffered-fraction 1 --device Vulkan0 --engine <exe> --model <gguf>

The fast experiment requires GPU publication bytes, no weight fallback
or read failures, and token parity. It deliberately reports byte
qualification false. Rebuild both DLLs: the expanded private stats ABI
uses a v2 registry name, so mismatched builds cannot overwrite a v1
stats structure. No physical peer DMA claim.

## Fast engine smoke test and opt-in device-owned staging cache

Fast test on RTX 5080: 1.953 s server ready vs 2.688 s ordinary mapped
(27.3% lower latency), identical two greedy outputs, all 719 admitted
weights unbuffered, 4,064,387,072 GPU-published bytes and 3,200 CPU-staged
EOF bytes. No readback, so not a new byte qualification. Transfer family
1 (flags 0xc), compute family 2, rolling 1147.853 ms, setup 195.742 ms,
handoff 0.026 ms, full 256 MiB outstanding. Cache state uncontrolled.

Set WDS_NVME_GPU_PUBLICATION_CACHE=1 to retain one rolling staging ring
per existing logical Vulkan device across exclusive model loads. Default
off. The ring is reused only for identical chunk/depth/budget; changing
the configuration replaces it. The cache has no strong device reference;
it is destroyed before the Vulkan device, on fatal ingress errors, or by
the private explicit trim callback. It retains system RAM and Vulkan
resources, not model contents. The semaphore/fence handoff still occurs
per transfer. First-load setup is not eliminated. No live inference
concurrency or automatic server idle trim integration.

Build with -ResidencyCheck, then run:
    python tests/vulkan-residency-check.py --engine <roots-vulkan-residency-check.exe> --model <gguf> --device Vulkan0 --pool-mib 4096 --pool-only --gpu-publication-cache --fast-reloads

Requires actual GPU publication on every pass, first miss then cache hits,
existing weight pool reuse, byte qualification on first use, subsequent
greedy parity and explicit cache trim. This is a same-process smoke test,
not an isolated cache-on/cache-off performance comparison.

### Residency allocation-limit diagnostic

First cached residency run stopped before any ingress: requested
1,072,910,336-byte sector buffer and 1,072,912,480-byte ordinary fallback
both exceeded the backend's individual buffer limit. No cache hit/miss
or transfer was tested. Pinned upstream grouping was bounded by maximum
allocation size but not maximum buffer size. Clamp the grouping target
to both and log the effective limits and GGML_VK overrides at device
initialization and on size rejection. Move the cache member to the end
of the device struct to preserve previous member offsets. This is a
preventive layout change, not proof that an incremental-build mismatch
caused the failure. No hardware limits are raised or bypassed; an
individual tensor above the real limit still cannot be allocated.

## Warm GPU publication result and all-pass fast policy

RTX 5080 same-model four-pass pool test completed; first load verified
4,064,368,808 bytes; all three subsequent no-readback passes matched
tokens and reused four GPU buffers, the staging ring, GGUF metadata and
vocabulary. Explicit staging cache trim passed. Median warm load
714.255 ms, storage 676.751 ms (6.006 GB/s weight throughput), nonstorage
37.504 ms, allocation 0.029 ms, staging setup 0.020 ms, decode completion
886.974 ms. No weight-content reuse. This pool-only test did not include
a no-pool control; fast reloads were not independently byte verified.

Updated policy: --fast-reloads skips readback on ALL loads, including
the first and any distinct model. It still requires complete successful
storage accounting, repeated greedy parity, and requested cache hits.
Use the separate diagnostic mode without --fast-reloads only when
explicitly testing byte equality. The native capability probe now
requires fast_initial_load=1 to prevent running an old executable.

The existing real server lifecycle test can also exercise GPU staging:
    python tests/vulkan-server-residency-check.py --engine <llama-server.exe> --model <gguf> --device Vulkan0 --pool-mib 4096 --gpu-publication-cache --fast

All three server loads skip readback in this mode. The device-owned
256 MiB RAM staging ring is expected to survive weight pool expiry;
this test does not implement automatic staging expiry or live inference
paging. No physical peer DMA claim.

## Startup prewarm using existing GGUF allocation profile (opt-in)

All-pass fast run: first model load 2016.098 ms, warm median 702.725 ms,
peak admitted weight throughput 6.133 GB/s, all four passes completed with
no readback, identical greedy output and actual ring/pool reuse. The
first transfer had 264.816 ms ring setup and 1380.428 ms rolling ingress;
preparation is intended to move some first-use cost ahead of the request.

The new explicit WDS_NVME_PREWARM_BUFFER_BYTES CSV lists exact reusable
weight allocation capacities (decimal bytes), not a new model format.
A startup pool owner reserves those buffers within its existing budget,
creates the same mapped staging ring, and publishes synthetic zeroes via
the actual transfer queue into the entire unused capacity. No model file
read, no readback, no verification, no duplicate destination arena. The
normal loader must overwrite all admitted weight data and still validates
file identity and transfer completion. No live model memory is touched.
The preparation cost, synthetic bytes and transfer submissions are logged
separately. The same-process test excludes prewarm from its first timed
model load; server initial readiness includes preparation. The profile
must match the actual layout, is not automatically inferred, and can
consume up to the configured pool budget before any model is requested.

For the tested RTX 5080 / Gemma E4B profile (four actual returned buffers):
    python tests/vulkan-residency-check.py --engine <roots-vulkan-residency-check.exe> --model <gguf> --device Vulkan0 --pool-mib 4096 --pool-only --gpu-publication-cache --fast-reloads --prewarm-buffer-bytes 1072910336,1068797952,1068793856,853889024

Server owner supports the same environment profile on eligible standalone
startup with the existing residency pool and fast GPU cache enabled.
The server lifecycle test accepts --prewarm-buffer-bytes with --fast
and --gpu-publication-cache. No live Roots/Astro service integration yet;
no guarantee of physical residency or cold-load throughput improvement.

### Optional device-local prewarm

WDS_NVME_PREWARM_MODE=fill uses vkCmdFillBuffer on the actual unused
weight buffers, followed by a small host-to-device copy (up to 64 KiB
per staging slot). All staging RAM is still touched, and the same
transfer queue and compute visibility handoff are retained. The existing
copy mode remains the default and control. No readback or model-file
read is performed by either prewarm. With QD4 the sample copies total
256 KiB rather than copying the entire synthetic 4 GB over PCIe.
The reported filled_bytes/host_copy_bytes are logical command payloads,
not physical PCIe counters. Fill may not reproduce all driver/NVMe
first-use costs; benchmark both modes with the same profile. Neither
mode changes the GGUF or qualifies physical peer DMA.
