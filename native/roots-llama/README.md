# Roots llama adapter (experimental stock-compatible package)

The first small CLI uses the public GGUF reader and llama user-tensor
callbacks in pinned b11960 (8642541b255bfb5dc39cd351a178be09013a55d6).
RootsMap is the byte source, not a llama-specific file format. Its
seekable reader is in ../memory-fabric/rootsmap-reader.h and has no
llama or accelerator dependency. The original GGUF need not be present
when running from a complete immutable ROOTS_STRIPE_1 generation.

Stock llama still owns model placement, allocations, quantized kernels,
activation and KV state. The CUDA backend executes natively without
Vulkan, but may link the CUDA runtime and other upstream CUDA libraries.
This is distinct from the driver-only synthetic memory fabric.
The wrapper does not yet attach GGML allocations to the persistent
Roots native address owner, implement asynchronous batched model loading,
or migrate weights during decode. It uses bounded 1 MiB metadata and
8 MiB tensor staging, synchronous GGML tensor writes, a single resident
model/context and cleared decoder memory between independent requests.
Metadata paging may read a small amount past the metadata boundary.

## Build against a separate clean upstream checkout

    git clone --branch b11960 --depth 1 https://github.com/ggml-org/llama.cpp.git U:\llama-roots-stock
    cmake -S native/roots-llama -B build/roots-llama -DROOTS_LLAMA_SOURCE=U:/llama-roots-stock -DROOTS_LLAMA_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
    cmake --build build/roots-llama --config Release --target roots-llama

Use the RTX 5080 architecture value above only on compatible Blackwell
hardware. For a CPU-only compatibility build use a separate build folder,
-DROOTS_LLAMA_CUDA=OFF, and --device CPU. No changes to the existing
qualified Vulkan engine or model profiles. The initial package is a
build target, not an installer or published binary distribution.

## Qualify

    $rootsLlama = ".\build\roots-llama\Release\roots-llama.exe"
    & $rootsLlama inspect --map $tunedMap
    & $rootsLlama verify --map $tunedMap --model $model --device CUDA0 --gpu-layers 31 --context 2048 --threads 20 --threads-batch 24 --prompt "Write a short C++ hello world." --tokens 32 --repeat 3
    & $rootsLlama run --map $tunedMap --device CUDA0 --gpu-layers 31 --context 2048 --threads 20 --threads-batch 24 --prompt "Write a short C++ hello world." --tokens 32 --repeat 3

Prefer a small decoder-only GGUF for initial testing, with a map from
that exact model and an appropriate layer count. Verify loads the stock
original and mapped model sequentially (not simultaneously) and compares
greedy token IDs for the raw prompt. No chat template, server, sampler
configuration, profile tuner or network source in v1. Repeated requests
retain the actual llama model; their KV metadata is cleared before each
request. Report model load, context setup, per-request first token and
elapsed time separately. Zero RootsMap reads after load is a measured
wrapper counter, not proof of zero all-system memory traffic.

## Compatibility and safety boundaries

The upstream user loader is intended for user-initialized tensors. It
can synthesize optional tensors or request reshaped layouts differently
from the ordinary file loader. The wrapper rejects absent, noncontiguous,
shape/type/size-mismatched and split tensors rather than inventing data.
Some architectures may therefore fail or hit upstream assertions before
the callback, and Devstral/DeepSeek compatibility is not yet established.
Use verify before promoting a model. No silent fallback to another GPU
or model. The pinned C++ source catches tensor callback exceptions; the
wrapper is statically linked to avoid crossing foreign ABI boundaries.
RootsMap geometry and shard lengths are validated and Windows shard
handles deny writes/deletes while open; trusted source identity is not
a cryptographic content check. On other platforms callers must enforce
immutable generations. Do not load untrusted manifests.

Next: negotiate a general batched tensor-source interface upstream, use
the existing address/native memory provider for device destinations and
completion-backed ranges, integrate the per-model profile tuner, and
qualify real tensor/KV execution before replacing the fast loader.

## Full-model interleaved session baseline

The `interleave` command runs two complete decoder-only models, each
with an independent model/context/sampler and persistent KV between
scheduled token slices. Each model is first executed in isolation at the
same placement to establish an exact greedy token reference, then both
are loaded once and interleaved. Each round resets both contexts for a
new independent prompt; within a round, switching never clears KV or
recreates either context. Outputs must match both isolated references.
For example:

    roots-llama interleave --model A.gguf --model-b B.gguf --device CUDA0 --gpu-layers 8 --gpu-layers-b 8 --context 1024 --tokens 32 --slice 4 --repeat 2 --threads 20 --threads-batch 24 --prompt "Write a short C++ hello world."

Use explicit layer counts sized to available VRAM, including both KV
caches and scratch. CPU-only placement is also supported. Both models
must fit in combined available host/device memory. The optional --map
and --map-b use the existing strict mapped source; stock file loading
is recommended for the first test because mapped Devstral compatibility
has not been established. Active first-token and decode timing excludes
time spent running the other model; round wall time includes both
prefills and all token slices. Stock sources do not report actual disk
read counts; model_reloads=0 means no explicit model reload calls.
This baseline retains real KV state but does not use the native fabric's
fixed GPU slots, asynchronous promotion, or dynamic weight placement.

## Live weight dependency capture

Add `--trace new-file.tsv` to interleave, optionally with `--quiet 1` to
suppress debug/info logs while retaining warnings/errors. Isolated token
references are computed without instrumentation; interleaved sessions
must still match exactly. The pinned public GGML scheduler callback
records each evaluated node in split order and the first use of each
observed weight backing tensor per decode (including prefill). TSV weight
rows contain model, round, phase, decode index, node ordinal, consumer
op, tensor name, format, backend buffer and logical byte extent. Decode
summary rows contain node count and host/non-host observed weight bytes.
No payloads or raw addresses are exported. Temporary backend copies not
marked as WEIGHTS may be missed; these are observed dependencies, not an
exhaustive tensor catalog or measurements of PCIe transfers. Logical byte
counts can include tied/duplicated allocations. The trace path must be
new, and trusted local source files must remain immutable. The callback
causes stock GGML to synchronize backend splits even though it requests
no tensor contents, so traced timings are not comparable to normal runs.
Dynamic placement and the native execution path are not enabled by trace.

## Offline live trace placement analysis

    python native/roots-llama/plan-live-placement.py --self-test
    python native/roots-llama/plan-live-placement.py live-weight-trace.tsv --budget-mib 1024 2048 4096 6144 8192 12288 --copy-gbps 25.43 --output live-placement.json

The analyzer checks TSV structure, decode summary byte totals and node
ordering. It reports each model's observed host/non-host weight catalog,
then greedily selects unambiguous non-host weight descriptions by observed
reuse frequency under a permanent weight budget. Repeated indistinguishable
descriptions and unnamed tensors cannot be pinned by this plan. It estimates
streaming bytes assuming one transfer per observed unpinned instance per
decode, and copy-only time at an explicit bandwidth. Host weights are not
assumed to be GPU eligible. Output is a new advisory JSON file, not a live
allocation manifest. Budget excludes KV, scratch, streaming buffers and
other GPU overhead. First-use traces do not establish safe release times;
full dependency/lifetime validation and a backend integration are required
before enabling actual migration. No model execution or weight changes.

## Live host FFN copy experiment (dense Gemma 4 only)

Set `GGML_OP_OFFLOAD_MIN_BATCH=1` before process initialization and run
interleave with `--stream-layer-b 0` and stock Gemma E4B as model B.
This moves the selected layer's gate/up/down weights to the CUDA host
buffer type through upstream tensor buffer overrides. Isolated references
retain normal placement; interleaved B installs a narrow copy callback
using the pinned internal context scheduler getter. It submits uploads on
GGML's own CUDA compute stream after the scheduler's destination reuse
wait. Ordinary copies fall back to the stock generic path; this mode is
restricted to dense Gemma 4 because installing a callback replaces the
stock expert-copy optimization. Each selected tensor must actually pass
through the callback, and greedy output must match the reference. No
callback means a failed qualification, not a silent success. Submission
bytes are not device-event transfer timings. Existing interleave and trace
behavior remain unchanged when the option is omitted.

This is live explicit host placement with scheduler-owned temporary GPU
destinations, NOT a shared native Fabric allocation, permanent pin-plan
application, asynchronous prefetch across splits, or GPU pointer rebinding.
The experiment may be slower than permanent residency. It establishes a
safe consumer boundary before attempting the latter changes.

### Bounded persistent GPU weight-copy cache

Add `--stream-cache-b-mib 64` to the dense Gemma FFN experiment.
Each of the three immutable host tensors may receive a separate persistent
GPU copy, admitted on first use subject to the actual GGML allocation size
and the explicit cache budget. The first fill is synchronous; subsequent
scheduler requests copy device-to-device into the scheduler-owned temporary
destination, using the same backend stream and existing destination reuse
wait. An oversized tensor bypasses the cache. There is no replacement or
aliasing of scheduler scratch, and no claim that D2D traffic is eliminated.
The cache remains across decode calls, model slices and prompt rounds.
The context synchronizes and is destroyed before cached buffers are freed.
Admission failure or a changed immutable source identity fails qualification.
The per-round counters separate H2D, D2D, first fills, hits and bypasses;
all callbacks and token parity must still pass. Use 0 (default) for the
original direct H2D control, 32 for partial admission, and 64 for the tested
layer's approximately 61.52 MiB logical bytes plus any allocation padding.
These are GGML-owned persistent allocations, not shared native Fabric slots.

### Experimental direct resident weight binding

Add `--stream-direct-b 1` with `--stream-layer-b 0 --stream-cache-b-mib 64`.
The three selected dense Gemma weights are initially loaded into the host
buffer, then admitted into immutable GPU cache allocations before the
context exists. After all three allocations/layouts validate, the pinned
model's original tensor metadata points at those GPU allocations. Both
original host storage and cache storage remain owned by their respective
owners; no graph address changes while a context lives. A guard restores
original bindings after context destruction and before model destruction,
including constructor failure. No partial direct admission is allowed.
The per-decode check verifies unchanged bindings and the round requires
zero selected-weight copy callbacks and exact greedy parity. Use the
optional new TSV trace to independently inspect observed GPU weight
consumers. The setup upload is reported separately from callback bytes;
these counters do not measure all device traffic. Direct binding uses
pinned internal GGML metadata and is experimental, not a public ABI.
No runtime eviction or rebinding is supported in this mode. The original
streaming and D2D cache controls remain unchanged.

### Experimental physical backing retirement (CUDA VMM)

Configure with `-DROOTS_LLAMA_VMM=ON` using the existing pinned clean
upstream checkout. A generated CUDA translation unit gives the stock
buffer class a separate virtual-memory ownership mode, preserving its
existing buffer interface and type. Physical allocation is rounded to
CUDA granularity and charged to the explicit cache budget. Add
`--stream-park-b 1` to direct binding, using e.g. a 96 MiB budget to allow
for allocation granularity. After synchronized prefill and each token
slice, selected weights release physical backing with cuMemUnmap (the
allocation handle is released after mapping). Virtual addresses remain
reserved. Before the next slice, map new physical backing at the same
addresses, initialize padding and upload original immutable host weights.
All GPU streams are conservatively synchronized before unmapping;
transfers are synchronous and no overlapping promotion is claimed.
Measured prefill/decode active times include parking and resumption.
Greedy parity, stable bindings, zero selected callback copies and exact
park/restore byte accounting are mandatory. The new live_vmm counters
separately report remapping uploads; live_direct callback counters do
not include those transfers. This is forced single-model parking, not a
shared cross-model eviction policy. Driver memory accounting can differ
from the mapped physical backing size. The original CUDA build remains
the default and the pinned checkout is unchanged.

### Shared selected-weight residency budget

With the VMM-enabled build, run two stock dense Gemma sessions (the same
GGUF may be used twice, with independent model allocations and KV caches).
Use `--stream-layer-a 0 --stream-layer-b 1 --shared-vmm-mib 96`.
Omit individual stream cache, direct and park flags; shared mode selects
stable VMM bindings for both sessions. The cap applies ONLY to their six
selected FFN weight tensors, not other model weights, KV or scratch.
Each session must fit individually. A conservative initial park of A
precedes construction of B so their selected physical allocations never
exceed the cap during setup. That park is outside the timed rounds.
Before every prefill/token slice, retain an already resident working set,
or evict the other retired working set only if the new mapping would exceed
the cap. No forced parking at slice completion. Counters are reset for
both sessions before admission, not during their individual prefills.
Test 96 MiB (pressure) and 160 MiB (both fit, assuming two 66 MiB charges).
The latter should need only one restoration in the first round, then zero
restorations/evictions in warm rounds. Both controls require greedy token
parity and actual mapped backing accounting. Admission time is reported
separately and included in round wall time, not active generation time.
The scheduler is synchronous, two-session and FFN-granular, not whole-model
or global GPU capacity management. No upstream rebuild is needed beyond
the already enabled VMM backend.

### Capacity-checked asynchronous initial lookahead

Add `--shared-prefetch 1` to either shared VMM budget control. If one
session is parked and the full charge fits alongside the resident
session, a worker attaches to the current CUDA context and restores
the missing weights while the resident session performs prefill.
This deliberately reverses the two independent prefills in that case,
then joins the worker before inspecting or executing the restored
session. Existing token slice order is unchanged. The worker is joined
even on unwinding (std::async future lifetime); no concurrent access to
the restored session occurs before joining. The cap is checked before
submission and again before consumption. A 96 MiB cap blocks prefetch
because two 66 MiB sets cannot coexist. The 160 MiB cap should permit
one asynchronous restore in round one, with no further restores once
warm. The scheduler does not attempt to overlap an eviction with an
active consumer. The worker uses the existing synchronous per-thread
CUDA uploads, not a new DMA engine. Reported host_overlap_ms is the
intersection of worker and prefill wall-clock intervals, not measured
GPU DMA/kernel concurrency. Compare round wall times; prefill order
and driver contention can influence them. No generated CUDA source
changes are required.

### Tensor-granular lookahead under pressure

Add `--shared-partial 1` to a shared VMM run. For a generation slice,
when the other unfinished session is entirely parked and its complete
working set cannot coexist, reserve as many individual tensor mappings
as fit in the unused capacity (strictly less than the full set). A worker
restores those immutable tensors while the active session executes.
After join, count the actual physical backing, mark the next session
partially restored, then admit it on its next slice: retire the former
active set and upload only the missing tensors. No consumer may execute
against a partially mapped set. The worker is joined before inspection,
eviction or consumption; each prefetched partial set must be consumed
by round end. The existing full-set prefill lookahead is independent.
A 96 MiB budget with two 66 MiB sets permits one 22 MiB mapping during
each eligible slice, leaving 8 MiB unused. Prefill admissions are unchanged.
For two 32-token sessions with four-token slices, expect 15 partial
prefetches per round, each 21,504,000 logical upload bytes, and peak
88 MiB selected physical backing. The total bytes restored do not change;
the intent is to move some off the serial admission path. Use 80 MiB
as a no-room control (14 MiB spare); 160 MiB is the both-fit control.
Host overlap is not GPU-event overlap; no performance gain is assumed.
No change to the generated CUDA source.

### Tensor retention instead of full-set eviction

Use `--shared-retain 1` instead of the two prefetch flags. At admission
the scheduler keeps the subset of the retired model's three physical
tensor mappings maximizing logical bytes retained within the remaining
budget. It only restores missing tensors. This is a separate synchronous
control, deliberately incompatible with both prefetch options, and leaves
virtual addresses and independent KV state unchanged. A partially backed
model is parked and cannot execute until fully restored. The scheduler
checks actual aligned backing, logical byte conservation, and exact greedy
parity. Reports distinguish full working-set hits from partial reuse and
count H2D bytes avoided against an all-or-nothing restore for the same
misses. With two 66 MiB sets, warm rounds at 96 MiB retain one tensor
(33.33% fewer restoration bytes); 128 MiB retains two (66.67% fewer).
80 MiB is the no-retention control and 160 MiB is the all-resident control.
No CUDA translation-unit changes.

### Combined retention and lookahead

The prior mutually exclusive controls can now be combined with
`--shared-retain 1 --shared-partial 1 --shared-prefetch 1`. Retention
has priority: prefetch is permitted only into the remaining physical
capacity, and a retained tensor is never uploaded again. Restoration
accounting separates actual retained reuse from prefetched uploads.
For a controlled hybrid test at 128 MiB, use `--retain-limit-mib 22`
to retain one tensor and leave room to prefetch another. Without the
limit, the best retention subset is used and no partial prefetch may
fit; that is expected. The explicit limit is a benchmark control, not
an automatically optimal policy. Full-set prefetch remains available
when both sets fit. All original modes remain supported.

### Live layer and model-wide projection paging

Configure with `-DROOTS_LLAMA_VMM=ON -DROOTS_LLAMA_LIVE_GRAPH=ON`.
This builds a private generated replacement of the pinned GGML scheduler
translation unit, leaving the upstream checkout untouched. It introduces
a thread-local hook for selected graph windows; ordinary scheduling is
unchanged when the hook is absent.

Use stock dense Gemma4 as model B with all layers offloaded and
`--page-b ffn --page-first-b 0 --page-count-b 2 --page-budget-b-mib 96`.
The selected FFN weight matrices are initially host-resident. Each gets
an independent immutable virtual GPU reservation, initialized one at
a time and physically parked before context creation. A graph preflight
rejects selected weight writes, views, cross-backend copies and consumers
other than the original direct dense matrix multiply. At execution the
scheduler forms maximal contiguous graph windows whose required selected
weights fit the cap. Missing weights are restored, nonrequired least
recently used pages are evicted, and the window retires before its next
mapping change. No model reload or context recreation.

For model-wide eligible projection paging use `--page-b model` with
e.g. `--page-budget-b-mib 1024`. This manages matching dense block
attention and FFN projection matrices across all layers; tied embeddings,
normalization, unsupported tensor names, KV, scratch and other allocations
remain outside the cap. It is NOT a global GPU allocation limit or a
complete whole-model paging implementation. Both modes are synchronous,
single-device and conservative. Selected source aliases and unsupported
graph consumers fail closed. Trace is excluded in this experiment because
the window hook replaces the original evaluation callback path.
Each round checks physical backing, logical conservation, actual observed
tensor coverage and token parity. No native fused dispatch in this commit.

### Native grouped FFN projection dispatch inside llama

With the live graph build, use `--native-pair-b 1` on stock dense
Gemma B. With no page option, this creates native-only graph windows;
it can also be combined with `--page-b ffn` or `model`. Adjacent
single-token gate/up MUL_MAT nodes with a common contiguous FP32
activation, compatible Q4_K/Q6_K packed matrices, separate validated
GPU output ranges and no dependency/alias hazards are lowered through
the existing GGML-to-native ISA bridge. The existing grouped native
PTX kernel executes both projections in one launch (paired Q6
decoder where applicable), using actual GGML-owned buffers and a
persistent module/stream. No payload copies, new weight ownership, or
pointer caching. The stream retires before returning to the scheduler;
unsupported windows remain stock GGML. A launch failure never replays
a possibly partial write. The run requires at least one actual native
pair each round and the same greedy tokens as the isolated reference.
Native FP32 activation math differs from stock quantized activation
math, so parity is a qualification gate, not a universal guarantee.
No activation epilogue or full FFN fusion is claimed; this is the
first real two-projection native fusion inside llama. Use the trusted
local ROOTS_TENSOR_AOT_DIR if available; otherwise PTX JIT is used.

### Complete stock-GPU-weight catalog paging (experimental)

Use `--page-b weights` with an explicit physical page budget.
The isolated model B reference collects every actual non-host weight
tensor name from the stock GPU model placement. The managed session
overrides those exact names to immutable host storage and reserves
stable VMM addresses for the full resolved catalog. CPU-resident
weights retain their original placement; no GPU weight may silently
remain outside the managed catalog. Exact shared tensor metadata
aliases are deduplicated, other overlapping storage or unsupported
layouts are rejected. In addition to dense matmul, a limited whitelist
of immutable read-only consumers and metadata-only views is checked
against each backing extent. Cross-backend weight copies and weight
writes fail before graph execution. This is a model-wide GPU-weight
residency experiment, not paging of KV, scratch, or GPU contexts.
The isolated stock reference must fit its chosen offload placement;
a partially offloaded reference is allowed in this mode and manages
only its original GPU weights. For initial qualification use Gemma
and a generous budget, then reduce it. Report exact catalog coverage,
physical charge and token parity; unsupported models may fail closed.

### Dependency-aware eviction control

Use `--page-policy-b next-use` with `--page-b weights`, `model`, or
`ffn`. LRU remains the default. Existing graph preflight records every
selected weight's ordered use positions across scheduler splits. Each
execution window validates its actual dependency set against that plan.
When admitting a window, never evict required pages; prefer evicting
pages whose next consumer is farthest away. If no further consumer is
present in the current graph, estimate the distance using the same graph
cyclically, prioritizing pages not observed at all for eviction. This is
not an optimal variable-size cache algorithm or a guarantee about the
next decode's graph. Aligned charge breaks equal-distance ties, then
LRU. Reports check complete consumption of the preflight plan and
next-use eviction counts. Compare the same prompt, token count and
budget with LRU. No CUDA or generated scheduler source changes.

### Live paging performance controls

Reconfigure/build the existing VMM/live graph adapter once. The CUDA
extension now supports a catalog-owned exact-size physical handle pool
and a borrowed GGML compute-stream accessor. These require rebuilding
the generated CUDA translation unit and generated scheduler, not changes
to the individual quantization kernels.

* `--page-pool-b 1`: keep unmapped physical handles in a bounded
  catalog-local pool. Reuse only matching aligned sizes in the same CUDA
  context. Both idle and mapped bytes count against the page budget;
  release idle handles when another size needs capacity. No cross-model
  or cross-context sharing and no reduction in allocation granularity.
* `--page-dma-b 1`: publish immutable registered/pinned host weight data
  using a dedicated nonblocking driver copy stream. Batch submissions
  and join before the current graph window consumes the weights. If a
  host address cannot be proven pinned, use the original synchronous
  copy and report the fallback bytes. Zero only allocation padding on
  the DMA path; full logical payload is replaced.
* `--page-prefetch-b 1`: requires next-use and DMA. Reduce window target
  to half the physical budget by default (override with
  `--page-window-b-mib N`, larger individual operations still fit the
  full cap). After publishing the current window, enqueue missing
  upcoming graph dependencies within capacity; only retired, later-use pages may be evicted before submission.
  The next prepare joins the DMA stream before reuse or eviction.
  No cross-graph prediction, no speculative unpinned transfers.
  Counters measure actual submitted bytes and consumption, not GPU-event
  overlap or guaranteed speedup.
* `--native-pair-b 1 --native-stream-b 1`: launch native grouped
  projections directly on the live GGML CUDA stream. In native-only mode
  the generated scheduler omits its per-window host synchronization;
  GGML's original cross-split dependencies and final session retirement
  remain. With paging, retain existing retirement barriers for safe
  unmapping. Reject stream capture or an unavailable stream. Native wall
  timing in ordered mode is submission time, not kernel completion time.

Controls default off. Use the qualified stock/LRU/independent-stream
paths for comparison. The pool's cap is not a whole-process GPU limit.

### Persistent subset and proactive lookahead

`--page-pin-b-mib N` (next-use only) reserves a fixed subset chosen
from the first observed graph by reference count times payload/physical
charge, filled lazily. It keeps enough room for the largest current
operation, demoting lowest-ranked pins if a later graph needs more.
Window capacity excludes pinned weights. This is a heuristic, not an
optimal placement solver. Lookahead now targets one upcoming bounded
window and may retire non-current, non-pinned residents with a later
next use BEFORE any async copy is submitted. Current and predicted
next-window consumers are protected. All speculative maps still count
against the physical cap, and the next prepare joins their copy stream.

### Packed VMM weight pages

`--page-pack-b 1` groups tensors whose device allocation extent is at most
half a VMM granule into shared granule-sized mappings by block prefix.
Every tensor retains distinct GGML metadata and aligned stable addresses
within its page; padding is initialized on restore. A page is the atomic
residency, dependency, pin and prefetch unit. Large tensors remain
independent. The entire page is restored when any member is required;
no overlapping storage or partial eviction. DMA still submits per-member
copies, not one contiguous upload. Reports compare total virtual charges
against individual allocations and count page operations. Compare with
packing disabled at the same budget; grouping unused tensors can increase
logical uploads. No CUDA translation-unit change.

### Native dense FFN fusion

`--native-ffn-b 1` implies native pair and ordered stream. It recognizes
adjacent single-token gate/up, split GEGLU and down-projection nodes.
Whole graph preflight counts consumers and requires raw gate/up outputs
to be dead outside the GLU. The grouped Q4_K/Q6_K kernel writes only
GEGLU output, and a second native quantized projection writes the down
output. Both use the borrowed GGML compute stream, with no host payload
copies. Unsupported graph layouts remain stock/pair execution, but at
least one complete FFN per round is required for qualification. Gemma's
post-FFN RMS normalization and residual remain stock, since the residual
is not adjacent to the down-projection. AOT is used when matching kernels
exist; otherwise new epilogue PTX is JIT compiled. Greedy parity is mandatory.

### Shared multi-model physical memory

Use two dense Gemma models (the same file is valid, independent contexts)
with `--page-b weights --page-budget-b-mib 1024 --global-page-mib 1536`.
Both actual stock GPU catalogs use one physical handle pool, including
setup allocations. Before each prefill or slice the inactive session is
trimmed to leave room for the incoming session's local maximum allowance.
Both session counters start before any admission. The pool caps mapped
plus idle physical bytes, and the round reconciles restores against global
handle creates/reuses. This is a conservative two-session, single-device
scheduler with equal local caps, not yet a global per-window optimizer.
No fixed pins or native overrides in this control. KV/scratch and CPU
weights remain outside the cap. Requires rebuilding the generated CUDA TU.

### Native FFN down-projection route comparison

`--native-ffn-b 1 --native-ffn-down-b warp` substitutes the existing
256-thread warp-reduced packed Q4_K/Q6_K GEMV for the generic projection.
`--native-ffn-down-b vector` uses the four-row Q6_K vector-load GEMV
when naturally aligned, otherwise warp GEMV. The default generic route
is unchanged. All three run on the borrowed GGML stream, count actual
route dispatches and require exact token parity. Submission time is not
GPU kernel time. The GRASSHOPPAH suite compares stock, ordered pair,
and all three FFN routes, and packed versus unpacked paging at identical
budgets. Throughput is a measurement, not a correctness gate.

### FFN stage isolation and event diagnostics

`--native-ffn-down-b stock` fuses the gate/up/GEGLU three-node region
only and leaves the next down projection in the normal GGML graph.
The same whole-graph raw-output lifetime checks apply. The native
launch count is one per fused region, not one per complete FFN.
`--native-ffn-profile-b 1` records CUDA events around native stages;
reports aggregate elapsed GPU stream time after inference retirement.
Stock down time is excluded. Event instrumentation can perturb timing,
so compare uninstrumented runs for throughput. Defaults unchanged.

### Packed host DMA and resident graph fast path

`--page-batch-b 1` requires packed pages and DMA. It builds immutable,
zero-filled host images for multi-member pages, capped at 512 MiB of
additional pinned RAM per catalog; allocation failure or cap exhaustion
retains the ordinary per-member copy path. Restoring a staged page uses
one contiguous DMA submission. Logical weight bytes and actual async wire
bytes (including alignment padding) are reported separately. It does not
merge unrelated pages or large weights into one transfer.

`--page-resident-fast-b 1` requires next-use weights paging without
prefetch, global sharing, pinning or custom window limits. At graph entry,
all preflight dependencies across all splits must already be mapped and
no DMA may be in flight. In this case the existing ordered scheduler
skips its window synchronization barriers; stock-only splits are submitted
as a whole. Native execution, if enabled, must use the ordered backend
stream. Prepare checks that no required mapping is missing before compute.
A graph with any missing dependency keeps the original synchronized paging
path. No physical mapping changes are allowed in an ordered resident graph.
The worker compares matched controls and requires actual warm fast-path
coverage. Both features are opt-in.

### Global on-demand window admission

`--global-window 1` requires the existing two-catalog global pool,
next-use eviction and no prefetch or fixed pins. Setup remains conservative.
During serialized model slices, local admission first evicts its own
nonrequired pages if necessary. Only if the next actual graph window
would exceed the global mapped budget does it trim the retired inactive
catalog by the deficit. The allocator continues to cap mapped plus idle
handles. Both contexts and their weight mappings persist across slices.
This is demand-driven cross-model reclamation, not globally optimal
victim selection or simultaneous multi-model execution. Reports count
window requests, pressure windows, actual reclaimed bytes and final
per-catalog backing. The existing slice-admission mode is unchanged.

### GRASSHOPPAH development qualification

Pushes now run one focused six-configuration set, one interleaved
inference round per configuration, with at most one retry of a failed
configuration. Successful cases are not rerun. Each attempt retains a
separate local raw log, and the summary reports recovered failures.
Stock, hybrid FFN, packed DMA, resident fast path, and matched global
slice/window admission are included. A manually dispatched workflow with
suite=full retains the 24-configuration, two-round benchmark matrix for
warm performance comparison. Build/configuration failures are not retried.
Single-round timings are not directly comparable to prior warm-round
results, even though the resident fast path can be exercised within the
first round. No changes to the engine or parity requirements.

### Q6 gate routing and batched victim ranking

`--native-ffn-gate-b warp4` uses four independent warp-local Q6_K
paired projection/GEGLU rows per block, without CTA reduction barriers.
The default block route remains unchanged. Mixed Q4/Q6 gates retain the
block route. `auto` times both Q6 candidates on the backend stream for
each new (rows,cols) shape, with a warmup and three timed launches per
candidate, then caches the winning route for the session. Calibration
writes the same validated GLU output, and is excluded from dispatch
counts but included in inference wall time. It changes FP32 reduction
order; exact greedy parity must qualify both explicit routes before use.
No claim of universal speedup or cross-session tuning cache.

`--page-evict-batch-b 1` sorts legal next-use victims once per pressured
window instead of rescanning the catalog after every eviction. The same
distance, charge, recency and index ordering applies; mapping retirement
and physical budget checks remain unchanged. The quick worker suite
selects seven focused controls/new paths, one round and one failure retry.

### Automatic local residency and dense Qwen2 qualification

`--page-b weights --page-auto-b 1 --page-budget-b-mib N` selects
packed allocation, handle pooling, asynchronous DMA, next-use batched
victim ranking and the checked resident graph fast path. It reports
resident-fit if the entire aligned catalog fits, otherwise bounded-paging;
actual graph dependencies still determine whether fast execution is safe.
This is a conservative heuristic bundle based on measured prior results,
not a timed comparison of alternative residency policies or an automatic
VRAM budget selector. It does not enable native kernels, prefetch, pins,
additional host staging or global sharing.

`--page-qwen2-b 1` explicitly allows dense Qwen2 in local stock weight
catalog mode. All existing read-only consumer, buffer layout, alias,
capacity and cross-backend checks remain active. The worker tests
DeepSeek-R1-Distill-Qwen-32B-Q4_K_M with 24 GPU layers and a 4 GiB
managed weight budget, interleaved with Spark, against stock at the same
GPU layer count. CPU weights, KV, activations and Spark are outside that
budget. No claim of full GPU offload or compressed model execution.
Set ROOTS_LLAMA_DEEPSEEK to override the worker's local GGUF path.
The quick suite keeps six configurations, one round and one retry.

### Fit-to-budget dense Qwen2 placement

With `--page-b weights --page-auto-b 1 --page-qwen2-b 1 --page-fit-b 1`,
`--gpu-layers-b` is an upper bound. Read GGUF metadata without loading
weight payloads, sum CUDA allocation sizes rounded to VMM granularity
for each block, and choose the largest contiguous suffix fitting both
the requested cap and observed free VRAM with A's stock context resident,
less `--page-fit-headroom-mib` (default 2048). The output layer stays
CPU-side. Single-file dense Qwen2 only. Verify the actual stock GPU
catalog charge before admitting B; both references use the selected
layer count. This is a conservative estimate, not a total device
memory guarantee under external load. CPU weights, KV, scratch and
allocator overhead are outside the weight cap. Five quick cases compare
24-layer/4 GiB paging, fit-to-4 GiB, and 24-layer/8 GiB residency.

### Resident-first qualification

Run #11 qualified 24-layer DeepSeek at 8 GiB (2.75 t/s; zero evictions),
while 4 GiB paging was slower (1.44 t/s). Prefer stock kernels and
`--page-b weights --page-auto-b 1 --page-qwen2-b 1 --gpu-layers-b 24 --page-budget-b-mib 8192`
for this tested machine/model pairing. Gemma's qualified 5 GiB automatic
resident configuration remains the other recommended route. The failed
metadata-only fit estimator is excluded from routine suites, but can
still be invoked explicitly and now reports actual versus estimated charge.

New opt-in `--page-resident-only-b 1` rejects any catalog larger than its
cap and prohibits eviction. `--page-resident-lean-b 1` records exact per-node
preflight dependencies and verifies whole-catalog bindings at the beginning
and end of a fully resident graph, rather than every split; each window
still checks its actual dependencies and required mapped bytes. No mapping
changes, prefetch, native override or peer reclamation in this fast path.
The quick suite compares stock, Gemma lean, DeepSeek 24-layer control,
24-layer lean, and a 26-layer candidate with the same 8 GiB cap. The latter
is experimental and may fail capacity checks. One round, one failure retry.


### Unified storage/residency optimizer

The CLI scripts/roots-optimize.py calibrates the stock CUDA route, the
qualified packed resident-only/lean route, and (if a matching immutable
RootsMap is supplied) serial 8 MiB and parallel 128/256 MiB map ingress.
Each uses the same layer placement, prompt and one inference round.
Each failed configuration gets at most one retry. Exact greedy parity,
no session reload, residency invariants and actual parallel reads
are required before selecting a striped candidate. The default objective
is minimum model-B startup + decode time among reclaimable resident
routes, with a 5% challenger threshold. Other objectives may choose stock.
Timings are single observations, not cold-cache benchmarks or proof of
a universal optimum. Model bytes are not rehashed, but file identity,
map digest and shard metadata, engine digest and GPU/driver identity
are recorded; immutable trusted files remain required. Profiles are local
and must not be treated as untrusted commands.

    python scripts/roots-optimize.py tune --engine build/roots-llama/Release/roots-llama.exe --model-a A.gguf --model-b B.gguf --map-b B.rootsmap --architecture qwen2 --layers-b 26 --budget-mib 8192 --output deepseek-profile.json
    python scripts/roots-optimize.py replay --profile deepseek-profile.json --print-command
    python scripts/roots-optimize.py replay --profile deepseek-profile.json

Omit --map-b for stock-file/residency calibration. A supplied map must be
from the exact original GGUF. Preparation and relocation continue to use
Prepare-StripedModel.ps1 and Manage-StripedModel.ps1; tuning never creates,
rebalances or deletes shards. New --map-parallel and --map-read-mib options
use one reader per active shard in a bounded staging window; aligned reads
may use unbuffered IO. GGML tensor uploads remain synchronous. Not direct
NVMe-to-GPU peer DMA or the existing queued Vulkan ingress engine.
The existing Vulkan startup tuner can be reached separately through
python scripts/roots-optimize.py startup -- followed by the options of
tests/tune-roots-startup-profile.py. Its qualified profiles and engine
are not modified. Replay is an interleave qualification, not a server.

Worker runs exact serial/parallel reader fixtures and optimizer checks,
then the two resident regression cases and a short Gemma optimizer
calibration. It uses ROOTS_LLAMA_GEMMA_MAP or the adjacent .rootsmap
if present; absent maps are explicitly skipped. Real mapped-paging
compatibility remains to be established.

### Bounded read/publish overlap

`--map-parallel 1 --map-pipeline 1 --map-read-mib 64` enables a
second bounded staging buffer. The next chunk's striped read runs
while the caller publishes the current chunk via synchronous GGML
buffer set. Two 64 MiB or 128 MiB buffers are supported (256 MiB
maximum total staging). All pending reads retire before the callback
returns, including on failure. No background GGML calls or device
pointer access. Counters distinguish actual read-ahead bytes, staging
capacity and intersection of CPU read/publication call intervals;
that intersection is not a GPU event or guaranteed PCIe overlap.

The optimizer can compare striped-pipe-64 and striped-pipe-128 against
serial and parallel nonpipelined reads. Restrict a development run with
`--striped-routes striped-128 striped-pipe-64`. Timeouts get at most
one retry, and required mapped/pipeline coverage is checked before
publishing the profile. Worker fixtures verify exact bytes and failure
retirement without requiring a real model cache. The worker uses an
existing Gemma map or, if absent, DeepSeek at the qualified 26-layer
8 GiB resident configuration; override with ROOTS_LLAMA_GEMMA_MAP
or ROOTS_LLAMA_DEEPSEEK_MAP. No automatic cache generation or rewriting.
If neither exists, real mapped inference remains explicitly skipped.

### Persistent shard and read-ahead workers

`--map-workers 1` (requires parallel mapped reads) creates one reusable
worker per shard and, with pipelining enabled, one read-ahead worker.
Each shard owns its existing file/event, with at most one outstanding
request per worker; the reader drains all submitted jobs on success or
failure. The publication thread remains the only GGML caller. A failed
pipeline is invalidated after draining pending reads. No additional
payload buffers beyond the existing 256 MiB staging cap. The optimizer
compares striped-pipe-workers-64 against striped-pipe-64, requiring
nonzero worker dispatch counts, exact token parity, and residency checks.
Fixture tests exercise repeated worker reuse and publication failure.
This is persistent thread scheduling, not a deeper OS overlapped queue
or verified direct GPU ingress. Existing routes remain selectable.

### Completion-driven per-shard queues (Windows)

With `--map-parallel 1 --map-workers 1 --map-pipeline 1 --map-read-mib 64`,
`--map-queue-depth 4 --map-io-chunk-kib 4096` selects the existing bounded
Windows overlapped queue for each shard. Depth 1 preserves the previous
file reader. Each worker reuses its own queue and event slots, splits
only validated byte ranges into aligned direct and buffered pieces,
and drains all outstanding reads before publication. A failed raw batch
is replayed through the buffered handle; no partially read data is
published. No additional payload scratch beyond the existing pipeline
buffers. Queue requests, per-lane peak pending maximum and fallback
bytes are reported; synchronous completions may show zero pending.
The optimizer compares persistent 64 MiB loading with depth 4/4 MiB
and depth 8/8 MiB queue routes. Each must pass exact token parity and
actual queue/worker coverage. Fixtures test exact aligned and unaligned
reads, guard bytes and depth bounds; real model qualification still
requires an existing trusted RootsMap. No automatic cache creation.

### Optimize a single model once

`python scripts/roots-optimize.py optimize --engine <roots-llama.exe> --model <original.gguf> --layers 256 --output spark-profile.json`

The single-model route uses stock native kernels and the same explicit
CPU/GPU placement across original GGUF and mapped loading candidates.
It does not launch Spark as a second resident model or use interleaved
paging. The optimizer searches the model parent and bounded model
folders on R:, U:, C: for existing maps (or explicit --search-root / --map).
It checks complete map geometry and nine deterministic byte samples
against the original model, then exact generated token parity before
promotion. Sampling is not a full-file cryptographic verification;
trusted immutable caches are required. Multiple matches require an
explicit map. Nothing is automatically created, deleted or moved.

Calibration runs one request per candidate and at most one failure retry.
Default candidates are stock, persistent pipeline, q4 and q8 when a map
exists. Repeating the exact command reuses a valid existing profile;
changed settings or file/hardware identity require a new profile.
`python scripts/roots-optimize.py run-profile --profile spark-profile.json --prompt "Hello" --tokens 64`
uses the selected source directly without benchmark/reference reloads.
Each process loads once, and --repeat retains that model for requests.
This is a local command, not a persistent HTTP server. Profile schema 2
is separate from existing interleave schema 1.

Single-model metrics include decode-only tokens/sec after the first
sample, startup time, reader completed bytes and aggregate logical
read-call GB/s. OS cache is uncontrolled; the latter is not verified
physical disk bandwidth. Stock file reads lack this instrumentation.
160 t/s Spark and approximately 12 GB/s multi-disk are targets, not
promised speeds, and the old Vulkan startup profile stays separate.
The worker inventories existing maps and tests Spark, plus the first
matching larger-model map if necessary, retaining quick GPU regressions.

### First-run parallel cache creation

The single-model optimize command now creates a RootsMap if no existing
matching map is found. It uses the original parallel native stripe writer
through `roots-llama prepare-map`, with 64 MiB weighted stripes, bounded
staging, private generation directories and atomic manifest publication.
Default cache directories are C:/roots-cache, R:/roots-cache, U:/roots-cache
when available. Free-space admission reserves 256 MiB per selected volume;
explicit `--cache-channel DIRECTORY WEIGHT` pairs can override the initial
weights. Drive letters alone do not establish independent physical disks.
The original GGUF is not changed. Existing caches are not overwritten.
Use `--no-build-map` to prohibit cache creation. Calibration is serialized
with preparation so first-run disk writes do not contaminate read tests.
The first run needs extra disk space approximately equal to the source.
The worker prepares Spark only if needed; larger existing maps are reused.

### Exact shift-compression and mesh range boundary

The RCP1 CPU oracle is reused from feature/gpu-transfer-compression at
9d5860ef6cd910c6a60814e9b7fca8b3269b1dd0. `roots-optimize.py probe-shift
--engine <exe> --model <gguf>` samples up to five 4 MiB ranges, packs
opaque words using base/delta shifts, verifies exact round trips, reports
payload+directory size and encode/decode rates, and counts raw fallback.
Already quantized bytes may be incompressible. This does not yet create
an encoded RootsMap, reduce H2D bytes, or execute RCT/RAC1 operations.

`roots-optimize.py mesh -- index --model <gguf> --output model-ranges.json`
creates a path-independent 64 MiB range directory with per-range and full
model SHA-256 in one bounded streaming pass. Optional --store explicitly
exports immutable content-addressed range files. The reciprocal
`mesh -- materialize --index model-ranges.json --store <range-directory>
--output received.gguf` verifies every range and the full digest before
exclusive local publication. It does not create a network endpoint or
send model data. Existing Axon TLS and grants must authorize any range
transport; a trusted manifest is necessary. The receiving CLI can then
prepare its own parallel RootsMap. This is a local mesh data boundary,
not yet direct remote reads, peer scheduling or a compressed executable
loader. RCT/RAC1 execution needs its own graph and model-quality gates.
