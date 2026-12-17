# CUDA TMA + RAX recursive KV execution plan

Status: design and staged qualification, not a throughput claim. Target CUDA
Blackwell GeForce SM120 (RTX 5080), CUDA 13.x, existing Roots KV VMM and
RAX model owner. Preserve portable reference and Vulkan routes.

## Source audit
At base 1c202668d449ace4a055fb5dbcb066e1b49ff8e5:
- kv-mesh.cuh: 2/4/8-token slots, FP32 expansion by one supply warp,
  two scalar score warps, one serial online-softmax warp, one CTA barrier
  per clock, one CTA per Q head and segment. All valid tokens evaluated.
- attention-evaluation.cuh: independent page evaluator; serial thread-zero
  page max/mass and repeated exponentiation in final reduction.
- roots-rax-attention.inc: borrows graph-published Q/K/V/mask, schedules
  segments from padded tensor extent, and falls back on unsupported layouts.
  No TMA descriptors, live Arc/index table, or exact attention memo.
- kv-page.h, kv-attention-index.h, kv-retrieval.h, kv-activity.h: portable
  identities, bounds, selection and activity semantics, not a device data plane.
- generic-operation-memo.cuh, resident-projection-memo.h, persistent-memo.h,
  native-executable-archive.h: reuse existing verified projection/operation
  persistence. ProjectedTail is a test-only raw Q8_0 projection, not Gemma4.
- Existing dense memo persistence and stock projection performance admission
  must not regress. Do not bypass numerical validation or import incompatible
  operation records. Keep routing heat independently compatible.

## Target architecture
One runtime-owned page directory, no duplicate KV allocator. Persistent
RAX cache is available from session initialization before attention plan
construction, with asynchronous restoration of cold payloads; a cold cache
is not a reason to block or skip valid computation. Page records include
model/layer/KV head, allocation epoch, content generation, valid range,
position/mask semantics, format/scales, tier, readiness and immutable
content identity. A stable device-visible directory references VMM storage.
Arc updates page activity and residency priority outside critical tile
dependencies; IGFBP2-style indexing provides bounds and physical addresses;
IGF2BP2-style retrieval schedules actual payloads. No host callback,
disk I/O, dynamic allocation, or global lock on the tile hot path.

Four distinct cache categories:
1. exact projection memo: full verified activation, model/tensor, arithmetic
   and route identity; produces Q/K/V, or computes on miss.
2. canonical KV page/prefix payload: post-norm/post-RoPE K/V, immutable
   sealed pages; exact reuse across compatible prefixes and restored sessions.
3. prepared tile metadata: tensor maps, packed layout, bounds, scales,
   allocation epoch; independent of Q and reusable across all decode steps.
4. exact attention partial memo: (max,mass,numerator) for full query bits,
   page generation, layer/head, scale, softcap, mask/position, numeric policy.
   Hash selects candidates, full equality verifies hits. New Q normally
   misses; use admission by measured savings, not a table lookup per tiny tile.
   Never reuse a softmax state for a different query or silently discard pages.
Cache exact tiles/states across processes under versioned compatibility
and byte budgets; checkpoint dirty records asynchronously, prioritize
beneficial recurrent entries, preserve existing archives. Warm exact-prefix
restore is separate from routing/Arc heat and query-dependent memo hits.

## Implementation order and gates

### A. Measure and remove existing serial arithmetic
Retain old mesh as an A/B comparator. Form tile softmax in parallel: warp
max of scores, warp sum of exponentials relative to combined max, rescale
old numerator once per tile, weighted value accumulation with FP32 state.
Ignore exactly masked values without reading their payload. Merge partials
with common maxima; avoid computing the same exponent per output dimension.
Use CUDA event timing outside the measured launch loop; report both routes
for actual Gemma shapes, F16 and Q8_0, context lengths 128..32768, finite bias,
sinks, sliding windows, nonfinite and all-masked cases. Oracle compares
double-precision dense attention; test graph replay with changing masks.
Changing accumulation order changes numerical route identity, not algebra.

### B. RAX page/cache contract and real runtime ownership (before TMA admission)
Bind the directory to actual VMM owner and cache restore lifecycle. Publish
ready records after all projection, norm, RoPE, cache conversion and write
dependencies. Use generation-stamped handles and stream/event visibility;
mutating tail, slot reuse, shift, eviction, COW, restore and reset invalidate
only affected generations. TMA map lifetime follows stable allocation/layout,
not content generation; update or recapture on remap/address/stride changes.
Device-visible counters distinguish restored records, exact verified hits,
misses, native bytes, prepared maps, index lookups, and actual graph replays.
Prove cold fill, restart, warm prefix and novel-query miss correctness, as
well as concurrent lifetime and stale reference rejection. Do not store
unbounded per-token query states or use persistent archive reads in a kernel.
Admit optional attention partial lookup only if it wins against recompute
for the actual page size; compare warm and fresh prompts.

### C. Native SM120 TMA pipeline (first production candidate F16)
Use CUDA driver cuTensorMapEncodeTiled at plan setup (not each tile or token).
Represent the resident tensor by legal rank/strides and coordinate offsets
into stable mapped backing storage; cache descriptors by allocation epoch,
layout and tile shape. Validate alignment, tensor map dimensions/strides,
address range, committed extent and device support. Use immutable descriptor
lifetime across graph capture/replay (by-value grid-constant descriptor or
persistent device copy with explicit lifetime). Use a 16/32/64-token tile
sweep, two stages initially, native F16 shared storage with alignment and
optional swizzle; no FP32 K/V staging. Elect one producer lane to issue
cp.async.bulk.tensor for K/V, expected transaction bytes registered on
mbarrier; consumers wait for completion phase, then release a slot after
last use. No block-wide per-tile barrier, no global spin across CTAs.
Overlapping load and compute requires separate arrival/reuse protocols,
correct barrier initialization/proxy visibility and no early overwrite.
TMA is global/shared movement, not CPU/SSD/peer transfer or a tensor core.
First test a descriptor and native tile copy oracle on SM120; then test
integrated double buffering. Never issue a bulk load through uncommitted
VMM memory, even if later masked. Full safe tiles use TMA; boundary/holes
use resident-safe vectorized loads or split safe spans, preserving finite
mask bias. Unaligned/unsupported layouts use a preselected safe fallback,
never retry a partially launched node. Q8_0's 34-byte block is not a legal
generic tensor stride: use byte bulk copies only when alignment/extent
permits or qualify a sealed packed integer representation; no per-token
repacking. Preserve original Q8_0 ABI and quality. Build arch variants
with SM120 code path guarded and fallback for earlier devices; no SM100-only
tcgen05 instructions in consumer Blackwell path.

### D. Tensor compute, GQA reuse and recursive scheduling
Group compatible query heads sharing a KV head so each loaded tile serves
multiple Q rows; preserve distinct masks and K/V mapping. Use register Q and
MMA appropriate to SM120 (warp-level mma.sync or qualified CUTLASS/CuTe
implementation), with FP32 accumulation; qualify Q narrowing, scale, logit
softcap, masks and output against stock. A scalar/vector path can win at
small Q and short contexts; choose by measured geometry. Tensor compute
must not be enabled just because hardware exists. Split long history by
actual visible committed ranges, use fixed capture capacity with device-side
live ranges, and parallel common-max merge of partial (m,l,o) states.
Never skip old unmasked pages in exact mode. Avoid duplicate GQA reads
and unnecessary merge launch for small histories. Test occupancy, shared
memory, register pressure, DRAM bytes, stalls, tensor utilization and p95.

### E. Actual RAX projection integration, not a test-only raw projection
Trace the full Gemma E4B Q6_K Q/K/V dependency graph, including RMSNorm,
V normalization, proportional/partial RoPE, shared layer mapping,
quantized cache writes and attention output semantics. RAX memo hits or
the existing qualified projection executor publish canonical K/V tail
and Q-ready tiles. Pipeline earlier historical loads while newly produced
tail waits on its dependency; do not fuse across CTAs using unsafe
cross-CTA polling. First use ordered graph dependencies and actual
cache-published pointers with no copy; only fuse producer/consumer where
full subgraph coverage and occupancy show a gain. Tail projection computed
once per KV head, not once per Q head or segment. Reuse existing exact
memo and archive; no diagnostic forced slow route by default.

### F. Optional bounded sparse and integral tiers (separate numerical route)
Exact full evaluation is the baseline. For an omitted page upper bound
b_j on score, U=sum(n_j exp(b_j)); evaluated mass D on same scale implies
omitted probability <= U/(D+U) and output error <= 2 Vmax U/(D+U).
Use persistent bounds and Arc priority to schedule/refine; no unbounded
pruning based on heat. Quantization error is separate. Integral feature
maps are approximate, require model-specific quality gates and recoverable
exact leaves. Neither replaces exact attention by default.
Peer/host pages use explicit supported transfer queues/events; schedule
local TMA only after residency is ready.

## Qualification and promotion
Use RTX 5080, same actual 4 GB Gemma E4B GGUF, same context, same seed,
same token horizon, same GPU placement, power/clock state and cache state.
Record median/p95 GPU event timings for attention only and full decode;
cold/warm/restart, repeated and novel prompts, context 128/512/2048/8192/
32768 where model supports it. Compare stock, recursive, legacy mesh,
tile mesh, TMA mesh, RAX-only, combined RAX+TMA; separately report
precision and approximate routes. Track actual device replay counts and
per-stage timings; use Nsight Compute on representative kernels and Nsight
Systems for launch gaps; debug counters must be optional and not count host
submissions as executed tiles. Compare logits and generated tokens using
the existing model admission tests, archive restart and VMM high-water.
Require attention <= stock latency on admitted shapes, target >=1.25x
attention speedup and >=10% end-to-end gain before default promotion;
otherwise choose stock or the fastest qualified exact route. These are
targets, not claims. No GPU hit count without verified lookup, no performance
claim without measurement, no default switch from an unqualified build.
A 2x attention speedup does not imply a 2x model speedup: projection/weight
bandwidth and other layers remain. Use measured active bytes/token before
predicting 400–500 tok/s. Cache misses must remain fast.

References: NVIDIA CUDA Programming Guide asynchronous copies
https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html
and compute capabilities; SM120 attention reference
https://docs.nvidia.com/cudnn/latest/operations/Attention/sdpa_bwd_sm120 ;
CUTLASS decode reference (datacenter examples not SM120 performance claims)
https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_blackwell_attention_decode.html .


## Live knowledge integration

See [Roots Live Knowledge Mesh](roots-live-knowledge-mesh-plan.md) for the
staged extension of the same KV owner, canonical page directory, RAX/Arc
services and Lotus/Axon retrieval. Do not add a second allocator or confuse
physical residency with content generation. The first live text ingress
uses retired token boundaries; layer/segment publication and canonical
page binding remain qualification gates.
