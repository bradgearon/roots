# Elastic streaming KV mesh

Status: experimental CUDA decode policy in the existing RAX Attention Evaluation service; stock remains the default.
The mesh is an execution layer over the current KV VMM owner and RAX
projection/memo services, not a parallel cache or new model graph.

## Three simultaneous movements

1. **Supply:** one warp reads resident K/V tiles by address, applies the
   existing storage representation (F16/F32/Q8_0) and publishes a tile in
   shared memory. Masked/padded cells are not read. The same address can
   refer to data emitted by admitted RAX projection operations.
2. **Discern:** two warps calculate Q·K for the preceding tile, using
   shuffle reductions, scaling, optional logit softcap and mask bias.
3. **Integrate:** one warp consumes the earlier scores and V tile, retaining
   the online softmax state (max, mass, weighted numerator) in registers.
   Each new maximum emits a correction for the retained numerator and mass.

At clock t, the roles work on tiles t, t-1 and t-2 in a single live CTA.
Three shared slots and a block-scoped barrier provide bounded backpressure
and publish/retire ownership. No CPU launches a separate kernel for each
tile, and no global spin wait depends on a CTA that might not be scheduled.
A short history returns directly; longer histories divide into independent
CTA segments and merge their compact (m,l,o) states on the same stream.
Segment count is adaptive to history, head geometry, SM count and scratch
budget. The limit on simultaneous segments does not truncate context.

For two nonempty states A and B, M=max(A.m,B.m),
a=exp(A.m-M), b=exp(B.m-M), L=a*A.l+b*B.l,
O=a*A.o+b*B.o. Empty states are identities. The result is O/L.
All visible tokens are evaluated; this is the same mathematical attention,
not a pruning policy or a promise of bitwise equality to stock kernels.
All-masked rows have undefined normalized attention and return NaN (or zero value with an optional finite sink), consistent with the recursive service.

## Existing architecture and boundaries

- The existing RAX attention hook in the pinned CUDA graph dispatcher admits
  the mesh policy after verifying device-local buffers, dimensions and precision. Unsupported input layouts, prefill, ALiBi and unsupported
  quantizations fall through to stock. No changes to the clean llama checkout.
- Existing KV VMM ownership and commitment remain responsible for physical
  pages. No second KV pool, fixed cache-entry cap, disk read, or full score
  matrix is introduced. Scratch is bounded and uses the stock CUDA allocator.
- RAX-generated Q/K/V are consumed in-place after graph dependencies publish
  them. Resident Q8_0 payloads are decoded inside the producer warp. This
  increment does not yet co-schedule upstream projection kernels or perform
  cross-GPU/CPU DMA or live page faults inside the same kernel. It also does
  not replace the independent routing or exact operation memo implementation.
- The existing stock and recursive exact persistent archive keys are unchanged.
  Mesh mode has its own numerical route identity.
  Recompiling the numerical backend can conservatively invalidate exact
  records under the existing library-hash policy. Routing heat is unaffected
  by the new route key. Do not import incompatible exact records to hide this.
- The mesh is explicit opt-in until native numerical parity and real model
  throughput are qualified; it is not an unconditional speed claim.

## Build and qualification

Use the existing configured live build (with CUDA, VMM and RAX enabled):

    cmake --build build/rax-live --config Release --target roots-rax-host

PowerShell, before running the existing Roots command:

    $env:ROOTS_RAX_ATTENTION = "mesh"
    .\roots run --model <model.gguf> --interactive --elastic-kv --context 8192

Completion telemetry reports rax_attention_policy=mesh, rax_kv_mesh_nodes,
rax_kv_mesh_segments, and rax_attention_fallback_nodes. These are host submissions,
not actual CUDA graph replay execution counts. Set ROOTS_RAX_ATTENTION to stock
or recursive for the corresponding baseline; unset it for stock.

Standalone CUDA qualification:

    cmake -S native/rax-reference -B build/rax-mesh-check -DROOTS_RAX_CUDA=ON
    cmake --build build/rax-mesh-check --config Release --target rax-kv-streaming-mesh-cuda
    ctest --test-dir build/rax-mesh-check -C Release -R "^rax-kv-streaming-mesh-gpu$" --output-on-failure

The test compares against independent double-precision dense attention for
F16 and Q8_0, mixed query/value widths, GQA, odd histories, segmented and
single-CTA accumulation, softcap, finite bias, masked tiles and sinks.
It reports a skip without CUDA hardware, not a pass.

Before default promotion, compare stock vs mesh with the same exact model,
context, prompt, tokens and GPU placement. Measure logits, output/token
parity, first-token and inter-token latency, tokens/s, VRAM, memory traffic,
memo restore/hit rates, and CUDA graph replay (including context growth).
Use separate qualified numerical archives and include repeated warm turns.

## Next integration

The tile source interface is the next extension point: existing RAX memo
hits or recomputation publish tile identities and readiness; the quantizer
provides native-format tiles; the KV indexer resolves their resident or
leased addresses. Integrate those publishers only with lifetime fences,
generation-stamped references and bounded nonblocking credit channels.
Page/prefetch feedback can steer placement and retention, but never change
exact attention scores or token causality. For cross-device pages use
supported peer/transfer events rather than sharing raw pointers across
address spaces. Keep persistence and migration out of the tile hot path.

The fixed-resident Gemma path now uses the same real VMM owner as paged models. Rebuilding both `roots` and `roots-rax-host` is necessary to expose the new owner and attention readiness fields. The portable KV mesh/index checks remain separate from this CUDA kernel qualification target.


## Second pass: mesh + projection memo cooperation

Gemma E4B Q6_K measured 60 tokens/s across 969 output tokens with all 42
layers on CUDA. Its 24-token projection trial was ~202 ms stock versus
207 ms RAX, and the mapped-RAM warm memo trial was ~230 ms despite 1,218
exact hits. It therefore ran stock projections with mesh attention.
The 26B routed model did restore 4,722 records; on a repeated 328-token
answer 2,908/10,470 lookups hit (27.8%), reaching 57.1 tokens/s.

This increment:
- Trim each CTA to the exact non-masked span with a GPU warp reduction,
  computed on every graph replay. Keep internal masked holes and finite
  biases intact. Never read masked/uncommitted payloads.
- Increase tiles from 2 to 4 or 8 tokens for widths up to 256/128;
  preserve the 3-stage pipeline, register accumulator and bounded scratch.
- Put dense tensor-local memo records, dirty state and lookup counters
  in VRAM when enough headroom remains. GPU directory and exact
  activation checks are retained; counters/occupancy are read only at
  retired boundaries. ROOTS_RAX_DENSE_MEMO_STORAGE=auto|gpu|mapped
  selects automatic GPU admission, required GPU, or mapped-RAM control.
- Use shuffle XOR reductions for generic memo fingerprints; retain exact
  full input comparison, record ABI and output bits. No hash-only hits.
- Allow near-neutral projection candidates (up to 10% slower uncached)
  to attempt the real memo qualification, but keep the original strict
  cold/warm throughput and exact-logit gates for actual admission.

This is still a single-context sequential autoregressive decoder. The
three attention movements consume graph-published projection outputs;
the projection producer is not yet fused into the same live kernel.
The new dense GPU memo is session-local, not a new persistence format.
Changing numerical libraries may invalidate existing routed archives
under the conservative numerical-build identity. Do not bypass it.

Performance target (single sequence, actual generated tokens): 400 t/s
for RAX projections and 500 t/s jointly. Measure cold and warm,
fresh and growing context, identical prompt/continuation, output parity,
KV reuse, physical bytes read, actual replay count and GPU timings.
For a 256-bit, 15 GHz DDR effective clock interface the theoretical
bandwidth is approximately 960 GB/s; 500 t/s permits at most 1.92 GB
of external reads/token even before overhead. The logged ~4.06 GB
model extent is not its measured active read volume. Novel dense
activations generally have low exact reuse; hitting this target may
require exact speculative verification, avoiding output-logit host
transfers, fused quantized projections, or other measured weight-read
reductions. No throughput gain is claimed before CUDA testing.

Compare the same fixed model and prompts with:
- ROOTS_RAX_FIXED_PROFILE=stock and --attention stock (baseline)
- ROOTS_RAX_FIXED_PROFILE=stock and --attention mesh (mesh only)
- ROOTS_RAX_FIXED_PROFILE=auto and --attention stock (RAX only, qualified)
- ROOTS_RAX_FIXED_PROFILE=auto and --attention mesh (joint, qualified)

For requalification use ROOTS_RAX_REQUALIFY=1. Test both mapped and GPU
memo storage and repeat the same input and output horizon before novel
prompts. The stock projection fallback remains intentional when the
qualified path is slower; nonzero mesh submissions are not proof that
the RAX projection route is admitted.


## Persistent dense GPU operation cache

The same exact tensor-local record ABI now has a persistent owner for
qualified fixed-resident RAX models. Startup trials use an empty cache;
only after all numerical checks and the final selected projection profile
does the runtime restore checksum-verified records under a full model-byte,
numerical-library, hardware and route identity. Records are restored
directly into the selected GPU or mapped tier. Slot geometry remains
bounded by the configured memory budget and existing retained window.
GPU-local lookup/save carry the fingerprint in a third state word and
avoid redundant hash reductions and system-scope fences on ordered
device-only records. Mapped/RCT record behavior remains unchanged.

Dirty records are snapshotted at retired request boundaries with a
16 MiB/request transfer budget and a bounded nonblocking writer queue.
On backpressure dirty records remain pending; shutdown drains the writer.
Growth preserves pending dirty flags. No file access is inserted into
a projection kernel or token decode. Archive compatibility remains
conservative across numerical builds; incompatible records stay on disk,
not silently imported. Actual novel-activation hit rate is not guaranteed.

Default ROOTS_RAX_DENSE_MEMO_POLICY=performance retains the measured
throughput requirement. For explicit full-logit-qualified diagnostic
cache use set ROOTS_RAX_DENSE_MEMO_POLICY=exact and ROOTS_RAX_REQUALIFY=1.
This can deliberately select a slower route to measure and populate the
cache; it is not a speed claim. Never bypass full-logit equality or
nonzero replay-hit validation.

Readiness reports dense_memo_persistent, dense_memo_restored_records,
dense_memo_queued_records and dense_memo_saved_records. A nonzero restored
count on a fresh process is the persistence check. Live exact hits still
depend on activation equality, and prefill can be independently batched.


The retained dense window now grows by memory budget and observed reuse,
rather than the old 32-slot cap. The existing archive's 4096-slot wire
geometry is the upper bound per tensor; exact diagnostic mode attempts
all eligible answer-producing operations, not only the first window.
The scan-resistant admission policy favors previously reused records and
ages priority at retired request boundaries. Hashes only select candidates:
every hit still compares every input word. Stock batched prefill remains
separate. Performance mode restricts the active answer window and measures
the actual cache against uncached execution even when the projection-only
candidate already won.


## In-kernel projection producer qualification

A separately instantiated ProjectedTail source supplies an in-flight
Q8_0 matrix-row projection and optional prequalified memo payload.
Its supply warp produces the tail K/V tile while the scoring and
integration warps consume previous tiles. The oracle deliberately leaves
a different tail in resident memory and verifies consumption of the
generated tile, including segmented and memo-backed cases.

This is a qualification prototype, not an admitted Gemma graph rewrite.
It does not publish the persistent KV tail or compute Gemma's Q/K RMSNorm,
V RMSNorm, proportional/partial RoPE, shared K/V layer mapping, or actual
Q6_K projection arithmetic. The pinned Gemma4 graph includes these
dependencies between MUL_MAT and FLASH_ATTN_EXT. The production hook
must prove complete subgraph coverage and numerical parity before
removing any of those nodes. Do not route a raw projection directly
to attention.


## GDS branch: native TMA, GQA, MMA and persistent sealed-page service

Status: CUDA source implementation and qualification harness, **not a
measured model speedup**. Stock attention remains the default; the new
hardware path is an explicit subroute of mesh until tested on SM120.

- `kv-mesh-tma.cuh`: precomputed rank-four byte tensor maps, cached by
  device/address/geometry; by-value grid-constant descriptors survive
  graph capture and host-cache eviction. Supports same-width F16
  (64/128/256/512) and aligned Q8_0 (256/512), head-major and token-major
  interleaved layouts, common masks and compatible K/V head maps. Uses
  two native-format shared slots, one issuing lane, TMA bulk tensor
  instructions and independent ready/score/retire mbarriers. One warp
  per Q head shares each K/V tile. Exact live mask span is derived
  on every replay; full visible tiles use TMA and guarded holes/tails
  use direct native loads. No per-tile CTA barrier. No VMM padding
  read, cross-CTA spin, CPU transfer, or archive I/O in the tile loop.
- Optional F16 `mma.sync.m16n8k16` QK scoring uses K as rows and Q as
  columns. Q is split into high/residual halves with separate FP32
  accumulators. Guarded tiles use scalar scoring; Q8 remains scalar
  on native Q8 bytes. This is a distinct numerical route, not a
  promise of exact stock rounding. FP32 recursive softmax and
  weighted value reduction remain.
- `roots-rax-attention.inc` admits the hardware route before launch;
  other geometry stays on qualified mesh/stock. The existing graph
  publishes canonical post-normalization/post-RoPE operands. No new
  KV allocator or weight cache. Existing RAX prefix/projection cache
  restores remain independent; TMA and MMA get separate numerical
  archive identities, and descriptor addresses are never persisted.
- `kv-live-cache.h`: sealed-page owner service over the existing RAX
  asynchronous Store and persistent index archive. Exact recursive
  state records compare full Q/mask/scale/softcap/head bits and bind
  canonical content digest; Arc observations persist separately.
  The portable test verifies restore, generation/position/content
  invalidation, query/mask/head misses and policy isolation.
  **Not yet connected to live GPU query-dependent state lookups or
  persistent Arc page observations.** VMM currently owns allocation
  and commitment, but does not issue canonical per-page content
  generations on every graph KV write/overwrite/shift/restore.
  The next owner integration must publish those generations and
  canonical identities once at seal/restore, attach GPU memo entries
  to them, and retire activity asynchronously. Do not use addresses,
  padded extents, or an allocation epoch as content identity.

### Build qualification

```powershell
cmake --build build/rax-mesh-check --config Release --target rax-kv-streaming-mesh-cuda rax-kv-index-archive-check --parallel 8
.\build\rax-mesh-check\Release\rax-kv-streaming-mesh-cuda.exe
.\build\rax-mesh-check\Release\rax-kv-index-archive-check.exe
```

CUDA qualification prints actual bulk/guarded/masked-row/MMA counts;
eligible contiguous masks must execute hardware instructions, not
merely take a guarded fallback. Tests cover interleaved layout, dense
and irregular masks, all-masked rows, graph replay, and legacy/tile/TMA/
MMA CUDA-event comparisons (including repeated CUDA graph launches).
The existing projected-tail oracle remains separate from production
RAX projection fusion.

### Live model qualification

Build both executables in the existing CUDA live configuration:

```powershell
cmake --build build/rax-live --config Release --target roots roots-rax-host --parallel 8
$env:ROOTS_RAX_MESH_TMA = "1"
$env:ROOTS_RAX_MESH_TMA_MMA = "0"
$env:ROOTS_RAX_MESH_TRACE = "1"
.\build\rax-live\Release\roots.exe run --model <model.gguf> --interactive --attention mesh --elastic-kv --context 8192
```

Use `ROOTS_RAX_MESH_TMA_MMA=1` in a separate fresh process for tensor
scoring. Set TMA=0 for the existing tile mesh. Use `--attention stock`
for the production baseline. Set TRACE=0 for throughput measurements.
Trace is allocated only on VMM-owned KV backing before graph capture;
it returns cumulative actual device counts at request retirement.
It is **not** a persistent Arc activity journal. Without VMM or trace,
only host-submission and prepared-map counters are available.
No claim of actual GPU execution from host counters alone.

Look for:
- `rax_kv_tma_host_submissions`, `rax_kv_tma_fallback_nodes`
- `rax_kv_tma_map_hits`, `rax_kv_tma_map_encodes`
- `rax_kv_tma_mma_host_submissions`
- `rax_kv_tma_bulk_tiles_total`, `rax_kv_tma_guarded_tiles_total`,
  `rax_kv_tma_mma_tiles_total`, `rax_kv_tma_masked_rows_total` (trace)

Compare equal model, context, masks, token horizon, GPU placement and
cache state. Do not enable unqualified routes by default. Numerical
library rebuilds can invalidate old exact records under the existing
build identity; leave old archives intact rather than import incompatible
records. The portable sealed-page cache is a prerequisite for real
persistent attention memo and Arc integration, not evidence of live
memo hits.



## Real GGUF performance matrix and residency proof (GDS)

The SM120 hardware qualification passed twice at 8,192 tokens. Graph
execution of contiguous F16 128 improved from 280.079 us to 89.181 us
with TMA+MMA (3.14x); interleaved F16 256 from 428.205 us to 103.325 us
(4.14x); F16 512 from 731.123 us to 196.715 us with scalar TMA (3.72x).
These numbers compare with the previous mesh, not stock inference.

The live VMM owner now allocates a small stable device bitmap of physical
mapping granules. It publishes updated bits only after CUDA mapping and
zero initialization. Both K and V byte spans must be proved resident
before a tile containing masked rows may use TMA. Unknown residency
retains the old full-visibility requirement. A masked MMA score is
excluded before applying its bias even if the hidden payload is NaN.
Tests include full resident masked K/V and a changed bitmap during
captured replay; the bitmap unit fixture is not a sparse physical VMM
allocation test. The actual model route uses the real VMM owner bitmap.

`ROOTS_RAX_MESH_RESIDENCY=0` selects the earlier guarded TMA control.
`ROOTS_RAX_MESH_TMA_MMA=auto` chooses MMA for F16 width 128/256 with
at least two query heads per KV head; other shapes retain scalar TMA.
New numerical routes have distinct persistent operation identities.
`rax_kv_tma_masked_bulk_tiles_total` is cumulative actual device
execution, not a host submission count.

Run the actual model benchmark after building `roots-rax-host`:

```powershell
$model = @(Get-ChildItem -LiteralPath 'R:\models\llm' -File -Filter '*gemma*E4B*Q6_K.gguf')
if ($model.Count -ne 1) { throw 'Specify the smaller Gemma GGUF explicitly' }
python -u tests/rax-kv-model-bench.py --host build/rax-live/Release/roots-rax-host.exe --model $model[0].FullName --context 8192 --tokens 128 --repeat 2
```

This uses the actual GGUF through the native host, not generated random
weights or synthetic CUDA operands. It measures stock, recursive,
parallel mesh, guarded TMA, residency TMA, shape-selected MMA, automatic
RAX projections without operation memo, and exact persistent GPU
projection memo. Each phase runs in a separate process with equal
requested placement, greedy decoding, prompts, and generation limits.
The exact phase is repeated after process restart against its own
isolated archive. Trace runs are separate from performance timing.
Reports include short/long/novel requests, actual prompt token count,
startup/prefill/decode/wall time, placement, exact token parity,
persistent record restore, projection lookup/hit counts, and actual
hardware counters. The script emits raw observations even for invalid
or noncomparable phases and suppresses qualified speedup claims when
outputs, placement, or required execution evidence differ.

Output: `build/rax-kv-model-bench.json`. The default archive is temporary
and removed at the end. Use `--archive-root build/benchmark-caches` to
retain the isolated cache for inspection. Use `--short-only` for a
quick run; use `--long-prompt-file` for a real document input. All
inference is native C++; Python only controls processes and reports.
Persistent projection memo is measured separately from the still
unbound exact recursive attention memo and persistent Arc page journal.
No full-model throughput claim is made from the synthetic CUDA
microbenchmarks. 32/64-token tile tuning and canonical per-page
generation publication remain to be qualified separately.
