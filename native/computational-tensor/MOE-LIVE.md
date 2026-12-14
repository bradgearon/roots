# Live native expert placement qualification

Initial bridge between measured MoE route capture and real scheduling.
The existing pinned live scheduler hook isolates the first layer's
ffn_gate_up_exps and ffn_down_exps MUL_MAT_ID operations for single-token
decode only. Prefill and all other graph nodes remain stock. The model
and all original quantized allocations stay in CPU RAM. This experiment
does not free or modify the original GGUF weights.

Read the actual selected IDs and the correct broadcast/per-expert F32
activation vector. First-demand experts execute in a reusable CPU GGML
matvec allocation using their original native packed weights; a second
demand may promote that projection into a private, bounded RTX 5080
cache. Resident hits use native CUDA matvec. Retire each graph before
reuse or LRU eviction. Cache capacity accounts for the actual GGML
weight/input/output buffer sizes, not just logical weight bytes.
CPU workspace is bounded separately; backend internal workspaces and
the stock model/context are not included in those counters.

No dense weight decoding or re-quantization. The GPU route uploads
the native quantized projection only on a cache miss; uploads F32
activations and reads back F32 outputs on each call because the stock
graph is CPU-owned. Source identity, type, geometry, extent, host
ownership and supported operations are checked. Ineligible operations
fall back to stock before publication. Errors abort the qualification.
The entire output is published in original router-slot order, leaving
stock gating, router coefficients, shared experts, normalization and
reduction unchanged.

Compare 22 teacher-forced decode tokens from two prompts with stock
inference, check both substituted projections and CPU/GPU route
coverage, audit a GPU result against the CPU native graph, and enforce
top-1/KL/NLL gates. Report actual weight transfer and activation bytes,
CPU and GPU projection times, upload cost, residency and decoder
throughput. This is deliberately a serial, first-layer experiment.
Second-hit promotion is not yet a measured-cost or prefetch optimizer.
The next integration can use these costs to choose placements, then
substitute previously qualified RIX1 or RVQ records for suitable
projections and overlap execution. No live compressed RIX1, mesh
transport, all-layer dispatch or allocation elimination is claimed.

## Guarded second-stage qualification

The first live run executed 352 actual expert projections but failed
the unchanged final decoder-quality gate. The new probe first computes
the exact stock MUL_MAT_ID node on its existing backend (one-node graph,
already retired dependencies), then computes independent alternatives.
It compares every router slot and publishes only bit-identical results;
all differing slots fall back to the original reference. This is a
diagnostic guard, NOT a stock-compute-elimination speedup. Full decoder
quality metrics are printed before enforcing the existing final gate.

1. RIX1 live candidate: prepare one full Q8_0 down expert selected by
   the actual router. Decode bounded row tiles once, pad input columns
   to 256, encode with a 2.5% per-tile weight NRMSE gate, and retain
   independent compressed row records. Execute real activations with
   1% additional activation NRMSE budget using packed RAC1 CPU kernels.
   Archive/inner size must both save >=5% before a result is eligible
   for publication, and the bit-identical output gate still applies.
   Preparation is timed separately; this path may reject, in which
   case native/stock is retained. No RVQ or live RIX GPU substitution
   yet. Original weights are still allocated.
2. Overlap: queue first-demand/selected RIX experts to one CPU task
   and perform hot native CUDA experts on the scheduler thread. Each
   task writes disjoint router slots; join before publication. Cache
   entries are used immediately and retired before eviction. Report
   observed overlap of host work intervals, not proof of concurrent
   kernel activity. No asynchronous multi-token execution.
3. REX1: bounded little-endian expert request/result framing, session
   and generation, layer/expert/projection/shape, increasing sequence,
   finite FP32 payload and accidental-corruption checksum. Loopback
   service uses real RIX activation/result vectors. Self-tests reject
   replay, stale generation, wrong sequence, trailing bytes and
   corrupted frames. This is the interface for an authenticated mesh
   transport; no network listener, remote execution, peer identity
   validation or cryptographic authentication is implemented. Local
   test session/generation are fixed, not production model identities.

## Selective down projection and mixed precision

The guarded result was exact but six out of six live RIX activation
encodes failed. This revision directly multiplies variable-width
weight codes by FP32 activation values with FP64 accumulation. It
precomputes each activation block sum and applies the affine offset
after the code dot; AVX2 processes 32 code lanes at a time. No
activation quantization or per-call RIX decoding. Keep the packed
inner weights resident in RAM and record the archive size separately.
The original guarded test continues to use exact publication.

The new focused selective probe retains gate/up on stock CPU, and
calibrates Q8_0 down experts on two separate warm prompts. Only
resident experts with at least two passing numerical audits and no
failed audit are admitted to the held-out route. Freeze cache after
calibration; never upload weights during measured decode. Use the
stock CPU MUL_MAT_ID with a temporary -1 mask for the remaining experts,
and run the private GPU graphs concurrently. All outputs retire before
publishing. No original tensor, ID, or model allocation is modified.
Four held-out prompts compare 44 teacher-forced tokens with the
unchanged top1/KL/NLL thresholds. Report quality before checking.
RIX real activation/REX1 loopback is separately exercised during warmup,
not published by the selective path. The held-out test is experimental,
not production quality certification. This is first-layer-only with
CPU-owned model graph and original allocations; actual speedup is not
guaranteed. The private CPU mask output graph has bounded temporary
allocation; it does not copy original expert weights.

## Resident packed FP32 CUDA path

The previous run named selective actually executed moe-live-worker.py.
Its green conclusion only qualified the guarded path. Correct the
workflow to invoke moe-selective-worker.py and enforce its distinct
entrypoint, mask, GPU RIX1 and held-out quality markers.

The selective probe now additionally prepares one complete Q8_0 down
expert as an immutable packed CUDA allocation. Rebase tile descriptor
offsets and store per-row exponents once. One warp computes each row
directly from register-decoded variable-width weight codes and the
original FP32 activation, accumulating FP32 rather than slow GPU
FP64. No dense weight buffer, activation quantization, or repeat
weight uploads. Budget 8 MiB in addition to 64 MiB native cache.
The CPU model owns the graph, so input/output transfers still occur.
The calibration compares GPU against the FP64-accumulated packed
CPU reference (NRMSE <=2e-5) and reports error against stock, wall
time and actual uploaded bytes. RIX results remain diagnostic; the
held-out optimized route still uses only calibrated native GPU down
experts. Verify full and partial masked stock CPU output against the
original MUL_MAT_ID before taking any no-audit route. The GPU path
is local, not mesh or physical peer DMA. No model allocation
elimination or speedup asserted before qualification.

## Mask parity repair

The first genuine selective run failed before CUDA RIX qualification
at the reconstructed CPU node's full-mask equality check. The new
reference is the exact original MUL_MAT_ID node, executed before any
masked test. The masked version is a stack-local copy of the same node
with the original output allocation, all metadata and source strides
retained, and only a separately allocated ID tensor substituted.
No original router ID or scheduler node is modified. Read the output
after synchronous retirement, and restore the captured stock output
during calibration. Check both full and alternating partial masks,
retaining exact numerical equality for every unmasked row and zero
for every masked row. Report mismatch count, slot/row, expected/actual
and NRMSE before disabling a failed mask route.

If a mask fails, independently qualify the previous private native CPU
MUL_MAT projection on the actual calibration activations, requiring
exact stock slot parity. Use it only if all tested slots pass; this
fallback copies native packed expert bytes and reports measured copies.
Neither mask nor private route is silently admitted on mismatch.
Continue diagnostic packed FP32 CUDA preparation and comparisons
even when a CPU mask fails. A successful held-out route must have an
exact calibrated cold path, actual resident GPU substitutions, no
repeat weight uploads, and the original decoder-quality gate.
No compressed outputs are published in this repair.

## CPU-order native Q8 GPU qualification

The repaired mask passed 22 exact full/partial audits. Six resident
RIX1 FP32 requests also passed (GPU vs packed CPU NRMSE below 1e-7).
The ordinary native CUDA down projection nevertheless failed the
44-token decoder gate (86.36% top1, 0.12231 KL, 0.27158 NLL delta).
Do not assume the approximately 1e-7 calibration NRMSE establishes
decoder equivalence.

The new native Q8 candidate uses the pinned CPU type trait to quantize
each original activation into Q8_0 exactly as the stock x86 kernel.
The resident weight allocation separates the original half scales and
signed bytes without changing any bits. Eight lanes per row reproduce
the CPU AVX2 four-product grouping, ordered per-block float FMA and
horizontal reduction using CUDA DP4A and explicit round-to-nearest
arithmetic. Require AVX2/FMA, exact native geometry and bit-identical
stock projection output on every calibration activation; reject any
expert with a failed audit. This is not the approximate RIX1 path.
GPU weight cache accounting includes actual split scales/codes and
input/output buffers; activation byte counts now reflect Q8 transfers.

Before measuring the original 44 held-out decode tokens, run a bounded
teacher-forced control on the same first prompt: repeat unhooked stock,
segmented passthrough, exact original-node republication, then the
actual concurrent CPU/GPU worker with a full stock audit. Report
initial prefill and each control's first differing logit step, max
step KL and top1 agreement. Require exact mixed projection parity
in the worker control, and near-identical decoder distributions in
all controls. If a control diverges, fail with its name instead of
continuing to misattribute the issue. The separate RIX1 diagnostic
still uses original FP32 activation. No relaxed held-out quality
gate, compressed-output publication, or speed claim before passing.

## RAX 2.2 bridge into exact CPU-order Q8

The preceding native exact-order run passed 176/176 calibration slots,
all four decoder controls, and 44 held-out decode tokens at 100% top1
and zero NLL delta. It was performance-neutral (15.85 stock versus
15.77 selective tokens/s). Preserve that baseline and quality gate.

Import the isolated native/rax-reference directory from RAX branch
commit 8a1ad9c2c2e1e81c723432c04e02d32bcb0a8910 (RAX 2.2). This is
a scoped source snapshot, not a merge of the diverged model loaders or
other workflows. The standalone branch's latest CI stopped on the
runner's PowerShell execution policy before testing; do not infer a
hardware pass from that job. This branch uses its existing CMD worker.

Use RAX2 Words/RNR2 for exact half-scale and four-signed-code fields
of a native Q8_0 expert. Validate archive round-trip and every source
word. GPU consumes dictionary IDs directly, including zero-bit
constant dictionaries, with the already-qualified CPU-order
arithmetic. Raw fallback avoids expansion if dictionary overhead is
larger. Synthetic odd-row fixtures test constant and non-power-of-two
banks against the pinned CPU dot and literal GPU kernels. The actual
first selected down expert gets a separate bounded 8 MiB reference
candidate, in addition to the native cache and RIX1 diagnostic budget.
Sample changing live activations and require bit-identical stock
output. Time alternating literal/reference projections including
CPU activation quantization, transfer and retirement, excluding
preparation. Publish the candidate into the frozen native cache only
if it saves or preserves resident allocation, uses a dictionary and
its median improves by at least 3%. Otherwise keep the qualified
native route. Report archive and resident bytes separately, setup
traffic, and any reference calls during the no-audit held-out run.

This bridge uses the real RAX2 bank compiler and exact read format,
not the entire RAX 2.2 quantized microbenchmark kernel library.
Other Q4/K/IQ families still use their qualified native routes:
their stock activation formats and accumulation order need individual
decoder qualification. RIX1 approximate output remains diagnostic.
No model files altered, mesh transport or full-model speed claim.
