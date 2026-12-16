# Roots Computational Tensor (RCT) — milestone 1

Experimental C++20 reference for a compressed executable, independently buildable
alongside native/docker-fabric (RFA-AOT1). RCT-AOT1 is a prototype generated
C++ plan, not a stable binary file ABI or a transformer compiler.

## Build and run (Windows PowerShell)

    cmake -S native/computational-tensor -B build/rct -A x64
    cmake --build build/rct --config Release
    ctest --test-dir build/rct -C Release --output-on-failure
    & build/rct/Release/rct-program.exe --info
    & build/rct/Release/rct-program.exe 2 1 -2 3 -4 5
    & build/rct/Release/rct-program.exe 8 1 -2 3 -4 5

Linux: omit -A x64, set -DCMAKE_BUILD_TYPE=Release, run build/rct/rct-program.
The executable contains packed weights and descriptors; it does not read the
source matrix at execution. The build invokes rct-pack, embeds the generated
header, and compiles a fixed matvec + ReLU path.
Set -DROOTS_RCT_MATRIX=/absolute/matrix.txt and -DROOTS_RCT_BITS=2..8 to compile
another matrix. Format: row count, column count, then row-major finite FP32 values.
Activations are exact signed int8 CLI values. This is a small-scale proof, not GGUF
import or a full model.

## Numerical contract

Independent K blocks of up to 256 weights use signed two's-complement bitplanes,
MSB first, least-significant bit of each uint64 word first. Each descriptor
specifies count, stored bit width, power-of-two exponent and word offset.
Partial final words are padded with zero. Weight quantization chooses a scale
that avoids clipping, rounds to nearest (ties away), and stores 2..8 planes.
A prefix p of b planes is an exact signed integer at exponent e+b-p, not a
separately rounded p-bit quantization. Refinements have a monotone worst-case
bound (actual errors need not improve monotonically).

CPU execution computes exact signed prefix dot products via AND + popcount
against packed int8 activations. Checked int64 alignment and accumulation give
an exact result relative to encoded operands. Unsupported exponent ranges,
alignment/accumulator overflow and invalid widths fail rather than silently
round. Output uses the same bitplane representation, widening to as many as
64 bits if needed; ReLU masks negative lanes directly. Prototype stores one
output scalar per block; this is not a compact activation layout.

For each block the weight-error bound relative to original finite binary32
weights is 2^e * (2^(b-p)-0.5) * sum(abs(x)). The row bound is the sum, rounded
upward after each addition, under normal IEEE binary64 arithmetic. ReLU does
not increase the absolute error. This is a local bound, not a guarantee of
network-level quality or identical tokens. No floating-point materialization
of the weight matrix is used during execution. No GPU benchmark is claimed.

## Roadmap / acceptance gates

1. Reference and native embedded executable: exact signed dot, partial tiles,
   negative weights, mixed block exponents, overflow rejection, bounded local
   error, and compiled executable tests.
2. Add a versioned little-endian binary container (checksums, aligned directory,
   page ranges, independent base and refinement planes); map/read on demand.
   Current in-memory C++ descriptor padding is not a serialized format.
3. Add compact block output and graph IR with shape, precision and error
   contracts; lower RCT opcodes into RFA-AOT1 rather than fork the scheduler.
4. CUDA INT/bitplane kernels and SM120 NVFP4 native layout as a distinct encoding;
   validate against reference, benchmark memory traffic and latency.
5. JIT specialization/cache keyed by format, layout, device, driver, shape and
   precision; cache only validated kernels. Add adaptive precision selection
   with explicit higher-precision fallback and DMA plane paging.
6. GGUF/Safetensors import, calibration and sensitive-weight exceptions;
   compile complete small model graphs, test perplexity/task quality and
   compare end-to-end tokens/s against stock llama.cpp at matched quality.
7. Vulkan/Android and distributed VRAM placement, using the same plan contract.

The reference supports prefix selection without reconstruction, not partial
physical residency yet: all stored planes are embedded in the executable.
The executable is a native program containing compressed constants, not a
general CPU/GPU instruction stream or a JIT implementation.

## RCT-DICT1 / full DeepSeek target

Prototype shared 4-dimensional signed int8 vector dictionary, learned by
deterministic k-means from bounded samples of actual Spark Q8_0 FFN weights.
One fixed-width dictionary selector per four weights, signed power-of-two
scale per 256 weights. CPU execution builds a codeword/activation dot-product
lookup table once, then selects precomputed integer dot products and combines
scaled block sums; never expands a dense execution weight matrix. CUDA uses
the same dictionary format, a LUT kernel and a row reduction kernel.

16, 32 and 64 codewords correspond to 1, 1.25 and 1.5 payload bits per weight.
Scale overhead is 0.0625 bits/weight. Dictionary and header overhead is counted.
The experiment measures storage, error against the Q8_0 source, direct
integer parity, CPU/GPU matrix latency and GPU numerical parity. It does not
yet include Hessian calibration, transforms, residuals, model-level quality,
full Spark inference, CPU SIMD optimization or fused transformer graphs.
Real model weights stay local. A bounded FP32 fixture is for offline encoding
and reference testing only. Repeated resident matvec microbenchmarks are not
equivalent to tokens/s and may hit cache.

Archive-check tests independently compressed 256 KiB pages with LZMA2 and
DEFLATE, accounting for a 4-byte length and 32-byte SHA-256 per page. Each
decoded page must match its digest and source bytes. This is an archive
experiment, not a production manifest, Merkle tree or trusted signature.
Never run tensor operations on entropy-coded bytes directly: decode one
page into its still-compressed executable dictionary format, not dense floats.

DeepSeek-V3/R1 671B / 37B active: strict 120 decimal GB requires <=1.431
effective bits/weight. A 32-entry dictionary has a theoretical 1.3125
bits/weight with scales (110.09 GB for 671B before other overhead), leaving
~9.9 GB for sensitive exceptions, but quality is unknown and may be poor.
Keep routers, attention, shared experts and sensitive layers higher precision.
Prioritize GPU resident hot experts and CPU-executed cold RAM experts;
page from NVMe only when needed. Test matched-quality single-stream decode,
expert cache hit rate, PCIe bytes/token and CPU DRAM throughput. Do not assume
all 120 GB can fit host RAM without measuring available capacity.

## RCT-RVQ1: adaptive block scales and executable sparse residuals

The second experimental encoder replaces power-of-two-only scales with a
16-bit custom floating scale: nine biased exponent bits and seven fractional
bits, decoded as (64 + low7) * 2^(high9 - 256 - 6). Only canonical mantissas
64..127 are emitted (low7 <= 63); the runtime rejects unsupported exponents.
Fit a weighted shared vector dictionary to normalized training samples, then
alternate base-code assignment and least-squares scale optimization per
256-weight tile. Learn a second dictionary on large base residuals. Fixed
per-tile residual quotas choose the largest nonnegative reconstruction
improvements; a sparse correction is a packed 6-bit position and 4-bit
code. A full residual plane stores only 4-bit codes. Refit the block scale
after choosing corrections, accepting the new scale only if it reduces SSE.
Base dictionaries contain 16 or 32 four-dimensional signed int8 vectors;
residual dictionary contains 16. Zero code is reserved.

CPU and CUDA build integer dot-product LUTs for each four-activation group.
The CUDA backend uses DP4A and warp-per-tile reductions, not tensor cores.
No dense decoded weights are needed by these paths. A standalone RCT-RVQ1
binary (fixed little-endian header, dictionaries, scales, codes and residuals)
is saved and reloaded; the runtime can execute the packed file without the
original source. This is a prototype container, not yet the RFA graph ABI,
cryptographically authenticated or a full model compiler.

Qualification uses actual Q8_0 weight slices, four deterministic synthetic
activation vectors, exact CPU encoded-reference parity for the first vector,
row-local Cauchy-Schwarz source error bounds, and GPU parity. It reports
weight error, aggregate matvec error, actual effective bits/weight, timings,
and hypothetical 671B storage. It measures host RAM and the RTX 5080's
memory capacity/free space at run time. It is not real-activation or Hessian
calibration, full model inference, tokens/s, or a claim of acceptable
DeepSeek quality. Candidate files are local to the worker and removed
after qualification; no model weights are uploaded.

## Four-stage quality / execution milestone

* Actual Spark FFN inputs are captured locally by a scheduler callback in the
  pinned llama.cpp decoder. RCH1 captures a bounded number of FP32 activation
  rows. Regularized 4x4 block-diagonal empirical Hessian (input second
  moment) is used in code assignment, scale fitting and residual ranking;
  dictionary training is weighted by block energy. This is not full GPTQ or
  cross-block Hessian compensation. Ranking uses calibration activations.
* WMMA 16x16x16 FP16 tensor-core LUT computes exact int8-valued dot products
  in FP32. Packed row reduction is unchanged. Every base/residual LUT entry
  and resulting output is compared against DP4A. Both timings are reported.
  This is not native FP4 tensor-core matmul and may be slower at small sizes.
* Expert policy has disjoint GPU/RAM/disk residency, byte limits, LRU eviction,
  direct CPU execution on cold RAM experts and frequency/previous-token
  GPU admission. Synthetic routed-expert traces qualify accounting and
  prediction, not real GPU/NVMe traffic or DeepSeek routing.
* Spark probe runs the complete stock decoder twice on held-out prompts:
  uninstrumented stock reference and a callback adding the difference
  between the selected packed slice projection and its source projection.
  It tests real compressed arithmetic at one FFN projection and reports
  teacher-forced top1, KL and NLL. Stock still calculates the original
  projection and holds all weights, so the instrumented timing is not a
  compressed inference speed or capacity claim. No other layer is replaced.
  Capture, file encoding, and held-out probe are separate invocations.
  The source matrix fixture is only needed for diagnostic delta injection,
  not for standalone RCT execution. No raw activations, weights or logits
  leave the runner. Local temporary files are removed after tests.

## RCP1 + RVQ1 typed compressed assembly bridge

Consumes the lossless RCP1 page format from feature/gpu-transfer-compression,
pinned at 02e146151cc97387e3aee25690893c6c988890f1. The unmodified shared
CPU codec header is imported at its original path. The independent transfer
branch is not modified. Lossless RCP1 wraps already executable RVQ codes,
scales and residual indices; it is not a second quantizer.

An AOT-shaped typed plan validates the fixed sequence MATVEC_RVQ [RELU].
The compiled descriptor is dispatched to specialized CUDA kernels with
base width, dense/sparse residual and ReLU policy fixed at compile time.
CPU and CUDA read the original RCP1 page directory directly, decoding only
the addressed words in registers; no complete RVQ stream or dense weight
matrix is expanded in GPU memory. A raw stream is selected if RCP1 adds
overhead. The scale stream also tests one scale per 32-bit word against
compact 16-bit packing (including directory overhead). All resident and
transfer byte counts include the selected stream payload, page descriptors,
offset table, and both dictionaries. Logical file header, launch arguments,
activations, output and LUT scratch are not counted as weight storage.

Run rct-rcp-bridge --self-test or rct-rcp-bridge path/to/rvq.bin.
Tests include odd-sized raw streams, page boundaries, mixed packed/raw streams,
sparse and dense residual corrections, invalid instruction sequences, exact
CPU parity, GPU parity, and optional fused ReLU. The worker uses the actual
calibrated Spark slice from the preceding qualification, records lossless
savings and GPU timing, and never exports tensor contents. Encoding happens
on the host before the measured weight upload. No need for source float
weights. The RCP1 image is an in-process typed object, not yet an authenticated
disk container, global Fabric object, production RFA wire opcode or JIT.
DP4A is used for the LUT here; the existing WMMA route remains available in
rct-refine-bench. No new model-quality claim or end-to-end speed claim.

## Resident compressed projection graph

resident-graph.h validates a sequential graph of up to 32 typed projections,
with optional fused ReLU, shape compatibility, unique weight-object accounting,
and explicit committed weight + activation/LUT scratch budget. A CUDA owner
uploads each referenced immutable object once, retains its page directory and
compressed bytes, then records kernel submissions into a CUDA Graph. FP32
activations and reusable LUT scratch stay on device between stages. This
preserves intermediate precision without an extra int8 activation quantizer;
it is a distinct execution route from the qualified DP4A single-projection
kernel. There is no graph-level dense weight materialization. The graph is
runtime-captured, not a native RFA AOT binary or a JIT compiler.

The bridge checker exercises four stages and three objects (one reused),
checks shape/budget rejection, compares ordinary submissions against CUDA
Graph replay, and compares final outputs with the double-precision packed
CPU reference. It varies inputs across requests and counts weight upload,
boundary activation copies and replay launches. The worker also uses the
actual Spark matrix as the first stage, with synthetic subsequent projections
to test chaining. This is not a full Spark FFN or full inference benchmark.
Timing is GPU-event latency of repeated resident graphs, excluding boundary
copies, allocation and capture. The budget excludes CUDA allocator overhead,
graph metadata, driver reservations and other processes. The public owner
is synchronous, single-threaded and local to the process; no global Fabric
handle integration, authenticated disk archive or actual expert paging yet.

## Fabric-managed immutable compressed images

fabric-paged.h compiles an already validated RCP-RVQ object into a contiguous,
8-byte-aligned local image with a trusted host layout catalog and noncryptographic
FNV-1a fingerprint. The existing tiered_residency controller owns file loads
into pinned RAM and native_cuda_engine promotions into Fabric device
allocations. Each scoped use_many/with_allocations lease binds GPU page views
directly to these allocations. It captures and replays a short FP32 activation
graph under the lease and destroys graph instances before releasing the lease.
No duplicate weight upload or decoded stream allocation occurs in execution.
The scratch budget is separate from the resident weight budget; allocator,
driver and graph overhead are excluded. All accesses are synchronous, no
copy/compute overlap or stable-address graph persistence across eviction yet.

Real Spark first projection plus synthetic compatible alternative and shared
projection test A cold/hot, B cold/hot, A return, B return. The device budget
fits one expert plus shared weights, pinned RAM retains all three. The test
requires clean eviction and repromotion without disk reads, native copy
accounting, CPU/GPU parity, and corruption rejection before publication.
These are file reads and pinned RAM-to-VRAM native copies, not proof of
NVMe-direct DMA. The image format needs a versioned serialized catalog and
cryptographic verification before untrusted or cross-process use. No actual
DeepSeek expert routing or full model integration.

## Stable-bank compressed expert pipeline

expert-pipeline.h implements an exclusive Fabric-owned batch with pinned
immutable file images, two fixed maximum-size VRAM expert slots, one shared
projection and separate FP32 activation/LUT/output scratch. All GPU graph
instances (one per expert/bank pair) are captured and warmed before measured
traces. The existing resident_batch_plan.h planner supplies either forced
round-robin copies or retained slots with farthest-next-use eviction for a
known dependency sequence. Each copy waits for the slot's last consumer;
compute waits for the copy publication event. The next copy can overlap
compute on the other slot. Graphs never outlive the slot lease. All CUDA work
retires before any failure or successful return; no automatic replay on
error.

The worker uses one calibrated Spark slice, two synthetic alternative
experts and one shared synthetic projection. It compares forced/retained
slots and serialized/overlapped schedules at one and eight graph replays
per request. All four schedules per replay count use the exact same trace,
source bytes, allocations, and precompiled graph variants. It validates
every output against the packed double-precision CPU reference and exact
cross-schedule output parity. Timing excludes file loads, graph capture,
warmup and final D2H; the first copy and device-only final-output snapshots
are included. GPU event interval intersections measure timeline overlap,
not physical engine utilization. Source bytes and shared upload are
reported separately; warmup expert copies are excluded from trace counts.
The known trace is an oracle for lookahead, not a learned prediction or
actual MoE router. This bounded batch retains all source images in RAM,
not a full NVMe-to-GPU scheduler. The preceding demand pager remains
available for larger source catalogs. The original Fabric and transfer
compression branches are unchanged.

## Complete first FFN calibration and real router capture

The local Spark worker enumerates the first FFN gate/up (or fused gate-up)
and down weight matrices, splits every row and column into RVQ1-compatible
tiles, and extracts all weights (Q8_0, F16, F32). It fails on an unsupported
layout rather than silently treating one slice as a complete layer. The
experiment is bounded to 128M source weights and 64 tiles with 256-aligned
input dimensions. The first pass captures FP32 activations at each named
matrix multiplication, sharing column calibration samples across row
tiles. The encoder chooses independent Hessian-calibrated candidates under
1.431 bpw or a higher-quality 2.35 bpw limit, including RVQ file headers.
The decoder compares both complete FFN projection sets on held-out
teacher-forced tokens. All changed projection values and total weight
coverage are reported. Attention, normalization, embeddings, other
layers, and the original stock matmuls remain unchanged. Delta injection
still uses the stock matrix result and original source weights; it is
a diagnostic, not an inference speed or storage-capacity claim.

The same pinned probe can capture actual GGML MUL_MAT_ID expert IDs
from stock, nonpaged local MoE execution, deduplicated per layer/decode.
The worker optionally uses ROOTS_LLAMA_MOE; otherwise it examines the
known Spark model directory (up to 64 GGUF candidates, single-file models
at most 10 GiB) for an eligible local model. No model is downloaded. If
there is none, it prints an explicit skip rather than inventing routes.
Route IDs, activations, weights and logits stay local and are removed.
The route-policy replay uses only autoregressive single-token rows,
compares LRU with prior-token and historical-frequency hints, reports
useful/wasted prefetch and demand loads across equal-sized slot budgets.
This is actual router data feeding a simulated cache, not a live
compressed MoE execution or a physical I/O measurement. The complete FFN
diagnostic may expose poor quality at the 120 GB projection budget; the
higher-precision run is a control, not a promise of acceptable quality.

## Same-byte row-wide activation error feedback

row-feedback.h adds an encoder-only refinement of the existing budget RVQ1
files. For each projection tile it maintains the output-error vector over
32 sampled calibration activations for an entire row. Coordinate descent
changes base and existing residual code IDs using the exact regularized
quadratic change to this error vector. The residual positions, dictionary
sizes, quantization widths and file byte count remain fixed. It also fits
each block's existing scale against the row-wide error objective. Two
opposite-order sweeps are tested with ridge coefficients 0.5 and 2.0.
Every row is reconstructed and its objective checked for non-regression.
No FP32 correction tensor, extra runtime FLOPs or extra file bytes are
introduced; any standard RVQ1/RCP1 executor can consume the result.

The last quarter of captured activation rows is reserved for choosing
between feedback candidates and the unchanged starting tile. The starting
encoder had seen all calibration rows, so this is not a fully independent
validation set for the baseline. The independent decoder comparison uses
the same separate prompts and 36 teacher-forced tokens as the prior
budget and quality tiers. The optimizer covers cross-group and cross-block
correlations within each tile's columns, not correlations across tiles
or sequentially compressed layers. It may overfit; unchanged tiles remain
valid candidates. This is a quality experiment, not a quality guarantee.

## Closed-loop FFN down-projection correction

After row-feedback, run rct-layer-probe closed-loop model dir. Capture
aligned teacher/student first-layer down-projection inputs under teacher
forcing. The teacher uses stock weights and the student injects the already
compressed gate/up projections; the down projection itself is not injected
during capture. Eight new training prompts and four separate validation
prompts produce up to 64/48 sampled rows. Match prompt, decode step and
token row exactly before fitting. The encoder uses W_teacher X_teacher
as its target, with actual compressed-upstream X_student as features.

For each output row block, the fixed sample-space error includes all other
column tiles plus the uncompressed-weight response difference. Coordinate
descent changes only existing RVQ code IDs and scales, and chooses between
ridge 2/8 or the unchanged tile based on whole-row held-out output error.
Gate/up files, residual positions, format, exact byte counts and runtime
operations remain unchanged. The row optimizer reconstructs the residual
with its fixed offset to verify monotone regularized training objective.
The full row validation error may not translate to decoder improvement.
The worker compares feedback and closed-loop on the original 36-token
decoder test and on a separate expanded 96-token teacher-forced test.
These are still stock-matmul delta-injection diagnostics, not actual
replacement, full-model inference, or a guarantee of generalization.

## Four follow-on milestones: mixed rate, RFF1, resident GPU FFN, decoder replacement

1. The existing encoder retains bounded RVQ candidates. A multiple-choice
   Lagrange search reallocates bits among gate/up tiles within the original
   closed-loop RVQ byte budget, preserving closed-loop down tiles. Candidate
   scores are weight-count-weighted squared relative errors on reserved
   calibration rows, not true end-to-end distortion. Unchanged closed tiles
   remain candidates. Compare both tiers on the expanded decoder test;
   a better proxy need not improve logits.
2. RFF1 is a bounded, explicit little-endian executable program image for
   separate gate/up/down projections. It persists RCP page directories,
   dictionaries and payloads, verifies a file checksum, checks every stream
   and validates exact canonical tiling coverage. Only supported, observed
   GLU activation graphs with matching gate/up inputs are packaged. FNV
   detects accidental corruption, not adversarial modifications. No original
   GGUF or dense weight tensor is needed to load or run RFF1. The raw RVQ
   allocation budget excludes archive overhead; actual RFF1 bytes/bpw are
   reported separately. The file cap is 256 MiB for this bounded experiment.
3. rct-ffn-executable runs all gate/up/down tiles, sums column tiles on
   device, computes the observed GLU, and captures the whole FFN into one
   CUDA Graph. FP32 intermediate activations remain device resident. Test
   CPU packed-reference parity, exact ordinary/graph parity, corrupt image
   rejection, and counters using captured real activations. No stock model
   or llama dependency in this executable.
4. compare-native uses the RFF1 CPU executor to replace the complete stock
   down matmul output with the complete compressed FFN's output. The
   candidate only receives the stock FFN input and compressed file; it does
   not use dense/original projection weights or subtract stock results.
   The pinned diagnostic callback still executes stock FFN operations and
   retains stock allocations, so this is not a live backend replacement
   or inference throughput benchmark. Expanded teacher-forced decoder
   metrics remain small-sample tests. If the observed activation graph
   is unsupported, RFF1 qualification explicitly skips rather than guessing.
   Actual MoE route capture still requires an eligible local model.

## Preferred profile and focused live qualification

Automatic worker pushes now build only rct-live-probe and run the new
live scheduler test. The prior exhaustive suite is still available by
manual workflow_dispatch suite=full. For the qualified Spark layer, the
preferred profile uses 5-bit base indices, exactly two corrections per
256 weights, two feedback sweeps with ridge 2, and closed-loop ridge 8,
with the previous conservative validation acceptance checks. No alternate
bit widths, quotas, mixed-rate optimization, or redundant decoder tiers
are benchmarked in focused mode. On cache miss, capture and encode once
using these settings. A local-only single RFF1 file and SHA-256 manifest
are kept in RUNNER_WORKSPACE/roots-rct-preferred-v1. The key incorporates
the complete model hash, pinned engine and encoder source hashes. Manual
rebuild_preferred=true invalidates this cache. Raw weight/activation files
are removed; no model or archive is uploaded.

The rct-live-probe opts into the already-qualified live graph hook. It
isolates exactly the named first FFN gate, up and down MUL_MAT windows,
checks shape and CUDA ownership, and dispatches three pre-captured
compressed projection graphs. GGML consumes the resulting device tensors
and evaluates its original activation and remaining graph. The scheduler
does not launch the stock GEMMs for these windows. D2D copies between
GGML tensors and private stable graph addresses are counted. Scheduler
producer synchronization and native stream retirement are required,
so this is not yet an asynchronous backend integration. The original
GGUF allocations are still present. Initial warmup checks one real
projection row per role against the independent CPU reference; subsequent
96 teacher-forced tokens have no host activation payload transfers.
Per-decode coverage, exact transfer counters, the existing quality
regression thresholds, and stock/live decode throughput are reported.
No claim of speedup or allocation savings is made before measurement.

## Full Spark matrix catalog and original weight omission

The default worker now attempts the complete local Spark model, not just
layer zero. RWC1 catalogs every eligible aligned rank-two GGUF matrix
(Q8_0/F16/F32/BF16), verifies dimensions and exact source offsets, and
captures the supported real MUL_MAT/GET_ROWS consumers. Unobserved,
unsupported, and non-matrix tensors are left in stock form. Token
embeddings and the output head are eligible, including a tied table used
by both operations. Actual coverage is reported rather than inferred
from parameter count. Each selected matrix gets a bounded RWM1 archive
of canonical packed RCP/RVQ tiles, checksummed and independently validated.
The already-qualified first FFN is imported from its local, model-hash-
bound RFF1 archive. Other matrices use the 5-bit/two-correction encoder,
Hessian calibration on observed inputs, and ridge-2 row feedback with
reserved-row acceptance. Lookup-only tables use the uncalibrated encoder.
This initial full-model experiment does not repeat the expensive
closed-loop upstream compensation at every layer, or use a mixed-rate
sweep; such choices would need additional quality qualification.

Six bounded independent encoder processes can run concurrently, with
one source tile resident per encode. Completed matrix images are cached
locally by model and encoder hashes, plus per-image SHA-256, allowing a
later run to reuse completed work. Raw FP32 activation captures are
temporary, no source model or archive is uploaded. The worker tests one
configuration only. It reports the exact model file size, parameter and
byte coverage, original source bytes omitted, archive bytes, remaining
stock logical weights, actual VRAM deltas, decode throughput and quality.

The opt-in pinned model loader marks only the selected, shape/type-checked
matrices and creates virtual CUDA address reservations without physical
backing. The file loader skips the original source bytes. A scheduler
guard refuses omitted-weight split copies, unsupported consumers and
stock fallback; a decode without the hook must fail before compute.
The original GGUF is still needed for architecture/tokenizer and
remaining weights. This is not a completely standalone model file.

The new ResidentMatrix executor captures per-matrix CUDA graphs and
dispatches them on GGML's own ordered CUDA stream, with D2D input/output
copies to stable graph addresses. Packed embedding row lookup computes
only the requested rows directly from the page directory; no full
weight expansion. One CPU/GPU audit for each selected operation occurs
during warmup; no native host activation staging during the timed
decoder evaluation. It compares the same 96 held-out teacher-forced
tokens and one free-running smoke prompt. Execution success and quality
qualification are separate: a 1.4 bpw whole-model encoding may generate
unusable text even if every compressed operation is numerically correct.
The quality threshold remains the prior loose first-FFN diagnostic
guard, not a claim of production-quality inference.

## Focused quality recovery after the full 1.378 bpw run

Run 49143450890 executed 217 matrices covering 99.99545534% of the
4,112,079,360 parameters, with 709,167,208 combined logical weight
bytes and 832,569,344 measured model VRAM bytes. Numerical parity
passed but teacher-token agreement was zero, so it is NOT a qualified
usable model. Do not deploy that profile as a quality model.

The default worker now reuses the complete validated RWM1 cache and
creates one local Q4_K_M fallback from the original Q8 source with
Q6_K token embedding/output overrides. Requantization is lossy and
must be measured. No repeated full RVQ calibration. The recorded
FFN per-matrix proxy from the preceding run ranks the 32 lowest-error
eligible candidates (not an end-to-end sensitivity measurement).
Attention and embedding/output remain at conventional packed precision.
Screening on three new teacher-forced prompts tests up to six prefixes,
starting at four matrices, expanding if accepted and refining the
boundary. Candidates must pass the previous loose quality gate and
stay close to the measured Q4-only control. The search is heuristic,
not an exhaustive global optimum; nonmonotonic improvements can be
missed. Screening holds stock Q4 weights and cached GPU matrices.
The winner is loaded again with actual original Q4 payload omission
and validated on the separate 96-token evaluation; a failed winner
triggers only one Q4-only fallback evaluation. Quality qualification
is separate from kernel correctness. A passing manifest is published
locally, bound to source and archive hashes. The original GGUF and
Q4 file are retained on disk; reported hybrid size is logical active
weights, not total disk usage. This is not a 120 GB DeepSeek quality
claim. Manual suite=whole rebuilds/validates the low-rate model;
suite=full remains the historical regression suite.

## Progressive dense residual upgrade

The 2026-12-13 quality run qualified a four-matrix 2.534 GB hybrid
(81.25% top-token agreement, KL .342, 189.45 decode TPS). Keep its
manifest immutable. For the next eight ranked FFN matrices, the
dense worker loads each cached sparse RWM1 tile, preserves the existing
32-entry base dictionary, fits a new 16-entry residual dictionary to
source errors, and assigns one residual ID to every four-weight group.
Joint base/residual assignment and scale fitting, followed by ridge-2
row feedback accepted on reserved rows, use the original source tile
only during encoding. The resulting 5-bit + 4-bit dense representation
uses about 2.3 bits/weight, with actual RCP bytes reported.

RWM1 validation now permits either two sparse corrections or 64 dense
corrections; ResidentMatrix dispatches the existing dense CUDA template
for the latter. No new wire format, full dense weight materialization
at inference, or full-model re-encoding. The v1 cache key reconstructs
the exact previous validation line; all other encoder hashes remain
strict. New images are separately cached by model, source, encoder and
qualified hybrid hashes. The prior Q4_K_M/Q6_K file and four original
ultra-low-rate matrices are reused. The worker captures activations
only for eight candidates, then screens up to three prefixes (all eight,
half, quarter). The paired control is the existing hybrid. The winner
is physically omitted from the Q4 load and evaluated on the same
96-token held-out benchmark, with CPU/GPU parity audits. This benchmark
has been reused across development, not an independent generalization
test. A failed quality gate leaves the existing profile untouched. A
new manifest is published only if the candidate passes. No automatic
retry or historical benchmark suite.

## Fused full-matrix runtime qualification

Run 49147032526 qualified the twelve-matrix hybrid (four sparse, eight
dense), 314.57M native compressed parameters, 2,468,904,152 combined
logical bytes, 162.73 decode TPS and 81.25% token agreement. The eight
dense matrices averaged 2.287 bpw. Keep those exact images and prior
manifests immutable. The default worker now tests only execution
optimization, with no re-encoding and no requantization.

ResidentMatrix supports opt-in ROOTS_RCT_MATRIX_MODE=legacy,
fused-graph, or fused-direct. Legacy remains the default until a
runtime profile passes qualification. The fused plan stores resident
tile descriptors and a contiguous per-tile LUT workspace. One launch
builds both codebook LUTs for every tile; one launch computes all output
rows, accumulating column tiles in the original order. Base 5-bit and
dense 4-bit indices are read as aligned packed words directly from
RCP page views. No expanded weights or index arrays. Fused-graph
retains stable activation buffers and the original D2D graph copies.
Fused-direct uses the borrowed GGML activation pointers and issues the
two kernels directly on GGML's ordered stream, eliminating those copies.
The LUT workspace is larger; memory is budgeted and reported. Both
paths keep the same packed weights, not a new quantizer.

Qualification loads the Q4 fallback with the same twelve original
matrices physically omitted, reuses all checksum-bound RWM1 files,
and compares three runtime modes on the same 96 teacher-forced tokens.
Each mode gets an actual GPU/CPU projection audit during warmup.
Selection requires decoder agreement with the legacy path, the
existing quality gate, at least 3% faster measured decode throughput,
and prefill latency no more than 15% above legacy. This is a small
paired benchmark, not a production latency guarantee. If no optimized
mode qualifies, retain legacy. Publish only a local hash-bound runtime
selection; the executable still defaults to legacy without explicit
mode selection. No historical benchmark sweeps or automatic retries.

## Running the qualified model as a native executable

The focused worker now builds roots-rct.exe and publishes a versioned
package in the original model directory under
roots-rct/Spark-X2.6-4B-hybrid. Its stable run-current.cmd launcher is
updated only after actual free-running text generation succeeds. The
manual runtime suite remains available to qualify faster modes. If a
hash-bound runtime selection is available, package that mode; otherwise
use the already qualified legacy implementation. No re-encoding, Q8
teacher model or calibration is used by the executable.

Run run-current.cmd --prompt "Explain why the sky is blue." --tokens 96
or run-current.cmd for independent interactive prompts (/quit exits).
The executable supports greedy sampling (default), --temperature,
--seed, --ctx, --chat (when the pinned model chat template is supported),
and --package for another verified package directory. Default context
is 512. Only the previous small teacher-forced quality test is qualified;
the larger context and sampling options are not separately benchmarked.

The package contains the native executable, Q4/Q6 base GGUF, twelve
checksum-bound RWM1 archives, original selection metadata, and a
manifest with SHA-256 of all model inputs. The loader checks hashes,
adapts shapes/types to the Q4 source, reserves unbacked original tensor
addresses, and executes the native packed matrices through the existing
ordered CUDA hook. Warmup audits each native projection and actual
generation checks per-decode substitution coverage. Normal generation
streams token text and reports actual tokens, throughput, and VRAM.
The original Q8 file and Python are not required at inference. The
base GGUF retains original Q4 payloads on disk even when those
matrices are omitted from VRAM; this is a runnable model directory, not
a single self-contained PE with all weights embedded. Existing CUDA
and MSVC runtime libraries are required. All files remain local.


## Resident executable speed mode

The packaged roots-rct generator accepts `--speed` for independent prompts
with a retained decoder context and resident compressed weights. It clears
logical KV state between requests, retains allocation capacity and uses the
existing hash-bound selected compressed matrix runtime. Startup verification
uses up to three bounded file readers; SHA-256 and the per-file byte extent
remain mandatory. It reports verification throughput and logical model load
throughput separately. Neither value is physical NVMe bandwidth or proof of
12 GB/s loading. The focused worker runs `--speed-test` (one warmup, one
identical request, greedy token parity and a 160 TPS goal). The goal is
reported, not a correctness gate. No new compression, no runtime mode
promotion without existing qualification, no request EOS changes, and no
model upload. Physical striping and RAX/DMA host integration remain separate.

## Free-running diagnostic after executable publication

The fused-direct mode passed runtime parity (exact paired logits, 9.35%
decode improvement), and run 49148536190 published the native package
and launcher. The 32-token raw greedy smoke test produced repeated
"This." text. It proved executable operation, not useful generation.
The focused worker now runs a bounded comparison using the original
Q8 control, conventional Q4 base, and the exact published hybrid
profile. Each gets the same raw greedy test and formatted greedy
and seeded temperature-0.7 test. Use the actual model chat template
when supported; otherwise report it unavailable and use a plain
question/answer completion. Log generated text and repeated trigram
counts; these are diagnostic, not a semantic quality guarantee.
No re-encoding, quantization, publication or automatic retry. The
existing launcher remains unchanged. Manual suite=executable builds
and publishes a new executable package when requested.

The comparison additionally checks the actual KV sequence position after
each decode, greedy sampling against raw argmax, exact consecutive
logit equality, tokenizer metadata, token IDs, and short completion and
arithmetic prompts. The comparison uses fresh contexts deliberately to
isolate the already-observed repetition from the new --speed context
reuse option. The prior speed qualification remains a manual executable
suite; no existing speed changes are removed.

## Spark chat formatting and answer acceptance

Run 49150127254 showed that original Q8, Q4, and hybrid all
degenerated with raw prompts; the native known-template switch rejected
Spark's embedded Jinja template. KV positions, sampler argmax and
consecutive logits were normal. The hybrid gave a correct explanation
with a Q/A prefix but did not terminate appropriately. This is strong
evidence of a formatting mismatch, not proof compression has no cost.

The executable builds the pinned Jinja lexer/parser/runtime, values,
JSON and Unicode components. It renders the actual GGUF template with
one user message, no tools, add_generation_prompt=true and
enable_thinking=false. Special delimiters are tokenized without
prepending another BOS. Spark turn markers are checked and one-token
boundaries are resolved from the vocabulary. Chat is the default;
--raw explicitly requests completion. This is single-turn chat.

The focused worker logs actual chat output from Q8 and Q4 controls,
then launches the new hybrid executable. All three self-tests must
answer 7+5, name the capital of France, and explain photosynthesis
or light energy, without repeated-trigram collapse or exhausting
the token budget without a turn stop. Only then update run-current.cmd.
This small functional gate is not a broad accuracy benchmark. No
weights are re-encoded and existing packages are preserved on failure.
--speed is retained, and the self-test exercises reused contexts.

## Chat-calibrated compression expansion

Run 49153298809 confirmed actual Jinja chat on Q8, Q4 and the
12-matrix hybrid. All three executable answer/termination tests
passed, with 186.2 decode TPS on the explanatory answer and
2,468,904,152 logical active weight bytes. The working package
and launcher are published. The next focused worker tests a
bounded expansion, not another whole-model compression run.

Five additional independent chat tasks (arithmetic, capital,
sorting, database explanation and a short C++ function) first
qualify the current 12-matrix control. These use exact answers
or limited lexical/syntax sanity checks, natural turn termination
and repetition checks; not general semantic or code correctness.
If that control passes, encode the next eight ranked FFN
candidates using the existing dense residual format. Capture
64 balanced input rows from four different correctly rendered
chat prompts, including generated assistant positions, with
the last prompt's 16 rows reserved for residual validation.
Keep the existing 12 archives immutable. Reuse completed
new archives by source, template, encoder and baseline hashes.

Screen eight additional matrices, then four only on measured
quality or speed rejection. Require all five new answers,
natural stop, less active weight memory and warm decode TPS
at least 90% of baseline and 160 when baseline reaches 160
(otherwise 95% of baseline). Then run the original three
functional tests through the actual installed executable.
Publish a new versioned package and atomically update the
launcher only on acceptance, refusing concurrent changes.
No new quantized base file, shader changes, automated retry
or broad sweeps. Disk package still contains the Q4 base
payloads; reported savings are logical active weights, not
disk bytes. The manual chat/executable suites still rebuild
the original twelve-matrix profile if explicitly requested.

## RPK2 fast verified startup

The local terminal showed 2.18 s of full-file hashing plus 0.96 s
of model loading, about 3.17 s combined for 2.469 GB active weights.
RPK2 adds independent 8 MiB SHA-256 base-file blocks generated only
after verifying the original full SHA-256. Every block is verified
on every startup. Eight bounded CPU workers hash one read-only
Windows file mapping while another checks the archive files.
A read-only file handle prevents writes/deletes until consumption.
The pinned model-loader path reuses those verified mapped bytes in
eight 8 MiB pinned transfer buffers and retains CUDA event ordering;
host and synchronous fallback reads use the same bounds-checked view.
Omitted original tensors still have no physical backing. This avoids
the second explicit base-file payload read, not all memory copies.
It is not GPUDirect Storage or a guarantee of 12 GB/s physical NVMe I/O.
RPK1 remains supported; --legacy-load uses the old full-file hash
and loader path for comparison. --load-test stops after initialization.

The focused worker migrates the currently published package (including
any completed expansion) without changing its weights. It measures
one legacy load and one new load plus the three existing actual-answer
tests. The comparison is warm-cache, not a cold disk benchmark.
Publish only if startup is at least 10% faster, the mapped data was
actually consumed, and all three answers pass. Preserve the existing
launcher on rejection. The manual expand suite retains the previous
compression experiment; its v1 package selection is intended for
RPK1 baselines. No automatic retries or calibration runs here.

## Corrective chat expansion with RPK2 retained

Run 49154653297 passed: warm startup 3088.47 -> 1068.65 ms,
block SHA-256 verification 10.948 GB/s, active-weight end-to-end
2.310 GB/s; all three answer gates passed and RPK2 was published.
Run 49154207165 passed the five baseline chat checks at 186.199 TPS,
then stopped in the second calibration prompt before any encoding.
The pinned Spark graph gathers requested output rows before its
final FFN, so requesting only the last prompt output can leave
fewer than sixteen distinct calibration rows after short answers.
The corrective capture explicitly requests all prompt logits and
logs the actual operation mask and row count for every candidate
on every prompt. It does not duplicate rows or weaken validation.
This is a source-supported explanation for the failure, to be
confirmed by the new capture logs.

The expansion worker now accepts the already-published RPK2 base
and preserves its unchanged block hash table. It copies the qualified
fast executable, retains the baseline archives, and publishes a
candidate only after the existing five-answer, speed, size and
three-answer executable gates pass. No loader requalification or
full-model recompression. This is the one corrective rerun of the
failed expansion; manual suite=load still supports loading experiments.

## Devstral-derived preemptive RCT startup

Run 49191938884 qualified and published twenty compressed matrices:
2,404,130,672 active bytes, 176.723 decode TPS, five plus three
functional tests. Preserve this package while tuning startup.

Port the exact persistent RootsMap reader/IOCP implementation and
scripts/roots-optimize.py from windows-native-gds 0bc25d2. The native
prepare-map command uses the prior weighted parallel writer; the
worker reuses the prior discovery, C/R/U capacity plan and generation.
The RPK2 block manifest is retained, including verification of the
whole base and all compressed archives. The original local base
metadata prefix is authenticated before parsing. For a striped load,
each actual map window is verified against the same RPK2 hashes
before its data is admitted to GPU upload. No sample-only integrity.

The eager loader now supplies real upcoming tensor intervals and
orders by logical file position when the preemptive provider is
active. Prefetch begins before tensor allocation, with bounded
192 MiB windows and 768 MiB lookahead (four slots). The RootsMap
route uses persistent per-shard workers, queue depth 8, 8192 KiB
IO chunks and parallel reads. Local mapped prefetch overlaps hashing
with model allocation without copying a second full base into RAM.
Both paths verify remaining unrequested blocks before returning.
Upload defaults are 8 pinned buffers of 16 MiB; CUDA events preserve
slot lifetime. The existing fused-direct RCT/RCP assembly remains
the native compressed executor, no change to weights or logits.
All-GPU placement and the 128-token native operation cap remain.

CLI: --startup-route auto|mapped|prefetch|rootsmap, --map,
--map-read-mib, --lookahead-mib, --verify-workers,
--map-parallel, --map-workers, --map-pipeline,
--map-queue-depth, --map-io-chunk-kib, --upload-depth,
--upload-chunk-mib, --threads and --threads-batch.
prepare-map accepts the previous native CLI source/output/channel
pairs. The worker creates/reuses a matching map once and compares
one mapped control, one local prefetch candidate and one RootsMap
candidate. Publish the fastest candidate only if at least 5%
faster than the control and all three functional checks pass.
No extra benchmark sweeps or automatic retries. The profile is
local and the map path is explicit; measured disk workers, read
requests, read-ahead, verification and upload bytes are logged.
12 GB/s remains a target, not a claimed result.

The previous Devstral Vulkan depth32/64MiB profile and 2 GiB
inflight budget are not directly compatible with the native
RootsMap reader's 256 MiB per-queue cap. The earlier architecture-
specific early CPU/GPU layer chain, dynamic residency, fixed
partial placement, RAX/RAC1 re-encoding and direct GPU storage
are not ported by this change. No early decoder execution before
the verified model is ready is claimed. Use the current qualified
all-GPU Spark model as the speed/quality control for subsequent
architecture-specific work.

## Global consumer planning and registered-window DMA

The published RootsMap route (run 49202261200) passed three chat
checks at 1105.87 ms startup versus 1208.44 ms mapped. The
subsequent terminal trace measured 1081.78 ms, 3,002,878,208
RootsMap bytes for a 2,600,225,024-byte base, and 211.21 ms host
copy time. The likely duplicate source is repeated tensor ranges
across loader contexts (including tied output/embedding).

Prepare one consumer schedule from all actual allocated contexts,
in loader visitation order with per-context file-offset sorting.
Count every byte consumer, retain each authenticated window until
its final use, and reuse bounded aligned slots rather than
allocating a new scratch region each time. If the working set
exceeds the pool, explicitly evict and reauthenticate on demand.
Report repeated read bytes and forced evictions. Verify every base
block, including skipped original payloads and padding.

Opt-in --startup-direct 1 registers the reusable RootsMap windows
with CUDA. The disk reads and SHA-256 verification target the same
host window used by ggml_backend_tensor_set_async. No intermediate
host memcpy for eligible GPU tensors. Per-window CUDA backend events
retire before slot reuse or unregistration; host tensors and
unsupported backend cases retain checked copies. This is still
host-staged DMA, not GPUDirect Storage. --overlap-native 1 verifies
and parses actual compressed RWM1 archives in parallel with base
loading and prepares their resident GPU execution plans on a separate
worker. Decoder execution still requires complete model publication.
The normal encoder source and existing compressed weights are unchanged.

The focused worker measures the actual prior published executable,
one globally planned staged route, and one direct registered-window
route. All variants use the identical 20-matrix package and three
answer checks. Publish only if faster by at least 5% and redundant
source reads decrease; report actual direct bytes and host-copy
bytes. Unsupported pin registration rejects only the direct variant.
RSP2 records the selected route and overlap flags. Existing RSP1
profiles remain readable. No full-model re-encoding, general
early transformer layer execution or RAC1 transport-format change.

## RPK2 slot pipeline v3 — earlier reads and deferred transfer retirement

Run 49207885981 published the direct-window executable from c9aa878.
Local traces showed 674–678 ms startup, zero repeated reads, about
2.266 GB direct uploads and only 275 MB host copies. The subsequent
window sweep measured 920, 771, 706 and 909 ms for 96,128,192 and
256 MiB windows respectively. Keep 192 MiB / 768 MiB lookahead.

The opt-in --startup-overlap-slots 1 path starts a bounded first
wave of read-ahead before authenticating the local metadata prefix.
The prefix still must pass before GGUF parsing. A window is verified
then registered with CUDA on its load worker the first time that
slot is used. Subsequent windows reuse the same registered storage.
The caller does not wait for all slots to register before reading.
A separate event retirement task releases each GPU source lease
only after the existing GGML event completes. The next prefetch
is submitted when a slot is actually free. No extra pinned payload
buffers or asynchronous upload from unverified data. On capacity
pressure wait for a retired lease before evicting shared weights.

All original bounds, canonical archive integrity, full base-block
coverage and upload accounting remain. The new logs separate slot
setup, initial vs lazy pin durations, metadata hash duration, early
read count, deferred retirement count and time actually blocked
on events. Worker durations overlap; do not sum them as wall time.

The worker compares the exact previously published direct runtime
against this candidate, with explicit identical direct/overlap and
192/768 parameters, in three alternating trials. Require at least
5% median startup improvement, zero duplicate reads, exact byte
accounting, and all three functional answers plus identical
generated token SHA-256 hashes between candidate flags 0 and 1.
Only then publish RSP3; otherwise preserve the current launcher.
--version prints RPK2-slot-pipeline-v3 so test binaries are
distinguishable. RSP1/RSP2 remain supported; explicit flags
override a profile. No RAX integration, early decoder execution,
new model encoding, or physical 12 GB/s claim in this pass.

## RPK2 ordered ingress v4

The v3 slot experiment was not published: worker median 745.909 ms
versus 675.178 ms for the previous direct executable. Local v3
results were 702.194 ms versus 697.9 ms, despite package preparation
falling from 208.813 to 102.408 ms. Local lazy registration was only
4.1315 ms against 82.3633 ms of initial registration for the new
eager control; prepared-window waiting grew from 233 to 369 ms.
All complete-base integrity and direct upload accounting passed.
Three repeated local greedy requests produced the same token hash
at 162–169 TPS with a 4096-token context.

RootsMap serializes window reads under an internal mutex. Multiple
asynchronous submitters need not acquire that mutex in consumer
order, and deferred retirement can leave the next disk submission
waiting for the loader thread. Separate these mechanisms instead
of increasing lookahead blindly. Keep the original window geometry
and independent per-window hash lanes. Modes of --startup-overlap-slots:
0 = eager registration and synchronous retirement, unchanged;
1 = prior lazy registration, full early wave, deferred retirement;
2 = lazy registration, one early window, FIFO read admission and
synchronous retirement; 3 = as mode 2 with a full early wave.
The FIFO ticket is advanced even if reading throws. Authentication
and pinning occur outside the ordered I/O section; a source is never
uploaded before its authenticated window is ready. Deferred event
retirement is disabled for modes 2/3. Same bounded slots, full
integrity, no new compressed model data or RAX changes.

Worker: three balanced serial trials per route (-1 previous binary,
0 eager control, 2 and 3), same direct DMA and 192/768 MiB settings.
Require zero repeated bytes, direct upload accounting and observed
FIFO/registration behavior. Only a >=5% median gain against the
published executable plus exact generated token parity and three
functional answers admits the best of modes 2/3. RSP4 stores the
chosen mode. On rejection preserve the launcher. No automatic
retry; --version reports RPK2-ordered-ingress-v4.

## RPK2 progressive ingress v5

Mode 3 was qualified and published in run 49214214948 (586.163 ms
median, exact token parity). The local depth/chunk sweep found
approximately 577 ms for 8/8 MiB and 4/16 MiB, with no decisive
gain from larger queues. Retain depth8/chunk8 MiB and 192/768 MiB.

Mode 4 keeps FIFO window read order, lazy slot registration and
synchronous CUDA lease retirement. First use of a slot retains the
whole-window integrity barrier. A reused registered slot accepts exact
successful disk completions from the existing independent shard workers.
A shared bounded CPU verification pool accumulates each block's exact
completed extent and checks its RPK2 SHA-256 before publication. GPU
uploads and ordinary host consumers can consume contiguous verified
blocks before the rest of the window completes. No new pinned payload
buffers, staging copies, model data or RAX changes. An observed failed
raw batch aborts and drains rather than replay into potentially consumed
RAM. Existing non-progressive readers retain their buffered fallback.
Full window verification and CUDA event retirement are still required
before releasing a slot, and complete-base verification is mandatory
before generation. Counters report actual early GPU/host bytes, verified
blocks, CPU pool width and blocked time. Worker sum timings can overlap.

Qualification compares the exact published v4 executable with v5
mode 3 and mode 4 in three alternating trials. Require at least 5%
median improvement over both controls, full integrity, no repeated
reads, exact transfer accounting, actual early DMA and exact generated
token parity plus all three functional tests. RSP5 records mode 4
only on success; otherwise keep the published v4. This is concurrent
CPU verification and assembly preparation, multi-disk I/O and CUDA
transfer, not an early transformer execution or multi-GPU decoder.

## RPK2 progressive tuned v6

V5 four-worker qualification did not publish (559.526 vs 575.346 ms
median for the installed mode 3). Subsequent local single trials:
mode 3/4, four workers 583.615/627.708 ms, six workers
564.385/543.293 ms, eight workers 561.970/543.832 ms.
Reused pinned windows verified 214 blocks and up to 608,200,960
bytes were submitted to the GPU before their full window completed.
All six completed whole-base integrity with no repeated reads.

Qualify the current published executable at its four-worker
default against mode 3 and mode 4 at six and eight workers.
Three rotated trials per candidate, same 192/768 MiB windows and
8/8 MiB storage queues. Retain >=5% speedup over the installed
control and, for mode 4, >=5% over the equally tuned mode 3.
A faster mode 3 can independently qualify. Store the actual
winner as RSP6 (RSP5 fields followed by verification worker
count). RSP1-RSP5 remain readable. Explicit CLI flags override
the auto profile; absent verification count defaults to four.
Run the functional gate and exact generated-token comparison
using the actual selected auto profile before launcher replacement.
No new computation kernels, weight encodings, or decoder
placement changes. --version reports RPK2-progressive-tuned-v6.

## RPK2 parallel audit v7

V6 tuning did not publish: six-worker mode 4 measured 560.402 ms
median vs 571.204 ms installed; local best 526.411 ms, 622,902,016
early DMA bytes and 166.375 TPS. The first-prompt prefill measured
454.961 ms versus 32.3324 ms when warm. The original Whole audit
synchronizes and checks every selected projection serially, using
the actual first-row activation and GPU output and canonical CPU
matrix_project/matrix_row reference.

The runtime-only generated Whole adapter now accepts a bounded
--audit-workers 0..8 setting (0 = unchanged serial reference).
Allocate a small pinned snapshot slab and events while preparing
native assembly programs. On first observed operation, enqueue the
same input/output snapshots on the actual GGML compute stream,
before following nodes can reuse activation buffers. Independent
CPU workers wait on those events and run the unchanged canonical
reference and relative-L2 threshold 2e-4. All captured operations
must retire and pass before decode returns, logits are sampled or
text is emitted. Errors abort; leases survive until transfers and
reference jobs retire. No change to hash-bound encoder sources,
model weights, device placement or steady-state kernels.

Worker compares installed direct mode3/4 verification workers,
new mode4/6 verification workers with synchronous audit, and
new mode4/6 with 4/6/8 audit workers. Three rotated process trials
per route, exact generated token hash and model/audit byte parity.
Primary common metric is startup + context + first prefill; actual
request TTFT is additionally logged by v7. Require >=5% gain over
both installed and matched serial routes, >=160 decode TPS and
>=95% installed decode throughput, then all three functional
answers and exact token parity with the stored auto profile.
RSP7 extends RSP6 with audit worker count. Full early transformer
execution and multi-GPU placement remain separate. No 2x result
claimed until measured.

## RPK2 batched native v8

The local v7 audit passed all 20 projections with unchanged relative
L2 1.4244e-7. A 17-token test measured 534.633 ms startup, 106.281 ms
first prefill and 114.086 ms request TTFT, then 32.19 ms warm prefill.
The 27-token comparison improved first prefill from 499.055 to
129.234 ms. Warm decode remains approximately 155–166 TPS.

The fused-direct CUDA path previously issued two kernels for every
projection token, even during prompt prefill. --native-batch 1..16
(default 1) gives each token a disjoint LUT/output slice and uses
CUDA grid token dimensions. Same packed code indices, FMA order,
warp reduction, scales and per-column accumulation for each token.
Each matrix caps its expanded LUT allocation at 32 MiB or the
one-token requirement, whichever is larger; the existing aggregate
resident budget and actual free VRAM check remain authoritative.
Single-token decode still uses the original two-kernel sequence.
Counters report projection tokens, dispatched kernel pairs and
actual pairs avoided. RAX kernels/encoders are not imported.

--audit-split 1 partitions the canonical CPU reference at 2048-row
tile boundaries. Each task waits for the same recorded GPU snapshot
event, reads the same input, and accumulates all column tiles in
original order into an exclusive row band. Reduce in original row
order after every task passes. No nested worker pools, no relaxed
tolerance, no unverified token output. Mode 0 retains v7 behavior.

Compare installed auto profile, v8 batch1/split0, batch1/split1,
batch4/split1 and batch8/split1 in three rotated fresh-process
speed tests. Compare actual first prefill and warm prefill, launch
pairs, identical generated token hash, audit coverage and warmed
decode TPS. Require >=5% gain against installed and matched
controls, >=160 warmed decode TPS and >=95% matched decode rate,
then all three functional answers with exact token parity. RSP8
stores the selected batch and audit split. Earlier profiles remain
readable. No actual pre-residency transformer execution, new
accelerator placement, or demonstrated 2x steady-state decode.

## v8.1 — separate single-token decode and contention diagnostics

The local v8 build passed exact token parity with all eight batch/
audit configurations. Batch 16 reduced 411 native projection
dispatch pairs to 37. However, even batch 1 had 7.26–7.51 GB
device-wide free-memory delta and 60–66 TPS warm decode in several
runs, versus the earlier 2.44 GB and 155–166 TPS. Batch 16/split0
reached 155.326 TPS. Other GPU/CPU work was suspected; this is not
a controlled regression measurement. The v7/v8 qualification runs
were cancelled, so neither is published.

Keep original v7 CUDA kernel bodies and launch geometry for exactly
one token, including constructor warmup and ordinary decode. The
batched kernels are only used when multiple tokens are submitted.
The existing device-wide free-memory delta is explicitly labeled;
new counters sum native packed bytes and scratch allocation budgets,
not the total process-owned VRAM. Report nvidia-smi device utilization,
memory, clocks and temperature before each qualification trial and
afterward. Reject publication if idle readings are unavailable, show
over 20% GPU use, or memory use varies materially between trials.
This is a conservative contamination screen, not a guarantee of
exclusive GPU use; no other processes or workflows are stopped.

For a fair local A/B run, let any competing tasks complete, sample
nvidia-smi, and alternate --native-batch 1 and 16 with
--audit-split 0, then compare split 0/1 at a fixed batch. The
published launcher remains untouched unless qualification succeeds.

## v9 — shared multi-token workspace

Clean local v8.1 alternating trials (1,16,16,1,1,16) all met the
160 TPS decode target with identical token hashes and relative L2
1.4244e-7. Batch1 versus batch16 medians: startup 550.095/544.292
ms; cold prefill 115.250/111.959 ms; warm prefill 41.4106/36.3983
ms; warm decode 166.928/166.770 TPS. Native scratch 16,274,080 /
244,830,880 bytes; packed weights 137,991,344 bytes in both.
Batch16 dispatch pairs 37 versus 411. The earlier contention
regression did not reproduce. Automated v7/v8/v8.1 runs were
cancelled, so local results alone did not replace the launcher.

Opt-in --shared-batch-workspace 1 binds an arena to each Whole
during construction. Keep every original private one-token LUT,
but replace expanded per-matrix prefill LUTs with a single maximum
required capacity, at most 32 MiB. Arena growth is charged exactly
once to the aggregate budget. Freeze capacity before inference;
each matrix holds a strong reference. Multi-token launches hold
a host lease across both kernels and the retirement event. If
the stream changes, enqueue a wait on the previous event before
reuse. Reject independent stream capture in the shared route.
No extra events/locks on single-token decode. Original private
path remains selectable; default off unless qualified in RSP9.
At the observed model size, expected native scratch <=48.6 MiB
(16,274,080 bytes plus 32 MiB); actual hardware result unmeasured.

Qualify installed auto, batch1 private, batch16 private and batch16
shared, three alternating trials, eight audit workers, no row split.
Require >=50% scratch savings vs private batch16, >=5% total speedup
vs installed, >=5% warm-prefill gain vs batch1, <=5% total and warm
prefill regression vs private batch16, >=160 decode TPS and >=95%
of all controls. Retain GPU contention screen and exact token and
functional parity. RSP9 extends RSP8 with the shared flag. No model
reencoding, RAX merge, or pre-residency transformer execution.

### Native RCT HTTP and exact operation cache (initial integration)

roots-rct --package DIR --serve --port 18083 --selection gpu@auto+elastic+workers --gpu-layers N --ctx 1024 [qualified storage flags]

Set ROOTS_RESIDENT_API_KEY locally. The server exposes authenticated loopback /health, /props, /completion and /v1/completions. No Python process. The existing RCT package loader and RootsMap startup flags remain authoritative. The selection alias currently preserves fixed RCT placement and checks the owner floor before requests; it does not yet implement MoE-style elastic expert paging or enforce a finite pool cap. Health reports this explicitly. RCT exact operation memoization defaults to 256 MiB, can be overridden with ROOTS_RAX_OPERATION_MEMO_MIB (0 disables). It uses the shared indexed archive in ROOTS_RAX_PERSIST_DIR or LOCALAPPDATA/Roots/RaxCache. Only audited single-vector omitted RCT matmuls are eligible; exact activation bytes, immutable package identity and tensor geometry are verified. Initial host-staged lookup introduces ordered synchronization and is not the optimized GPU memo path. Benchmark qualification modes remain unchanged. KV persistence, ordinary dense GGML nodes, GPU conditional memo kernels, and dynamic placement integration are subsequent work. Graceful Ctrl+C exits the native listener and drains the archive. No Python launcher required.

Native plan replay: roots-rct --plan PATH/model.plan.json --serve --port 18083 . The local JSON is a data-only storage configuration; its executable path is never invoked. The selected package manifest hash and candidate contract are checked, the saved GPU UUID is selected before CUDA initialization, and all native payload verification still runs. A prior benchmark on another binary is not claimed as current qualification. Explicit CLI overrides follow plan flags. Finite GPU pool caps are rejected for the fixed RCT route; the floor is checked on every request. A first-prompt streaming plan cannot serve resident requests; choose a non-streaming plan.

The generic memo now uses the same stream-ordered CUDA predicate strategy as the routed RAX cache. For fused-direct RWM1 matrices and admitted dense RAX ordered/paired projections, an exact GPU lookup copies a prior result or gates the original LUT/quantization and projection kernels. No per-projection CPU synchronization. One mapped RAM table per loaded model, stable GGUF tensor IDs for ordinary admitted projections, separate compressed tensor IDs, full input-bit comparison, per-slot dirty flags, and the existing indexed persistence worker. Unsupported legacy/fused-graph, batched, routed, unaudited, or alternate-stream nodes execute normally. The RCT cache identity changes to v2. The old host-staged prototype is superseded. This still requires hardware qualification; no speed claim before measurement.

General RCT memo v3 adds full-logit cold/replay qualification before disk writes and optional full-sequence KV state using the same archive. The KV default is 1024 MiB, controlled by ROOTS_RAX_PROMPT_MEMO_MIB. To preserve the existing batch arithmetic, only complete 128-token prefixes before the final live batch are captured/restored. Prompts at or below 128 tokens therefore do not hit this KV path. Startup independently verifies exact logits after a full state restore; unsupported state formats disable KV only. The operation cache is enabled by default for native resident HTTP and interactive sessions, with qualification before serving user outputs. The fixed archive geometry and identity change with configured budgets. No cached response body, approximate activations, or sampled answer is replayed. The existing speed-test path remains cold for comparable route qualification.

### Dense workers + native HTTP + shared archive
The concurrent dense-worker integration is retained. Resident HTTP (--serve) and the distinct stdin protocol (--serve-native) default to --workers-auto 1 and use the shared owner policy, next-use pager and DMA workers on qualified dense tensor catalogs. Unsupported dense/MoE catalog layouts fall back before model allocation to the existing verified fixed RCT placement, with an explicit diagnostic; finite pool caps are not silently ignored. The pager hook is composed with the native operation memo hook, and KV restore qualification uses the same composed decode path. HTTP transport runs on separate network threads but all graph hooks, paging and cache operations execute on the original native model owner. Existing JSON plan storage flags and RPK integrity checks remain authoritative. Operation memo lookup remains exact even when an admitted RAX arithmetic route has a qualified relative-L2 tolerance versus stock. No Python dependency for --serve. No claim of paging or memo coverage on every model until runtime qualification.

Native HTTP compatibility: /completion returns content, token IDs, stop and telemetry; /v1/completions returns OpenAI text choices; /v1/chat/completions accepts text system/user/assistant history and renders the packaged Jinja template once. Formatted prompts parse special tokens without injecting an additional BOS. stream:true emits SSE incrementally, preserving complete UTF-8 sequences; the owner thread retains exclusive inference. Requests have status and generation metrics on stderr, and --log-content optionally logs the generated response (not prompts or keys). Start-RaxModelApi.ps1 -Plan launches the C++ listener directly; -LogContent enables response logging. The raw GGUF path is unchanged. For completed RAX admission with no eligible submissions or token parity mismatch, retire the context and fall back to RCT baseline; execution failures are still fatal. Quality comparison requires the identical underlying GGUF, tokenizer, prompt and generation settings; RCT's lossy encoded matrices are not guaranteed bit-identical to the original GGUF. Run scripts/Test-RctModelApi.ps1 against the already running service.

Native HTTP startup uses a four-token RAX admission (three decode samples), then a three-token cold/replay memo probe. Per-tensor audit output is summarized in HTTP mode. Long KV qualification is deferred until the first real prompt over 128 tokens; the original prefill batch boundaries and full-logit restore check are retained. The launcher prints a loading banner and prints the same Roots native model API URL as the GGUF service only once the HTTP accept loop is running. Health reports pending KV qualification separately. This does not change RCT weight arithmetic, DMA policy or archive layout. Short startup probes are not a comprehensive original-GGUF quality qualification.

Dense memo-aware paging: after admission, qualified single-vector projections with an immutable CUDA-mapped host alias are removed from the next-use VMM dependency plan. The combined hook isolates these nodes and invokes the RAX kernel with either its already published VRAM address or the mapped host alias. The GPU memo hit gates the projection before any weight read. Unqualified, batched and unmappable weights still use the original pager. Admission token parity and full-logit memo replay remain required. Per-request health/telemetry reports worker_dma_bytes, worker_prefetch_bytes, worker_evictions, worker_direct_gpu_sources and worker_direct_mapped_sources (source choices, not physical traffic or actual arithmetic counts on hits). HTTP JSON and SSE explicitly advertise UTF-8; resident HTTP prints a compact worker summary instead of the verbose pager diagnostic per request. No model weights or archive layout changed. The existing executable-based memo identity changes on rebuild.

A graph whose complete preflight has no page dependencies, whose native dispatch is ordered, and whose nonempty splits all use one backend may skip the per-window scheduler synchronization. The normal end-of-decode synchronization remains. Multi-backend or remapping graphs retain their conservative fences. worker_ordered_graphs counts the admitted no-remap fast path. No new numerical kernel or cache record format is introduced.

### Coverage-first dense compilation diagnostics
The native loader and HTTP health now report the original logical weight bytes, original bytes replaced, remaining stock weight bytes, archive bytes, actual native packed allocation, native scratch, coverage percentage and overall logical savings. These are not total VRAM consumption or physical transfer counters. Per-matrix archive ratio alone is not the model compression ratio.

For dense models, future compiler route selection should optimize the whole resident execution working set, rather than rank a fixed count of large matrices. For each tensor or group, retain a conventional quantized reference, the existing RWM1 sparse/dense residual candidate, and measured prepared direct execution candidates. Rank by saved execution bytes and actual cold latency subject to held-out quality, and account for packed allocations, LUT workspace, KV and device headroom before publication. Prefer shared activation preparation across Q/K/V and gate/up where numerically equivalent; retain different codebooks unless their exact identity or separately qualified joint training permits sharing. The 217-matrix package cap and current bounded all-or-half coverage fallback are limitations, not guarantees of full-model compilation. Expand only after native budget and quality qualification. Keep the existing memo-first mapped fallback for unsupported or uncached work. Repeated resident matrix microbenchmarks, exact memo hits and cold full-decoder throughput are distinct measurements.

### Resident-target compilation

Use `roots.cmd compile MODEL.gguf` (or `roots.exe compile MODEL.gguf`) for resident adaptive RCT compilation by default. `scripts/roots-model.py compile --model MODEL.gguf` uses the same defaults. Context defaults to 2048, qualification generation to 128 tokens, and worker count to 2. The default compiler selects all eligible projections, CUDA encoding, full qualification and the decode goal. `--resident-compile` remains accepted; `--legacy-compile` explicitly selects the previous compiler (including limited-matrix experiments and archive reuse). `prepare` and `optimize` retain their prior defaults unless `--resident-compile` is supplied. Use `roots.cmd compile --help` for overrides and `roots.cmd self-test` for the parser regression checks. This considers all eligible dense FFN and attention projections across layers (maximum 2048), calibrates with safe split placement, and tests the compressed model at full GPU placement. Adaptive RWM1 encoding chooses 2, 8, 16 or 64 residual corrections per block using activation error; independent decoder qualification remains mandatory. Existing RWM1 archives with 2 or 64 corrections remain readable. New intermediate rates require the updated runtime. A shared stream-ordered arena replaces per-matrix decode/prefill LUT allocations when shared batch is enabled. The target defaults to 9216 MiB for stock logical bytes plus actual packed and scratch allocations, and 25 t/s minimum decode on each of three novel prompts without any operation or KV memo. The compiler does not lower the quality thresholds or publish if the resident target or cold qualification fails. Compile results remain local and hardware-specific. For a standalone retest use roots-rct --plan PATH --cold-qualify --min-cold-tps 25 --tokens 128; this is a native executable test, not Python inference. Existing plans are unchanged and must be recompiled to change weights. No claim of achieving the target until the actual GPU tests pass.

Prepared LUT layout now shares exact dictionary/activation-slice tables inside a matrix, including compatible residual rates. The plan uses full dictionary byte equality, not hashes or approximate matching. Distinct dictionaries or input offsets remain separate. Telemetry reports unique tables, shared tables and single-token LUT bytes avoided; those counters describe planned scratch reduction, not measured speed. The resident encoder also balances calibration over four prompts and excludes the last quarter of activation samples from adaptive-rate Hessian fitting. Joint training across different matrices, cross-projection LUT fusion and native AOT specialization remain future work.

The published resident route retains its explicit storage route and --workers-auto 1, avoiding a different auto-discovered RootsMap at native replay. The cold admission requires the actual dense worker runtime and sufficient generated tokens per prompt. If no candidate meets the target, the compiler preserves all intermediate artifacts and prints the failed trial directory rather than publishing a misleading plan.
