# RAX 2 — reference-native execution prototype

Isolated extension of the compressed tensor branch. Existing RCT/RAX/RCP,
the qualified Spark package, loader, GGUF and worker are unchanged. This
prototype is not a drop-in replacement for llama.cpp or a full decoder.

## Build and run

Windows (Visual Studio 2022, CUDA installed for the optional GPU test):

    cmake -S native/rax-reference -B build/rax-reference -G "Visual Studio 17 2022" -A x64 -DROOTS_RAX_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
    cmake --build build/rax-reference --config Release --parallel 4
    ctest --test-dir build/rax-reference -C Release -V
    python native/rax-reference/gguf-sample.py "R:\models\llm\google_gemma-4-26B-A4B-it-Q4_K_M.gguf" --exe build/rax-reference/Release/rax-reference-check.exe

CPU only: omit the CUDA flags (or explicitly set ROOTS_RAX_CUDA=OFF).
Linux: omit the Visual Studio generator and -A x64; set CMAKE_BUILD_TYPE=Release.

## What is implemented

* RNR2 exact fixed-width local dictionaries for 8/16/32/64-bit words:
  only observed values, canonical IDs, arbitrary bit widths, constant
  zero-bit stream, raw fallback after accounting for dictionary bytes.
  Preserves float payloads, including NaNs and signed zero. Explicit
  finite FP32 mantissa/exponent extraction. No decimal conversion.
* Sparse method bank: intern exact signed 64-bit constants, compile checked
  add/sub/mul/shift once, execute cached method to return another ID
  without numerical arithmetic. Commutative keys are canonical. Compiled
  instructions can use a dense method handle for a single result-table read.
  Unprepared methods and overflow fail; no unbounded automatic cache growth.
* Exact vectors: four or eight signed int8 values per reference; choose
  packed versus literal representation. Reuse dot products across output
  rows for the same activation group. CPU chooses LUT where small and
  amortizable; CUDA LUT generation uses DP4A with parallel row reduction.
  New input = new LUT. No dense weight array needed by reference path.
* RNR2 checked little-endian word-bank archive: bounds, widths, valid IDs,
  distinct dictionary values, tail padding and FNV checksum. Header plus
  checksum adds 36 bytes. FNV is not cryptographic authentication.
  Matrix geometry is held by the caller, not in this word-bank archive.
* Real GGUF Q4_K execution: keep nibble IDs and packed scales/minima;
  build shared activation*ID results, reduce each 32-weight group, apply
  exact half-scale and affine correction. Compare to scalar evaluation
  on the same raw bytes with signed int8 activations. Preserves existing
  quantized representation, not original unquantized weights.
  Q4_K kernel here is CPU only, not a GGML backend. Actual scale/minimum
  fields and packed patterns also pass exact RNR2 archive round-trip tests.
* Local survey: at most two 256 KiB samples per supported GGUF type; counts
  and entropy for actual numbers, exponents, mantissas, scale fields and
  packed patterns. RNR2 estimates are field-local; exponent/mantissa
  figures are not combined model compression claims. Q4_K fixture
  limited to 256 rows x 4096 columns. No weight/activation payload uploaded.

## Qualification

One CTest suite builds and runs both CPU and GPU checks. Includes all
16-bit patterns, exact 32-bit special values, 64-bit extremes, constant
dictionaries, non-power-of-two widths, raw fallback, archive corruption
and invalid IDs, method cache hits/misses, checked arithmetic boundaries,
odd vector tails, negative inputs, different input versions, and CPU/GPU
integer parity. The GPU timed comparison uses the same packed original
int8 values and a native DP4A dense kernel (not an optimized vendor GEMM).
Includes LUT construction and row reduction; excludes compilation,
allocations and transfers. CPU baseline is scalar integer dot.
Both report results, not a forced speed win.

Q4_K includes a known scale/minimum layout fixture and scalar comparison.
Survey real models locally after CTest. No decoder logits, token rate,
full-model compression or quality claim is made. A lookup table is not
a substitute for arbitrary LLM behavior: novel activation values still
need arithmetic and reference patterns must encode the original model
(or pass a quality gate for lossy changes).

## Next integration boundary

Lower reference descriptors into existing RCT/RAC1 matrix plans only after
a measured win. Preserve the qualified hybrid and original GGUF.
Add shape-bound archive descriptors, versioned activation/cache identities,
GPU Q4_K backend and comparison with stock CUDA kernels. Then test actual
Spark/Gemma model coverage, logits and answers, and use existing RootsMap/
RCP1 transport for authenticated reference pages. Variable-length entropy
coding, learned predictors, tensor cores, cross-matrix reuse, KV compression,
remote execution and model-level scheduling are not implemented by this
standalone milestone.

## RAX 2.1 — format-specific planning and warp execution

The first qualification measured 5.27x scalar CPU speedup for eight-value references, but the original CUDA LUT route was slower than dense DP4A. Real Gemma Q4_K patterns were nearly all unique. Therefore storage and execution are separate choices. `weight-plan.py` tests exact whole-value dictionaries, base/delta, split sign/exponent/mantissa fields, and quant-block field layouts for 18 GGML types. RSP1 serializes the smallest candidate, includes field metadata and SHA-256 checksum, and verifies complete sampled byte equality. Literal fallback is always available; the SHA-256 checksum is not authentication. zlib is reported as an archive-only comparison, never selected as an executable layout. Samples are bounded, not whole-model estimates. RSP1 is a Python reference format; the CUDA kernels do not yet read RSP1 fields directly.

CUDA tests compare warp-per-row native DP4A to transposed lookup tables and fused shared-bank DP4A, with packed or byte-addressable IDs, for 4/8-value vectors. Timing includes per-activation LUT creation, excludes load/compilation, and accounts for resident weight bytes and scratch separately. Byte IDs are an intentional speed/space trade-off. Exact integer parity is required for every route, including odd tails and changing activations. No benchmark forces a speed win.

New Q8_0, Q4_K and Q6_K kernels consume the original GGUF packed bytes with signed int8 inputs, without dense weight expansion. Q4_K/Q6_K factor input sums into a shared preparation kernel. Synthetic and actual-model samples compare FP32 GPU outputs against independent scalar double accumulation with a cancellation-aware tolerance. The new kernels are not yet GGML backend replacements or measured token throughput. Q2_K/Q3_K/Q5_K and other listed types have tested byte-preserving storage planning and proposed native routes, not new GPU kernels. Unknown types are reported, not guessed.

    python native/rax-reference/weight-plan.py "R:\models\llm\google_gemma-4-26B-A4B-it-Q4_K_M.gguf" --gpu-exe build/rax-reference/Release/rax-optimized-gpu.exe

Run this once after the same configure/build/CTest commands above. The worker runs it on each available local model without modifying or uploading weights.

## RAX 2.2 — per-format packed execution tuning

The RTX 5080 qualification measured 8.139 us for fused eight-value packed references versus 9.173 us for native DP4A on a synthetic dictionary-compatible matrix. Actual Gemma 4 sampled Q4_K codes were almost all unique; exact storage savings were small. Prioritize its dominant actual formats instead of forcing vector dictionaries. RAX now implements the eight packed CUDA families Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q4_K/Q5_K/Q6_K. The five quantized formats found in the recorded Gemma inventory are all covered (99.7294% of known tensor bytes); FP32 is left to native floating point.

Each format is tested in three routes: group-serial with shared input sums (control), fused group execution with sums in registers, and a cooperative warp using four or eight lanes per integer dot group. All consume the same original packed bytes; no dense reconstruction, lossy conversion, or additional resident weight storage. Compare against double scalar audits for three changing signed int8 activations; known code layout fixtures also check legacy and K formats. Each route reports the median/min/max of three 40-iteration GPU-event timing windows, complete per-activation prep cost, scratch bytes and parity. Report a faster candidate only if the median is at least 3% below control. Selection is diagnostic, not a saved runtime profile; baseline is our packed route, not llama.cpp. It does not measure model logits, real activation quantization error, tokens/sec or cold loading.

The survey now samples up to 1024 rows x 4096 columns per type and rank category, including the first expert of rank-three/four tensors, in addition to bounded storage samples. Override with --gpu-rows 256 for comparison with the earlier microbench, or --gpu-rows 4096 for larger working sets. Every sample is temporary and local. Q2_K and Q3_K retain tested lossless storage planning but have no new CUDA kernels yet. No change to the working model runtime or installed package.

## RAX 2.3 — borrowed FP32 activation runtime

The larger real Gemma qualification favored fused group execution for Q4_K, Q5_K, Q5_0 and Q6_K; Q8_0 gains were small. A reusable CUDA static library (`roots-rax-runtime`) now accepts contiguous original GGUF packed weight buffers and FP32 input/output on a caller-owned stream. `rax-runtime.h` provides checked prepared shape/type/route descriptors, byte extents, non-overlapping output/scratch checks and a host-selected expert offset. Dispatch does not allocate, synchronize, copy activations or own model memory. The caller must provide valid device pointers, a matching CUDA context and stream lifetime. This is an experimental C++ API, not an exported stable ABI or an integrated GGML hook.

Three explicit activation routes:

- `fp32`: preserve FP32 input values, use the original packed numerical codes and affine group scales directly. Floating arithmetic is regrouped, not promised bit-identical to stock GGML.
- `digit8`: one signed int8 activation digit per group, with a shared FP32 scale and DP4A. This approximates activations, not weights.
- `digit8_residual`: an additional signed int8 residual at 1/128 of the first digit scale. The two dot products are fused; expected activation reconstruction resolution is about 128 times finer. Nonfinite or underflowing groups fall back to the FP32 calculation; no integer conversion of NaN/Inf. Supported inputs should produce finite outputs for qualification. No silent quantization in FP32 mode.

CTest adds a borrowed-stream runtime test for all eight existing packed CUDA formats. It checks malformed plans, extent and alias rejection, two expert matrices, changing activations, zero groups, activation reconstruction error and scalar double arithmetic parity. Q4_K also captures the full residual route in a CUDA Graph and replays it with changed inputs and expert offset. All tests use synthetic FP32 activations, even when actual local GGUF weights are sampled. Output error versus original FP32 input is reported separately from arithmetic error against the reconstructed input. No model-quality threshold, stock llama.cpp benchmark or TPS claim yet. Runtime timings include per-dispatch activation preparation but exclude transfers and compilation. No Q2_K/Q3_K compute path or full decoder integration yet.

    python native/rax-reference/weight-plan.py "R:\models\llm\google_gemma-4-26B-A4B-it-Q4_K_M.gguf" --gpu-exe build/rax-reference/Release/rax-optimized-gpu.exe --runtime-only --gpu-rows 4096

Use --runtime-only to avoid repeating the previous real-model int8 route benchmarks. Existing int8 tests and the working Spark model are unchanged. Next gate: capture real activations and compare model-level logits against the current stock backend before enabling a fast route in the host.


## RAX 2.4 — real decoder smoke qualification

The RAX 2.3 qualification passed all five tests. On the recorded Gemma
samples, the two-digit residual route was up to 3.22x faster than the
direct FP32 packed kernel, with projection relative L2 about 3e-5.
Those are not stock llama.cpp speedups. The next gate is the actual
decoder and real FP32 inputs.

Build the opt-in probe with the existing pinned clean llama.cpp b11960
checkout (worker default U:\llama-roots-stock):

    cmake -S native/roots-llama -B build/rax-live -G "Visual Studio 17 2022" -A x64 -DROOTS_LLAMA_SOURCE=U:/llama-roots-stock -DROOTS_LLAMA_CUDA=ON -DROOTS_LLAMA_VMM=ON -DROOTS_LLAMA_LIVE_GRAPH=ON -DROOTS_LLAMA_RAX_PROBE=ON -DCMAKE_CUDA_ARCHITECTURES=120
    cmake --build build/rax-live --config Release --target rax-live-probe --parallel 4
    build/rax-live/Release/rax-live-probe.exe "R:\models\llm\google_gemma-4-26B-A4B-it-Q4_K_M.gguf" 24 8

Arguments: model path, number of GPU layers (1..256, default 24), single
token decode steps per prompt (2..32, default 8), optional
--require-quality (nonzero if no candidate passes the smoke criterion).
Reduce GPU layers if the model/context does not fit; the 26B GGUF plus
runtime allocations may exceed a 16 GB GPU. Run Spark with a suitable
higher GPU-layer count separately. The test loads each model only once.

The probe runs stock prefill, then teacher-forced single-token decode
on two fixed prompts. It compares stock, stock with the same isolated
matvec windows, direct FP32 native replacement, and a mixed residual
route (FP32 for inputs narrower than 1024, otherwise two digits).
The native hook borrows the existing backend stream and original
resident weight/activation/output buffers, with bounded scratch;
no hidden host copies or allocation per dispatch. Unsupported or
nonresident tensors, prefill, all MUL_MAT_ID expert routing, attention
and other graph operations remain stock. Only contiguous CUDA0
quantized 2D single-token MUL_MAT nodes can be replaced. Stream changes
or active capture fall back to stock. No model mutation or installed
runtime change.

Warmup on each prompt audits up to eight rows per observed format using
actual model activations and independent GGML dequantization. Excludes
the first decode step (including audit and warmup) from timing.
Reports top1 agreement, mean KL, teacher NLL delta, logit error, measured
decode tokens/sec vs stock and vs windowed control, native call count,
source bytes dispatched (logical, not physical traffic), and remaining
stock MoE node count. The smoke threshold is 100% top1 agreement and
mean KL <= 1e-4 over the selected teacher tokens, not a full quality
benchmark or automatic production admission. Windowed control isolates
some scheduler fragmentation cost; timings include decode and
synchronization, not model loading or sampling. If no native projection
executes the probe fails rather than reporting a false speed win.
No generated text or private model contents are uploaded.

## RAX 2.5 — same-activation shadow and weight-type ablation

Live 2.4 measured Spark stock 162.13 t/s vs RAX residual 127.11 t/s (all 16 teacher top-1 tokens match, KL 0.001723), Gemma stock 26.46 t/s vs residual 27.43 t/s (75% agreement, KL 0.185973). Neither passed the smoke gate. FP32 failed too; mathematical dot accuracy is not proof of stock backend parity. Keep production disabled. Do not treat the low-memory partial-offload Gemma run as an all-GPU benchmark.

`rax-live-probe <model> <layers> <steps> --shadow` runs the existing stock graph windows and observes the first single-token decode after prefill. An optional scheduler after-stock observer runs before the next window reuses buffers. On identical resident FP32 input and original weight bytes it compares complete stock outputs with FP32, digit8 and digit8_residual outputs in private device scratch. It never writes the actual graph output. Independently dequantizes up to three source rows (first/middle/last) via pinned GGML and compares stock and native FP32 against double dot products. Reports aggregate relative L2 to stock, worst tensor, max absolute difference, and math-normalized errors by GGML type. Bounded to 512 observed nodes per prompt; skipped nodes are counted. The first two teacher tokens must have identical stock logits with shadow enabled. This is diagnostic, not timed inference.

`--diagnose` additionally replaces one observed quantized type at a time with the previous residual-mixed route; all other types and MoE operations remain stock. Each ablation is teacher-forced with the full existing decode step count; reports quality and end-to-end speed vs stock and all-windowed stock. A type passing this small independent trial is not automatically enabled and does not imply that combined types pass. No new CUDA kernels: this patch changes the host probe and scheduler observer only, so use the same incremental build. No model rewrite, saved policy, or production activation.

## RAX 2.6 — Q8_1 numerical compatibility policy

Same-activation shadow auditing validated 410 Gemma and 432 Spark projections without changing the stock logits. RAX FP32 normalized dot error was below 1e-7, but mathematical output does not reproduce the quantized backend. The pinned b11960 CUDA quantize_q8_1 and MMVQ vecdot formulas use 32-element activation groups, roundf (ties away from zero), half-rounded scale and original input sum. Q5_0 uses the latter for its offset subtraction; Q6_K shares each activation scale across two weight groups of 16. Q4_K/Q5_K instead use integer code sums in the affine correction. The new q8_1_compat route implements these numerical rules for Q5_0/Q8_0/Q4_K/Q5_K/Q6_K, retaining packed weights and a bounded 1.25 bytes/input-element workspace. It is not a promise of bit-identical floating reduction or identical behavior on unusual out-of-range input. Nonfinite/overflowing/underflowing preparation groups explicitly fall back to direct FP32. Unsupported types remain stock. Other runtime routes are unchanged.

Run `rax-live-probe.exe <model> <layers> 8 --compat` to audit the fourth route on the same real inputs, then run per-type and all-supported-type decoder replacements against the original stock teacher. This is diagnostic only; retain the original quality gate and report throughput versus stock. --shadow also includes the fourth route; --diagnose retains the prior residual ablations. No modifications to the pinned llama backend source or scheduler in this change; only the RAX runtime and probe need recompilation. Do not enable a route merely because its shadow error improves. The independent fused compressed RCT package is untouched.

## RAX 2.7 — ordered reduction qualification

RAX 2.6 passed all five tests and achieved 7.35e-8 to 1.40e-7 relative L2 against stock on Gemma's 410 shadow projections, and 1.10e-7 on Spark's 432. Yet combined decoder KL was 0.167634 (Gemma) and 0.00128924 (Spark); neither passed. Same-input projection accuracy is insufficient when rounding boundaries or expert selection can amplify tiny changes. The new `q8_1_ordered` candidate uses the generic NVIDIA b11960 unfused single-column MMVQ partial-dot mapping and four-warp summation schedule, with fast approximate activation division corresponding to the pinned backend's fast-math build. It targets RTX 5080-class generic NVIDIA dispatch, not every GGML architecture/fusion variant. It preserves previous modes. Finite unusual-input fallback is not intended to reproduce stock exactly. Compiler contraction/FTZ, different stock dispatch decisions, and downstream sensitivity can still prevent bit parity. The scalar fixture tests both policies. Shadow reports exact float bit counts and exact full projections for all five routes. `--ordered` additionally runs per-format and combined decoder qualification, with per-token KL and max logit difference, preserving the existing smoke gate. No production admission, no model rewrite, no new llama backend source or scheduler changes. Only the RAX runtime, standalone test, and probe are rebuilt.


### Avoid duplicate CUDA compilation between build trees

The standalone build already produces roots-rax-runtime.lib (Windows) or
libroots-rax-runtime.a (Unix). The opt-in live probe can link this archive
instead of compiling rax-runtime.cu a second time. Build both trees using
the same compiler/runtime ABI, CUDA toolkit, GPU architecture and build
configuration. Build the standalone runtime after pulling changes to its
sources or public headers; a stale archive is not automatically rebuilt
by the separate live tree.

For existing configured Windows Release builds:

    cmake --build build/rax-reference --config Release --target roots-rax-runtime --parallel 4
    $raxLib = (Resolve-Path 'build/rax-reference/Release/roots-rax-runtime.lib').Path
    cmake -S native/roots-llama -B build/rax-live "-DROOTS_LLAMA_RAX_RUNTIME_LIB=$raxLib"
    cmake --build build/rax-live --config Release --target rax-live-probe --parallel 4

Keep the existing CMake caches and build directories. The first
configuration with this option regenerates the probe project without its
CUDA translation unit. Subsequent host-only edits should compile C++ and
link, not compile the RAX runtime again. Kernel edits require rebuilding
the standalone archive once, followed by relinking the probe. Build the
standalone test executables as usual when running CTest. This does not
prevent real upstream CUDA dependency changes from triggering a rebuild,
and project-to-library progress messages alone do not indicate a compile.
Set ROOTS_LLAMA_RAX_RUNTIME_LIB to an empty value to return to the
self-contained probe build. Ordinary model-host targets are unchanged.


## RAX 2.8 — exact-shape hybrid policy qualification (host only)

Ordered RAX 2.7 matched every observed Q4_K and Q5_K projection bit
for bit (152 and 60 projections respectively) and each isolated
decoder ablation had zero KL and zero maximum logit difference.
The remaining formats and all-format combination failed. Do not
substitute them by default.

Run rax-live-probe <model> <gpu_layers> 16 --qualified to calibrate
on the two existing prompts and independently qualify the combined
allowlist on two new prompts. Admit only types with every observed
ordered projection bit-identical, and shapes observed at least
twice with exact outputs. Any skipped shadow projection conservatively
disables admission. If none qualifies (expected for the recorded
Spark Q8_0 run), report stock-only. Three paired rounds compare
stock, stock with the identical selected windows, and ordered RAX
with the exact shape allowlist. Demand bit-identical full decoder
logits and native coverage in all rounds, report median decode
TPS and a 3% speed gate. This is a bounded experiment, not a
general quality guarantee or a persisted model policy.

Count adjacent selected projections sharing the same input tensor
within a scheduler split. The count and workspace-byte sum are
opportunities for future shared activation preparation only; no
reuse is implemented or claimed. All CUDA kernels, headers, scheduler
and production host targets remain unchanged. If configured with
ROOTS_LLAMA_RAX_RUNTIME_LIB, rebuild only the C++ probe and relink
against the already qualified standalone archive.


## RAP1 — analytical execution planner

Stop selecting numerical policies by GPU sweeps. The latest combined
Q4_K/Q5_K validation completed two visible rounds with 16,777,216
bit-identical decoder logits, 736 adjacent shared-input opportunities
per 3392 native projections per round. Free VRAM was zero, so the
throughput observations are not useful for kernel optimization.

analytic-plan.py consumes the existing 18-format geometry table and
proves logical partial coverage and conservative accumulator widths
for all ten listed quant formats. Q2_K/Q3_K have proposed algebraic
schedules, not compiled or pinned-MMVQ-equivalent implementations.
Original-sum offsets are kept separate from integer sums. RAP1
describes packed storage, metadata, integer operations, partial-sum
reuse, 128-byte tile alignment and compulsory weight traffic for each
tensor. Only two previously qualified format types are marked as
candidates; all remaining types and stacked/MoE execution stay stock.
No hardware is queried, no kernel is run, no weights are read.
This is a method planning report, not a production execution format.

    python native/rax-reference/analytic-plan.py
    python native/rax-reference/analytic-plan.py --shape 12 2112 2816 --share 2
    python native/rax-reference/analytic-plan.py model.gguf --json model.rap1.json

Bandwidth is a user-supplied or example assumption, not measured
throughput. A memory traffic lower bound is not an execution time
prediction. The --share option is an assumed reuse factor, not a
graph-derived result. Expanded INT8 preserves code values and
metadata, but changes memory traffic. Do not select it solely from
the ratio if compute cost dominates. The integer proofs do not
establish floating-point reduction equivalence or decoder quality.
The method list describes intended lowering, not newly installed
GPU kernels. This change adds no CUDA sources or headers.


RAP1 also enumerates packed vs exact expanded INT8 code storage and,
where applicable, row-local vs shared integer partial sums. Reports the
nondominated alternatives in compulsory global bytes, integer dot4
count, logical extraction words, extra local sum traffic and workspace.
It will not select a fastest method solely from memory bandwidth.
Optional --dot4-gops, --extract-gwords, --local-gbps and --launch-us
supply a hypothetical resource profile; the minimum modeled cost
among enumerated alternatives is reported, not measured or guaranteed
runtime. A dot4 instruction denotes four integer multiply-accumulates,
not one scalar FLOP. Cost omits many secondary effects. Actual
execution requires lowering and qualification. A format candidate
does not apply to every shape: the tensor policy keeps non-observed
geometries and MoE on stock. This is not a cached production allowlist.


## RAX 2.9 — shared ordered affine execution

RAP1 recognized all 658 Gemma tensors, with all 18 format descriptors and
10 quantized integer proofs passing. The completed hybrid qualification
had 25,165,824 identical logits and zero KL across all three rounds.
10,176 native projections contained 2,208 adjacent preparation
opportunities. Zero reported free VRAM invalidates speed conclusions.

The q8_1_shared route implements the mathematically derived Q4_K/Q5_K
optimization. Prepare each 32-code activation group once; store four
signed 16-bit sums, each covering four adjacent codes and the four codes
16 lanes away. Each sum is in [-1016,1016]. The ordered dot kernel
substitutes this integer for two per-row DP4A sum operations, leaving
scale multiplications, minimum terms and floating reduction order
unchanged. The actual workspace is 48 bytes/32 activations (codes,
existing float2 metadata, four int16 sums); RAP1's compact 44-byte
estimate uses a hypothetical half2 metadata representation. No weight
expansion or model rewrite.

submit prepares and projects. submit_prepared skips preparation for a
shared-route plan using the same unmodified input, scratch, column count
and stream. The caller owns freshness. Live reuse is restricted to the
next exact scheduler node slot within a split, the same input tensor/data
and stream, with no intervening stock work; every dispatch consumes the
capability and every decode clears it. All other formats stay stock in
the shared policy. Existing ordered/compat routes unchanged.

The standalone runtime test checks the new partial sums independently
from the packed codes, exact bit parity to ordered on finite inputs,
new activation generations, expert offsets, read-only reuse and invalid
spans. The live --shared mode calibrates the existing ordered route and
then tests the new combined route on the held-out prompts with the same
windowed control. It uses one round instead of another three-round
sweep; exact decoder parity remains mandatory. Preparation launch and
reuse counts are actual submitted operations, not projected savings.
No production enablement. Timing under memory pressure is not valid.

One necessary CUDA library rebuild adds the new operation. Reuse that
archive in the existing live build (ROOTS_LLAMA_RAX_RUNTIME_LIB); no
upstream llama.cpp CUDA shader or scheduler changes. Rebuild the
standalone optimized test executable to include the new fixture.


## RAX 3.0 — paired packed-word execution

The RAX 2.9 shared live qualification passed with 4,194,304 identical
logits, zero KL, 304 reuses / 1,696 projections, and measured 19.7241
vs 19.3364 stock tokens/s in one round. The 2.005% speed difference
does not clear the 3% gate. This run had about 2.32 GB free after model
load. Do not infer total MoE speedup or sustained throughput from it.

The Q4_K/Q5_K ordered arithmetic uses pairs of neighboring groups.
Both groups read exactly the same nibble words; Q5_K also shares the
high-bit words. q8_1_paired loads each aligned 32-bit word once and
extracts both groups with separate shifts/masks, preserving integer
dot4 and floating accumulation order and the shared activation ABI.
Logical code-word reads per 256-weight block go from 64 to 32 (Q4_K)
and 128 to 64 (Q5_K). These are source-level counts, NOT measured
memory transactions; caches, broadcasts and compiler optimization can
already remove some redundancy. Weight storage and compulsory bytes
are unchanged. No model repacking, no dense expansion. Requires a
four-byte aligned base (all block strides and offsets are aligned).
The old shared and ordered routes are retained.

RAP1 adds exhaustive 524,288 byte/group cases, word-bit basis checks,
aligned extents and per-tensor logical read counts. The standalone
GPU fixture checks paired vs ordered output bits, same preparation
bytes, same-stream expert reuse and rejection of unaligned weights.
--paired uses the same ordered calibration and one held-out decoder
round as --shared, with the existing bitwise quality gate.
No scheduler or upstream CUDA edits. Only the RAX library and its
test/host consumers need rebuilding. This is a candidate, not a
production route or a guarantee of faster physical memory traffic.


## RAX 3.1 — resident routed expert primitive

The paired live decoder qualification passed all 4,194,304 logit bits,
with 304 preparation reuses and zero KL. Its 1.744% speed difference
versus stock is below the speed gate, and it was slower than the
matched-window control. Keep both verified dense candidates; do not
select paired as a universal winner.

prepare_routed / submit_routed introduce a single-token resident expert
projection for Q4_K/Q5_K, using the shared or paired ordered method.
Device int32 IDs select contiguous expert matrices in original routing
slot order. One activation vector broadcasts to every selected expert,
or one input vector per slot is used. One batched preparation launch
and one routed projection launch replace host loops. Each valid slot
reads only its selected packed matrix, without expansion; invalid IDs
write NaNs and a nonzero per-slot status before reading any expert
weights. The caller must check status after stream completion. Duplicate
IDs are supported without reordering or deduplication. All buffers are
borrowed, immutable inputs and disjoint outputs/scratch/status, with
checked canonical geometry and extent. No allocation, ID download,
implicit wait, weight paging or routing decision occurs inside submit.

The dedicated --routed-self-test uses 5 resident experts and 3 slots,
both input layouts, both methods, changed inputs and IDs, duplicates,
invalid IDs, malformed plans and overlap rejection. Compares every
valid output bit to the existing single-expert shared route. The
separate live GGML MUL_MAT_ID adapter is NOT implemented or qualified:
MoE stock may use a different reduction/fusion schedule. Existing
live probe and production paths are untouched. Q5_0/Q8_0 experts remain
stock until their stock numerical compatibility is solved.

RAP1 reports recognized rank-three named expert projections using the
model's explicit expert_count and expert_used_count metadata. It keeps
total stored bytes distinct from the top-k selected packed-byte
scenario; only matching metadata and tensor geometry are counted.
This is not a measurement of model traffic or a cache policy. The
next integration is a stock-shadow MoE adapter and residency planning,
not another dense-kernel sweep. One new RAX CUDA compile is necessary;
the upstream llama CUDA sources are unchanged.


## RAX 3.2 — live resident MoE shadow (host-only)

RAX 3.1 passed all eight routed self-test combinations. The Gemma
inventory reports 15,130,165,248 expert weight bytes and 945,635,328
selected bytes in its metadata top-k scenario, including 535,265,280
Q4_K selected bytes. Those are compulsory matrix extents, not measured
memory transactions or savings over stock.

The new rax-live-probe <model> <gpu_layers> 2 --moe-shadow mode
uses the existing scheduler observer and resident routed library.
Only first-token, CUDA0, contiguous MUL_MAT_ID with Q4_K/Q5_K,
one broadcast activation or one activation per selected slot, and
verified byte/stride/device ownership is eligible. All other shapes,
devices and formats remain stock and rejection reasons are reported.
Candidate outputs and status occupy private bounded scratch buffers.
Original weights, activations, routing IDs and graph output are never
modified by RAX. The diagnostic synchronizes and reads IDs and output
on the host after the stock window; this is not the production
execution path and does not measure speed.

Two prompts each compare ordinary stock, stock with identical selected
windows, and shadow with the same windows. Only the first decode token
is instrumented; continuation uses ordinary stock scheduling. Report
exact output bits per routed shape, selected and distinct expert
matrix byte extents, bounded per-tensor expert-hit counts, rejected
layouts, and full decoder bit parity against both controls.
No observed candidate means no qualification. Even exact shadows
only nominate shapes for future native substitution and held-out
decoder validation; the graph itself never receives a RAX output.
The small routing trace is not a stable expert popularity profile.
No CUDA source, CUDA headers, CMake or scheduler edits in this commit:
link the already compiled runtime archive, build only the host probe.


## RAX 3.3 — native routed MoE decoder qualification (host only)

The 3.2 Gemma shadow matched all 60 Q4_K routed gate/up projections
(675,840 output values), with eight distinct selected experts of 128,
and 1,048,576 identical decoder logits. Q5_0 and Q8_0 down projections
were deliberately rejected. The 60 observations were two first-token
projections per each of the 30 layers; the small trace does not
establish a long-term cache hit rate.

Use rax-live-probe <model> <layers> 8 --moe-native. Calibrate on the
existing two prompts, two tokens each; admit only fully bit-identical
routed shapes observed at least twice, and only if both stock controls
and all eligible observations match. The second stage uses two
different prompts, ordinary stock, stock with the exact same selected
windows for every decode token, and native routed substitution. Prefill,
routing, all unsupported types, and nonselected nodes remain stock.

The existing q8_1_shared resident routed primitive consumes original
device IDs and writes the graph output directly. Scratch is reused in
order on one borrowed backend stream. A separate bounded status arena
(32,768 uint32 slots) keeps every submitted slot's status until the
normal token synchronization. The diagnostic checks statuses with one
host read per token, not a host ID read or per-layer synchronization.
Stream changes, capture or capacity exhaustion fall back to stock and
invalidate qualification. Canonical spans and shape/ownership checks
are identical to shadow. No shape policy is saved or enabled globally.

The native gate requires full decoder logit bit equality, exact
matched-window stock control, complete matching shape coverage, every
submitted slot checked and zero fallback. Any native gate failure
returns exit 2. The original --moe-shadow behavior is unchanged.
Timing is one paired round and includes diagnostic status retirement,
so it is not a sustained production speed claim. No CUDA code, public
headers, scheduler or CMake changed; build the C++ probe against the
existing RAX archive. This is an opt-in resident integration, not a
paging or compressed-storage implementation.


## RAX 3.4 — measured router trace and analytical residency plan

RAX 3.3 passed 480 live native gate/up nodes (3840 selected slots),
4,194,304 bit-identical decoder logits, zero KL and zero fallback.
One paired round measured 19.7741 stock / 20.0246 matched-window /
20.4533 native tokens/s, a 3.435% difference vs stock. Keep the exact
route; do not infer a sustained speedup or the performance of paging.

Capture the actual ordered single-token expert IDs, including both
gate/up and down projections, across two stock prompt continuations:

    rax-live-probe model.gguf 20 32 --moe-trace gemma.rmt

This is a read-only stock diagnostic. It isolates each CPU or CUDA0
MUL_MAT_ID, synchronizes and reads IDs before the next node can reuse
the buffers. No RAX or paging output is installed. Complete stock
decoder bit parity, all observed CPU and CUDA0 nodes captured, no unsupported-device
MoE nodes, and at least one observation per token are required before
writing an RMT1 trace. The footer is mandatory. No CUDA change.
The trace contains tensor geometry, original graph tensor names,
ordered token groups and IDs, not device pointers. It identifies the
model by file extent and geometry only, NOT a content digest.
It is not a production identity or authenticated source manifest.

    python expert-cache-plan.py --self-test
    python expert-cache-plan.py model.gguf gemma.rmt --gpu-gib 10 --ram-gib 16 --link-gb-s 32 --storage-gb-s 12 --target-tps 160 --json gemma.rmp1.json

Use the same immutable model file. The CPU replay verifies every
record against the exact cataloged expert tensor shapes, byte extents,
and top-k metadata, rejects split GGUF and incomplete/duplicate
projections, and normalizes the known CPU/CUDA0 temporary-name decorations.
Each expert region starts at tensor file_offset + expert_id *
expert_bytes. Model data is not read. RMP1 contains source range
geometry and modeled counters, not live allocation handles or an
executable cache.

Independent RAM/device copies, whole-group admission, clean discard
without readback, and no eviction of active group members match the
existing tiered-residency contract. Variable-size regions are accounted
in bytes. Compare demand LRU to lazy pins chosen by frequency on the
first prompt, with both policies starting cold on the second prompt.
Pinned storage reserves a full maximum group of additional capacity.
A frequency-density greedy plan is not an integral knapsack optimum;
the selected held-out scenario is descriptive, not independent
generalization evidence or a deployment recommendation. No future
routing IDs influence the LRU replay or training pins. Full-trace LRU
carries the caches between prompts. Duplicated IDs share immutable
resident bytes but remain separate execution slots.

The GPU and RAM budgets are EXCLUSIVELY expert-cache payload, with
dense weights, KV, transient staging, scratch, alignment, provider
allocation overhead and leases excluded. These must be reserved
separately before a real allocation. Source read and GPU upload
counts are logical payloads, not physical bandwidth or disk reads.
The transfer-only ceiling assumes perfect overlap of the two links
and ignores all compute, graph and latency costs. Mean target-budget
pass is necessary but not sufficient for that TPS; per-token peak
budget checks are included. A short trace cannot establish future
locality, and changing prompts can change its results.

The Python synthetic test exercises cold misses, RAM repromotion,
clean discard, atomic budget rejection, byte conservation, normalized
trace names, duplicate IDs and truncated trace rejection. The next
step is attaching these ranges to real RootsMap/fabric leases and a
routed slot-address table. This commit implements neither DMA paging
nor compressed tensor admission. Existing --moe-native is unchanged;
reuse the already compiled RAX archive and build the C++ probe only.


### RAX 3.4.1 — mixed CPU/CUDA routing capture

The 20-layer Gemma run had 2432 CUDA MoE nodes, 1408 nodes on
other backends, zero skipped CUDA observations and all 16,777,216
decoder logits bit-identical. The original trace gate rejected this
partially offloaded model because it captured CUDA0 only.

Record CPU and CUDA0 nodes in the same ordered RMT1 stream. CPU
capture accepts bounded host-backed tensors (including pinned host
buffers) and reads IDs through the existing backend API after stock
execution. Native RAX ownership and numerical gates are unchanged.
Require matching per-backend counts on each prompt; unsupported
devices, skipped records, incomplete coverage or altered stock logits
still prevent publication. The replay keeps full GGUF catalog coverage
mandatory. It resolves known CPU/CUDA0 copy names and rejects unknown
or mismatched geometry. The trace describes hypothetical placement,
not actual GPU residency or DMA. No need to raise GPU layers or compile
any CUDA files. A missing trace now yields an actionable CLI error.


## RAX 3.5 — warm backing and real fabric-backed expert projection

The full mixed-backend routing capture passed 3840 observations and
16,777,216 identical stock logits. At 10 GiB of GPU expert payload
and 16 GiB of RAM, continuous LRU reported 124.423 MB/token of
uploads and source reads; cold held-out LRU reported 188.644 MB.
Trained pins did not help. The complete 15.13 GB expert catalog fits
the assumed RAM budget. Preloading it before decoding eliminates
modeled source misses; report its full startup payload separately.
These scenarios do not assert that RAM is physically pinned or that
the complete model can achieve 160 tokens/s.

The existing expert-cache-plan.py now reports warm-RAM scenarios if
the full catalog fits, and optionally exports an RFX1 bounded fixture:

    python native/rax-reference/expert-cache-plan.py model.gguf gemma.rmt --fabric-fixture gemma.rfx

The fixture uses original GGUF byte ranges and observed unique expert
IDs for one Q4_K/Q5_K tensor (default eight groups). No weight data is
copied by the exporter. It is a geometry-only local fixture, not a
content-authenticated source manifest.

    cmake --build build/rax-reference --config Release --target rax-fabric-check --parallel 4
    build/rax-reference/Release/rax-fabric-check.exe model.gguf gemma.rfx

The host-only executable connects the existing tiered_residency,
native_cuda_provider and native_cuda_engine to RAX. The primary CUDA
context is shared. Every selected region is admitted before execution,
borrowed only inside the scoped fabric callback, and retired before
lease release. Each group prepares one broadcast activation and
reuses it across separately allocated experts via submit_prepared.
No concatenation or device-to-device repacking. Compare all output
bits to separate original-file ordered dense execution on synthetic
activations. Cold, hot and clean-device-trim/RAM-repromotion phases
check source and actual provider-copy payloads; reference ingress is
excluded from these counters. The fixture's bounded working set fits
both tiers by design; no claim of full-model cache behavior or physical
disk bandwidth. Ordinary file reads into pinned RAM, then CUDA
promotion, not direct NVMe DMA. The owner queue is serialized.
The compiled CUDA runtime is unchanged; only a new C++ consumer is
built. A single address-table projection dispatch, live decode paging,
asynchronous promotion, and compressed sources remain follow-ons.


## RAX 3.6 — indirect resident expert address tables

RAX 3.5's real packed-weight fabric fixture passed cold, hot and
RAM repromotion with all 270,336 output values exact. Eight groups
of eight experts used 36 unique regions (80,289,792 bytes). The hot
phase uploaded zero weights; RAM repromotion read zero source bytes.
The full 64-token simulation also reported zero GPU evictions, so
predictive replacement is not the priority for that trace.

submit_routed_indirect uses a device-resident array of 16-byte
ExpertRegion descriptors, indexed by original logical expert ID.
A valid entry contains an already resident immutable packed device
address and length. Existing device routing IDs select these entries,
with the same slot order, broadcast/per-slot activations, integer
arithmetic and floating-point reduction schedule as the contiguous
routed kernel. One preparation launch and one projection launch
serve all selected experts. No weight copies or concatenation.

The table is a trusted, temporary fabric binding, not a serialized
pointer manifest. Host span validation checks its geometry and
nonaliasing of explicit buffers. Kernel guards invalid IDs, missing,
short, unaligned or arithmetically overflowing entries (status 1 or
2 and NaN output without reading the malformed region). Actual
allocation validity, generation, context and nonaliasing with
writable spans remain the trusted owner's responsibility. No arbitrary
device address is authenticated by the kernel.

The existing routed self-test now allocates each expert independently,
compares both indirect routes bitwise to contiguous outputs for both
input layouts (including duplicates and invalid IDs), and exercises
malformed entries and table bounds. The real GGUF fabric-check fixture
publishes the table only inside the existing use_many lease, executes
one routed group, clears its table on-stream and retires before release.
Cold/hot/repromotion use indirect execution, with an extra matched hot
per-expert loop control. Reports actual projection/preparation launch
counts, pointer/ID metadata bytes, table clears, and exact parity.
For eight groups and 128 logical experts, the table+IDs upload is
8*(128*16+8*4)=16,640 bytes; no extra packed weight payload. The
fixture remains serialized and uses synthetic activations with actual
GGUF weights and captured IDs. Its timing includes validation, metadata
publication and retirement; no inference throughput claim.

One RAX CUDA library rebuild is necessary to add the indirect address
operation. No upstream CUDA shaders, live scheduler, RootsMap or
production decoder paths changed. Reuse existing gemma.rfx.


### RAX 3.6.1 — stable fixture source handle

The previous generic "model changed during fixture" combined initial
RFX/GGUF size mismatch and subsequent file modification checks. Keep
the extent and last-write checks, but report the exact failure.
On Windows use one persistent buffered read-only handle with read-only
sharing (deny ordinary write/delete opens); query size and last-write
time on that handle, not a freshly reopened pathname. Conflicting
writers fail with an OS sharing error. No direct IO into device memory.
The CPU-only source regression covers wrong extent, range bounds,
persistent seeks and Windows writer denial (or changed size detection
on the portable fallback). This is not a cryptographic content check;
the caller must still provide the original immutable model. No
CUDA, runtime ABI, or RFX format changes. Reuse the original fixture
and rebuild only rax-fabric-check and optionally the source test.


### RAX 3.6.2 — coalesced pinned submission packets

3.6.1 passed all 360,448 values and all four fabric phases. Indirect
hot timing was 2.6033 ms versus 1.8586 ms for the matched loop
(40.1% slower in that run), despite 8 rather than 64 projection
launches. Do not select the indirect route solely by launch count.
The prior timed path used a synchronous activation upload/default
stream retirement, two metadata uploads, a separate status read,
output read and compute-stream synchronization.

Use a persistent pinned ingress packet [activation | table | IDs]
and a persistent pinned egress packet [outputs | status]. Both hot
controls now issue one asynchronous HtoD and one DtoH on their
existing compute stream, with one explicit retirement per group.
The loop uses only the activation/output prefixes. The indirect
route retains its table invalidation memset and status guard. All
weight addresses remain within the original fabric lease; no weight
copies, numerical changes, CUDA source edits or ABI changes. The
packet sizes, contiguous extents, plan geometry and operation counts
are checked. Status is validated before output is accepted. Reference
ingress remains outside phase timing. The fixture remains synchronous
at the group boundary; this is not pipelined live decoder paging.

For the eight groups of eight, the indirect path previously made
24 logical HtoD copy calls and 16 DtoH copy calls in timed callbacks;
now it makes eight of each, with the same total payload and eight
explicit stream retirements rather than activation-default plus
compute-stream retirement. The new loop control uses the same
pinned staging/retirement policy. Report actual wall time; reduced
submission calls are not proof of a speedup. Use the existing RFX
and build only the host rax-fabric-check target.


## RAX 3.7 — event-ordered expert transfer/compute replay

RAX 3.6.2 passed all 360,448 exact values. Its pinned-packet
indirect hot phase measured 1.9869 ms, versus 2.5393 ms for the
matched loop. This is a single fixture measurement, not a universal
route selection or a full-model speed result.

    rax-fabric-check model.gguf gemma.rfx --pipeline

The optional replay runs after the original cold/hot/repromotion
checks. It trims device residency and holds the bounded, already
warm RAM working set in one existing fabric use_many lease. It
allocates one temporary device region per distinct observed expert,
within the same trimmed device payload budget. These are scratch
promotion destinations, not adopted cache entries. Each expert is
uploaded exactly once per phase on its first use. Independently
allocated weights are never concatenated. Both phases use identical
regions, input packets, original expert IDs, RAX routed operations
and reference outputs. Only cross-stream ordering changes.

Use a nonblocking transfer stream and the existing compute stream.
Two device ingress slots alternate; each group has a distinct pinned
host input and result packet (64 MiB total diagnostic cap). Compute
waits for the group's upload-complete event. Serial control blocks
the next transfer until the previous group's result retires.
Overlapped scheduling waits only for the previous consumer of the
same ingress slot (g-2). First-use weight copies are FIFO and never
overwrite a weight within a phase. The existing workspace and
egress device packet are shared on the ordered compute stream.
Clear device tables before recording slot retirement. Both streams
retire before any lease or allocation is released, even on error.

Report actual CUDA upload payload, copy calls, exact results,
wall time, GPU timeline and intersection of HtoD submission
intervals with preparation/projection intervals. A nonzero
intersection indicates overlapping event intervals, not direct
hardware occupancy counters. Speed or overlap is not a correctness
gate. This is a real CUDA transfer replay of a known independent
sequence, with synthetic activations. No live future routing
prediction, asynchronous cache adoption, NVMe DMA, decoder paging
or compressed-source integration. No upstream CUDA, RAX CUDA,
headers or ABI changes: build only rax-fabric-check.


## RAX 3.8 — first live omitted-weight MoE paging experiment

3.7 passed 540,672 exact output values. The matched replay moved
80,289,792 bytes in each phase, with 5.5064 vs 2.7024 ms wall time
and 3.92106 vs 2.65747 ms event timeline. 0.374976 ms of timeline
overlap was observed. This is not a prediction of live autoregressive
overlap: future router IDs are not yet known during actual decoding.

    rax-live-probe model.gguf 20 8 --moe-page blk.29.ffn_gate_up_exps.weight

Explicitly select ONE exact Q4_K [2816,1408,128] gate/up tensor
whose original graph consumer is on CUDA0. Metadata is read from
the actual single GGUF, not the previous trace. Preserve the original
dense RCT omission spec (experts defaults to 1); allow the declared
rank-three Q4_K ops=4 case to reserve an unbacked virtual buffer
and skip original loader reads. The scheduler permits only
MUL_MAT_ID src0 for that rank-three omitted source, still rejects
cross-backend copies, views, unexpected consumers and all stock
execution of omitted weights. The hook validates exact geometry,
zero original physical backing and original device ID/input/output
extents. A stock decode without hook must fail closed.

Run ordinary stock and matched single-node-window stock first,
using tokenwise prompt prefill and two prompts, then release the
original model before loading the omitted candidate. All controls
use the same tokenwise prefill, so every projection is single-token.
Compare every prompt and teacher-forced continuation logit, not
only the final generated token. Fail on any non-exact stock control
or decoder output, or missing selected-node coverage.

Read the actual current eight IDs after retiring prior GPU work.
Deduplicate residency requests, preserve original execution slots,
admit the complete selected set through the existing immutable
tiered fabric (64 MiB device payload; one tensor's packed bytes
RAM budget). Promote only missing experts, publish temporary table
under lease, use original device activation and IDs to write the
GGML output through submit_routed_indirect. Clear table and check
status before retirement/lease release. Cache persists across both
prompts. Stock has no original omitted tensor allocation in this
candidate; cache uses separate bounded payload. Report loader
omitted/skip bytes, measured free-memory deltas, actual source
reads/promotions/hits/evictions, and exact logits. No fallback to
unbacked stock. Timing includes serial routing/leases/status reads.

This deliberately narrow integration uses real live router decisions,
not replay or oracle future IDs. No batched prefill, asynchronous
adoption, compressed source, or production route. The existing C++
loader/scheduler generated files must recompile, but RAX and upstream
CUDA source files are unchanged. Use the existing RAX runtime library.


## RAX 3.9 — shared expert cache and trace-derived sizing

3.8 passed 8,388,608 identical logits, 32 actual paged projections
and deliberate no-hook rejection. The 285,474,816-byte tensor was
omitted. The 64 MiB cache held 30 experts; 73 distinct experts were
read, 109 promotions occurred, and 79 evictions. Stock 19.8498 vs
paged 16.4331 tokens/s. This sequence's no-eviction footprint was
162,809,856 bytes (156 MiB rounded up).

    python expert-cache-plan.py model.gguf gemma.rmt --page-range 26-29
    rax-live-probe model.gguf 20 8 --moe-page "26-29@768+warm"

The planner validates the complete RMT1 catalog, then restricts the
replay to exact Q4_K gate/up tensors in the inclusive layer range.
It reports the union of (tensor, expert ID) regions, the exact
no-eviction payload bound for that captured sequence, and rounded
MiB. Without an explicit GPU budget the scoped replay uses that
rounded footprint. No future-routing or GPU placement guarantee.

Range syntax FIRST-LAST@GPU_MiB[+warm] selects up to 32 tensors with
one shared payload cap below total omitted bytes. The legacy single
tensor name still defaults to 64 MiB; tensor-name@MiB[+warm] also
works. The actual stock control validates direct CUDA0 placement
and exactly one selected projection per tensor per token before
omission. No CPU/copied weight or unsupported geometry is admitted.
The RAM budget is total selected packed bytes, allocated lazily by
default; +warm preloads it into pinned RAM before trial execution.
Preload time and bytes are separate from subsequent source traffic;
warm mode requires no later source misses. GPU cache remains demand
driven. Both prompt contexts share residency. All omission, exact
logit and no-hook checks remain mandatory.

Persistent pinned address-table and status buffers replace pageable
metadata staging. Report router wait, owner lease wall time,
consumer time and retired promotion time (nested measurements; not
additive). Cache execution still waits at each live routing boundary.
Minimum 256 MiB extra free GPU headroom is checked before trial
contexts; it is not a guarantee of actual KV/allocator capacity.
Warm preload can consume substantial pinned RAM. No CUDA, loader,
scheduler, public ABI or RAX archive changes; rebuild the host probe
only. No production policy or compressed/async live paging yet.


## RAX 4.0 — mapped backing with token-boundary expert admission

3.9 passed four shared-cache tensors, 128 live nodes and 8,388,608
exact logits. Warm RAM removed all trial source reads, and 269 distinct
experts occupied 599,943,168 bytes with zero evictions. Stock 19.5015,
matched-window 9.37638, paged 10.7448 tokens/s. Cache churn is no longer
the measured issue; graph windows and serialized dispatch are expensive.

    rax-live-probe model.gguf 20 8 --moe-page "26-29@768+mapped"

The opt-in mapped route uses the existing immutable pinned RAM backing
and one exclusive fabric owner lease for both prompt contexts. Require
CUDA UVA and mapped host support; query each pinned allocation's actual
device alias using cuMemHostGetDevicePointer. Allocate a bounded
pre-sized device pool of whole expert slots (round down the specified
payload cap). All logical expert table entries are valid from startup,
pointing to their original packed RAM weights. The pool is scratch
owned by the lease, not adopted into the ordinary tiered residency
cache. All allocation and address lifetimes end after device retirement.

Use the existing exact indirect RAX primitive on the borrowed GGML
compute stream, with persistent per-layer tables and shared ordered
workspace. Capture IDs in a small device packet before graph allocator
reuse; store per-slot kernel status in the same packet. No CPU ID
read, owner queue round trip, weight promotion, table publication or
host wait in the native graph callback. Require one ordered CUDA
stream and no capture. Every valid ID has backing, so this is not
speculative execution with unbacked misses. Check all status and ID
values once at the token boundary after normal llama synchronization.

After each token, promote distinct experts just selected from mapped
RAM into unused pool slots, publishing the updated complete table
once on the transfer stream after all copies. Append-only: no future
trace/oracle, eviction, overwrite, or missing-region fallback. Once
full, remaining experts continue to use mapped RAM. Same exact
single-token prompt/continuation parity, per-layer coverage, original
omission, stock guard and matched-window controls as 3.9. Report
actual explicit copy bytes, populated vs allocated pool, GPU versus
mapped-host slots, token audit and promotion timing, and per-prompt
TPS. The mapped-host selected byte count is logical weight payload,
not physical PCIe traffic. Direct GPU loads from system RAM can be
much slower than bulk DMA, especially in the first prompt; promotion
and audit still retire between tokens. The graph-window overhead
remains. This experiment is not automatic production selection,
unified-memory migration, disk DMA, or overlapped live paging.
The original +warm mode is retained. No CUDA kernels, loader,
scheduler or RAX ABI changed; rebuild only the host probe.


## RAX 4.1 — nonblocking token-boundary publication

4.0 passed 8,388,608 exact decoder logits on four gate/up tensors.
Mapped execution was 18.06 t/s versus 20.2782 stock and 20.477
matched-window stock, up from 10.7448 t/s in the prior serial-demand
run. The 269 distinct experts were promoted once, with 755 GPU
slots, 269 mapped-host slots and zero evictions. The allocated pool
saved 336,771,072 bytes of original packed payload. The mapped
route's 22.1739 ms token-boundary promotion time over 32 tokens is
not the entire remaining performance gap.

    rax-live-probe model.gguf 20 8 --moe-page "26-29@768+async"

The new opt-in +async route keeps the same immutable mapped host
backing and append-only device pool, but has two device address
tables. The transfer stream writes only unused device slots and
then uploads the complete new inactive table. Record a ready event
after those copies. The host may publish the new table only between
retired decoder tokens and only when the event is complete. A busy
transfer never forces the next token to wait: the active table is
still valid, including mapped RAM for every missing expert. GPU
slot hit accounting uses the table that actually executed the
token, not the eventual table. One batch may be in flight; requests
that arrive meanwhile are deduplicated and queued within the
unreserved slot capacity. No address updates or overwrite during
a token, no future router prediction, no evictions. Reuse pinned
table staging only after its prior transfer event retires.
The +mapped route uses the same implementation but synchronously
retires every promotion batch as a control.

Final report drains already-submitted work before releasing the
lease, without issuing artificial final queued promotions. Report
published batches, pending-at-entry/finish counts, unsubmitted
requests, GPU transfer event interval sum and final drain time.
Pending-at-entry is a scheduling observation, not measured
copy-engine/compute overlap; concurrent CUDA work and mapped RAM
reads may contend for PCIe or be implicitly serialized by the
backend. Speed improvement is not assumed. No per-projection host
wait added; token-boundary status audit remains synchronous.
The final drain is outside trial decode timing and separately
reported. Same stock guard and exact-logit/per-layer coverage.
No new CUDA code or loader/scheduler changes; rebuild host probe.


## RAX 4.2 — worker-backed offload and demand-ranked backfill

4.1 passed 8,388,608 exact logits, 18.8474 tokens/s vs 20.5914
stock, with 2.3946 ms host promotion service time vs 22.1739 ms
in the prior synchronous run. Eight tokens entered with pending
promotion; physical copy/compute overlap was not measured.

    rax-live-probe model.gguf 20 8 --moe-page "26-29@768+workers"
    rax-live-probe model.gguf 24 8 --moe-page "16-29@1536~20+workers"

The worker route retains the exact Q4_K gate/up restriction and
immutable host fallback. It allocates one fabric-owned pinned slab
per selected tensor instead of 128 separate allocations per tensor.
Four bounded CPU readers (independent persistent read-only handles)
fill nonoverlapping eight-expert ranges, under one fabric write
lease. Join all readers and verify exact byte/count coverage before
publishing any mapped device aliases. Keep the slabs alive under
the read lease through decoding; each entry uses its actual slab
device alias plus checked byte offset. No extra full payload copy.
Two nonblocking CUDA copy queues fill disjoint unused slots.
A fan-in event orders both lanes before publishing the inactive
table. These are two submission queues, not two guaranteed physical
HtoD engines. Rank queued observed misses by demand; append-only
backfill into free slots, no eviction, no future IDs, no speculative
unobserved expert uploads. Direct mapped reads remain available.

Optional ~REFERENCE_LAYERS explicitly permits a higher-offload
diagnostic without loading a full stock model at that higher
placement. Ordinary lower-offload stock provides teacher tokens
and cross-placement logits. Run a synchronous mapped control at
the higher placement on the same omitted model and backing, then
the worker route with the same pool reset. Check exact parity
against that control separately. It is NOT a stock reference at
the higher placement. Cross-placement differences can arise from
CPU versus CUDA arithmetic/attention. Do not relax the original
exact-stock gate: if cross-placement logits differ, report
not_qualified even if the same-placement comparison passes.
No higher-offload speed or memory-fit guarantee; allocation and
actual placement checks remain mandatory. Flash Attention may
still be disabled for partial CPU offload. This is local file
worker staging, not multi-disk RootsMap or remote mesh worker
integration. Worker preload completes before decoding; GPU
backfill is asynchronous during decoding. No CUDA code, loader,
scheduler or ABI changes; rebuild the C++ probe only.


## RAX 4.3 — retained loading and execution API

The worker route in 4.2 reached 23.4673 tokens/s at 24 requested GPU
layers, versus 20.594 at the 20-layer stock reference. It was exact
against the mapped control at the higher placement, but not against
the 20-layer stock model (KL 0.149692); production admission remains
disabled. The independent stock CUDA projection oracle now copies
one complete original Q4_K expert tensor at a time into a reusable
ordinary GGML buffer, using the actual live input and IDs. It
executes GGML's own CUDA graph node on an independent backend,
then retires before graph continuation. It does not allocate a full
higher-offload stock model. The probe retains its strict original
cross-placement parity gate and reports placement drift separately.

The shared live-moe-runtime.h, live-runtime-common.h,
model-runtime-api.h and WorkerBacking are the native loading and
execution layer, used by both rax-live-probe and roots-rax-host.
The host owns one omitted-weight model, one context, one immutable
packed RAM backing and a versioned GPU pool. Before readiness, two
short fixed prompts and one continuation each must match independent
stock CUDA projections bit-for-bit at the actual placement. This
limited admission test is not full-model or general quality proof.

    roots-rax-host model.gguf 24 512 20 24 "16-29@auto+workers"

@auto admits the largest whole-expert pool that fits the selected
packed tensors, measured free VRAM after model/context allocation,
and local owner caps/reserve. @8192 is an explicit 8 GiB upper cap,
not an additional 8 GiB on top of model allocations. A zero-sized
pool is legal (mapped RAM execution); a fully resident selected
pool is also legal. The default free-memory floor matches Astro's
1500 MiB setting; leave an additional 64 MiB for adapter allocations.
ROOTS_RAX_GPU_CAP_MIB (auto or 0..65536) and
ROOTS_RAX_VRAM_FLOOR_MIB configure the local profile. Trusted local
owner code can also supply ROOTS_RAX_AXON_CAP_MIB and
ROOTS_RAX_AXON_FLOOR_MIB; they may only restrict the profile.
ROOTS_RAX_RUNTIME_RULE may name an owner-controlled local file:
RAXP1 <cap_mib_or_auto> <floor_mib>. Re-read at safe request/status
boundaries; malformed configured files fail closed. An owner can
shrink the pool to zero without freeing the model or rereading the
packed slabs. A substantial budget increase can recreate the pool;
clean GPU copies are discarded and demand backfilled again. If the
core model alone violates the floor, refuse inference; unloading the
core model is still the supervising owner's responsibility.
There is no remote Axon rule protocol or automatic approval here.

Four source readers, original packed Q4_K pinned host slabs, mapped
fallback, persistent per-layer tables, two transfer queues,
demand-ranked append-only backfill, exact IDs/status auditing and
asynchronous publication all use the same underlying execution API.
No FP32 expansion of unused weights. No new CUDA kernel compilation
when using the prebuilt archive. GPU eviction/replacement in a full
pool is not implemented beyond safe whole-pool policy resize.


### Start the retained loopback API

The existing native HTTP adapter accepts --backend rax, using the
shared C++ model runtime (not a new model per request). A local key
is mandatory; it is inherited through the environment, never a URL
or argument. The API accepts text or token IDs at /completion and
a nonstreaming greedy subset of /v1/completions. GET /health and
/props expose actual packed RAM, device pool capacity, published
residency, exact startup logit count and policy. No chat template,
remote model loading, arbitrary device memory RPC, or automatic
remote Axon grant. Status checks at idle boundaries apply owner
caps even without completion requests. When the whole selected
catalog fits, idle backfill fills otherwise unused slots in
bounded batches; capped append-only pools retain slots for observed
demand. A pool resize retains all original packed RAM slabs.
The native decoder remains single-request and single-token prefill.

    cmake --build build/rax-live --config Release --target roots-rax-host rax-live-probe --parallel 4
    $env:ROOTS_RESIDENT_API_KEY = [guid]::NewGuid().ToString('N')
    .\scripts\Start-RaxModelApi.ps1 -Model $model -Selection "16-29@auto+workers" -GpuLayers 24

For a model owned by normal Roots desktop startup instead, configure
ROOTS_RAX_MODEL, ROOTS_RAX_SELECTION and ROOTS_RAX_GPU_LAYERS, then
launch.cmd. The optional API is supervised by ManagedModelProcess
in the ordinary desktop host, separately from its PLaMo service.
No unconditional model download, no automatic replacement of PLaMo,
and no unmanaged detached process. A failing numerical admission
or native child fails the explicitly requested startup.

Only the tested Q4_K gate/up layout is implemented in the RAX
paging API. Existing RootsMap/RCT/dense model routes retain their
separate adapters; they do not yet share this native session,
and an RCT-compressed expert source has not been qualified. No
whole-model production qualification is implied by the startup
stock projection comparison.


### RAX 4.3.1 — stable runtime pool admission

The first 24-layer retained API run passed independent stock CUDA
projection qualification (2,621,440 exact logits), but subsequent
VRAM reconciliation repeatedly allocated the original maximum after
requesting a smaller pool. The replacement epoch now takes the
requested target as a binding upper bound and intersects it with a
fresh free-memory plan. Recheck pressure after qualification and
before readiness. A shrink leaves additional headroom if free
memory, rather than an explicit cap, is the limiting constraint.
Repeated reductions for a pending command reach zero-pool mapped
execution instead of exiting. A zero pool retains the immutable
packed RAM slabs, model and context. The host still returns pressure
and refuses inference if the core model violates the owner floor.
Growth requires a 60-second post-resize cooldown and five seconds
of sustained sufficient headroom; ordinary small changes are
ignored. These heuristics mitigate variable driver free-memory
estimates; they are not a hard system-wide VRAM reservation.
Python cleanup no longer masks native exit with a Windows pipe
close error. No CUDA kernel or RAX archive changes.


### RAX 4.3.2 — standalone credentials and exit diagnosis

The standalone Windows launcher defaults to a per-user, per-port
DPAPI-encrypted key in LocalAppData\Roots\RaxApi. It does not reuse
an unrelated terminal's environment key. Start with -RotateKey
after stopping the old service to replace a previously exposed key.
Use Get-RaxModelApiHeaders.ps1 (assign its output to a variable,
do not print it) in any shell under the same Windows user. Use
-Port for nondefault ports. Explicit -EnvironmentKey retains the
old owner-managed environment workflow, also used by normal Roots
managed startup. A missing -Model uses ROOTS_RAX_MODEL in the
current shell if configured; no automatic model discovery.
The launcher rejects an occupied port without terminating its
owner; the HTTP adapter binds before launching the native model.
This local credential is not an Axon authentication mechanism.

The native exit diagnostic now includes child PID, decimal and
32-bit hexadecimal exit status and last native record name. Log
native phase records immediately (not completion bodies), and log
pool retirement and release boundaries. CUDA retirement errors
are printed before the existing fail-closed abort. These diagnostics
do not claim to repair an unidentified native crash. No changes
to CUDA kernels, numerical admission, or the resize policy.


### RAX 4.3.3 — prompt formatting and full continuation qualification

The raw text completion for "Explain how gravity works." returned
repetitive fragments despite successful short startup qualification.
The existing native API was intentionally a raw greedy completion
interface and did not apply an instruction template. This does not
establish the cause of the repetition: a local merge, model/tokenizer,
placement, KV/reset, or longer sequence regression remains possible.

POST /completion supports prompt_mode raw (default, unchanged),
chat (one user turn with an assistant-generation marker through
llama_chat_apply_template using the model's embedded template), and
formatted (already serialized prompt, parse special tokens). Chat
requires the embedded template to be recognized by the pinned
llama.cpp built-in renderer; this is not a full Jinja implementation.
Return a specific error instead of inventing a format for an unknown
template. Formatted tokenization adds a required BOS only if absent
and does not append an automatic EOS. Explicit token IDs remain
unformatted. /props advertises built-in template support. Greedy
sampling is unchanged; no penalty hides repetition.

For an independent local diagnostic, stop the existing model service
and use the same host executable:

    roots-rax-host model.gguf 24 512 20 24 "16-29@auto+workers" --verify-completion 64 raw "Explain how gravity works."

This runs the real shared generation function with a stock CUDA
projection oracle using one temporary original packed tensor (no
resident GPU pool), then twice with the mapped worker route and
reset contexts. Compare bitwise logits only while the actual fed
token prefixes match. Require identical generated tokens, stop
state, decoded content and all expected logits. Report first differing
input position, compared logit count, and the local hex result bodies.
Bound the diagnostic to 64 predictions and 128 total positions; it
can transfer many GB for the independent reference. Change raw to
chat to test the built-in chat format if supported. Every reset
checks that the sequence has no remaining positions. No change to
quantization, CUDA arithmetic, or runtime admission. A passing
comparison rules out differences in the tested replaced projection
path, not a shared loader/tokenizer/model issue. It does not prove
semantic answer quality or the correctness of an unknown local merge.


### RAX 4.3.4 — shared embedded Jinja chat rendering

The pinned public llama_chat_apply_template helper rejected the
Gemma 4 embedded template. Use the existing RCT native-chat-template
renderer instead, through a small C++17 CPU adapter linked to the
same pinned Jinja sources. No hard-coded Gemma turn delimiters,
external tokenizer, model download or Python Transformers dependency.
The model's own template receives a single user message, an
assistant-generation request, an empty tool catalog and the
existing renderer's nonthinking options. Special tokens are parsed
by the native vocabulary. The raw, already-formatted and explicit
token-ID modes are unchanged.

At startup, rax_chat_template_probe reports whether a short public
sample rendered/tokenized successfully, with a bounded diagnostic on
failure. Status exposes chat_template_backend=pinned_jinja and the
cached sample result. Request-specific render errors do not echo
user text or silently fall back to raw completion. This uses the
actual pinned Jinja implementation, which may still reject some
templates or Jinja features. A successful render does not establish
generation quality. The existing --verify-completion diagnostic is
retained for full continuation parity. No changes to CUDA kernels,
model placement, worker backing, or residency. The RAX host build
may compile the shared CPU Jinja library for the first time.


### RAX 4.4 — demand-adaptive retained expert backfill

The resident API's embedded Jinja renderer produced coherent, repeated
greedy answers. The reported warm request reached 29.3786 tokens/s
vs 26.552 on the first request, with lower prefill time. Cache benefit
cannot be isolated from those timings alone.

The normal +workers policy remains append-only. Opt in to +adaptive
to allow the shared model API to replace cold resident experts once
the pool is full:

    Start-RaxModelApi.ps1 -Model model.gguf -Selection "16-29@auto+adaptive" -GpuLayers 24

Adaptive mode uses the existing workers, immutable packed RAM slabs,
two async transfer queues, and auto budget. Each completed request
updates decaying demand counts (previous heat / 2 + current request
observations). At a retired request or later idle boundary, rank
missing experts against cold residents; replace at most 32, requiring
at least two counts of estimated benefit. Do not use future IDs.
If either transfer queue's previous batch has not retired, defer.
First publish the victim entries' RAM aliases in the inactive device
table and retire that metadata upload. ONLY THEN release/reuse the
victims' physical slots. The ordinary two-queue promotion and ready
event publish the replacements asynchronously. No kernel can read
an overwritten slot through an old published address table. The
small demotion metadata copy waits only between requests. No
replacement inside a token or request, no additional VRAM pool,
no source-file reload. The slot ledger validates ownership and
conservation; promotion byte counts remain cumulative after eviction.
The new policy is experimental and opt-in; CPU ranking/ledger tests
do not validate actual GPU retirement or a throughput benefit.

Both +workers and +adaptive now return per-request expert_slots,
expert_gpu_slots, expert_mapped_slots, expert_gpu_hit_rate,
expert_upload_bytes (submitted, not physical PCIe traffic),
expert_evictions, expert_pool_bytes, expert_populated_bytes (published
at reply), and backfill_ms. The submitted byte count may include
boundary admissions for the next request; it excludes submissions
during idle polls. /props includes cumulative epoch counters.
The stock continuation diagnostic exercises the same request lifecycle
in each mapped pass. No CUDA code or packed arithmetic changes.


### RAX 4.5 — retained RAM-ready groups and prepared operation memo

    Start-RaxModelApi.ps1 -Model model.gguf -Selection "16-29@auto+ready" -GpuLayers 24

The +ready retained API mode extends +adaptive. Original Q4_K
slabs, validated logical Fabric bindings and immutable RAX projection
plans remain ready for the lifetime of the loaded model. Clean GPU
copies retire to the existing packed RAM aliases, without a D2H
weight copy or disk reload. The actual graph still validates tensor
ownership/geometry and executes the actual router's ordered IDs.
No cached numerical projection results.

Keep a bounded layer-local access-group memo (128-bit membership
mask; up to 64 groups per layer) and decaying expert heat outside the
GPU pool. Count only successfully audited actual IDs in real requests,
not qualification prompts. Group equality is unordered membership for
access only; duplicates still count in per-expert demand. At request
retirement, update the profile and choose the hottest fitting set,
ordered by previously observed co-access. Retain that profile across
pool destruction, including mapped-only epochs. At idle and request
entry, submit up to 64 previously observed missing experts into
unused slots, using the existing asynchronous publication protocol.
Never evict to satisfy a prefetch guess. Full-pool replacement
continues to use the existing observed-demand policy. No future
routing oracle or override. No request text or activations stored.
The group profile lives only in this loaded model's process.

Request telemetry includes ready_group_lookups, ready_group_hits,
ready_group_hit_rate and ready_prefetch_bytes (explicit submitted
weight bytes within the request, not physical PCIe traffic).
Group hits mean repeated access sets, not skipped operations.
/props reports lifetime group counts and retired experts, plus
epoch-local ready prefetch bytes, ram_ready_bytes and prepared
projection plan count. The exact CPU group profile has its own
boundedness, identity, ranking and cross-epoch tests.

This is an execution-ready **exact packed Q4_K** RAM tier, not an
RCT-RVQ/DICT re-encoding. Existing RCT compiled-image and RCP1
lossless transfer representations have different execution layouts.
Replacing these expert weights with them requires a format-aware
reader and independent arithmetic qualification. Do not silently
requantize or store an unused second copy and claim compression.
The lossless packed ready catalog is the current qualified source
for the native execution path. No CUDA rebuild or numerical change.
Repeated activation results would require exact input/operation
identity, not just matching expert membership; not implemented here.


### RAX 4.6 — opt-in exact prompt-operation memo

4.5 successfully retained the observed expert access profile across a
zero-VRAM epoch and restored a 1,025-slot pool. Repeated generation
was coherent with 99.01% GPU slot hits and zero submitted weight
copies during the request; this excludes earlier idle refill copies.

Set ROOTS_RAX_PROMPT_MEMO_MIB=64 (0 or unset disables)
before starting the retained model API. The optional process-local
single checkpoint stores exact prompt-prefix token IDs and the full
native sequence state in RAM, including both base and sliding-window
KV. It is scoped to the same loaded model and retained context, with
no files, cross-model sharing, cached answer or sampled output. The
snapshot persists across expert pool resize. Always leave at least
one prompt token to evaluate live and regenerate logits. Longer
prompts can reuse the checkpoint only on exact token-prefix equality.
Save before the last prompt token. If state size exceeds the byte
limit, do not cache it. On incomplete restore, clear/reset and
disable memoization rather than continuing with partial state.

Before enabling this feature, replay a fixed public prefix and
compare two restored continuation positions bitwise against the
existing independent stock-projection teacher. If the optional
qualification fails, leave ordinary execution enabled without memo.
This is a limited startup test, not a proof for arbitrary lengths.
The existing --verify-completion diagnostic compares a cold mapped
pass with all reference logits, then a second pass with any reused
prefix explicitly excluded from the compared positions. Require the
same generated tokens/content and exact suffix logits. No output
memo, approximation, CUDA code or changed expert weights.

Telemetry distinguishes logical prompt count from actually executed
and restored prompt tokens, checkpoint bytes, save/restore time,
and lifetime memo hits. Prefill includes checkpoint costs. Expert
slot/group counts include only actually executed operations.
Actual performance and CUDA/KV restore parity must be measured.
RCT re-encoding and exact activation-result caching remain separate.


### RAX 4.7 — GPU suffix and incremental expert pool

    Start-RaxModelApi.ps1 -Model model.gguf -Selection "gpu@auto+elastic" -GpuLayers 30

The gpu selector reads GGUF architecture and block count, selecting
the supported Q4_K gate/up geometry within the requested suffix.
Actual CUDA placement and every node's coverage still must qualify.
For this 30-layer Gemma catalog, all 30 gate/up tensors can be
selected when requesting 30 GPU layers. This is not a proof that
all remaining weights/KV fit, or that changed placement matches a
lower-offload model. Startup fails closed if the actual model or
projection qualification fails.

+elastic extends +ready. A retained executor owns bounded CUDA
segments (up to 64 expert slots each) within the shared Fabric RAM
lease. Grow appends segments; shrink demotes only owners of removed
suffix segments, publishes their RAM aliases, retires table upload,
then releases those segments. All retained slot addresses and both
device table buffers survive. Discard queued/unsubmitted hints,
drain prior submitted promotions, preserve learned group/operation
memo and prompt checkpoint. Shrink can round below target by at
most one segment; allocation pressure stops growth at admitted
capacity. The resource policy still decides all limits, and rechecks
actual free memory. Existing modes retain whole-pool resize.
This is not a new global Fabric allocation API: the exclusive
trusted executor owns private CUDA segments under its RAM lease.
No CUDA kernel changes in this step.


### RAX 4.8 — lossless compact RAM-ready backing

+compact extends +elastic. Use the existing RCP1 transfer assembly
with optional reversible Q4_K word-plane layout. Encode one layer at
a time with four source/codec workers, keep only an actually smaller
encoded expert or its exact raw fallback in pinned RAM. Verify every
encoded expert by full CPU roundtrip before publication. No lossy
RVQ/DICT conversion and no second full expanded catalog. The
independent stock projection oracle reconstructs at most one original
tensor in its scratch when needed. Original source reads and stored
RAM bytes are distinct measurements.

The CUDA adapter directly reads the mapped RCP1 representation into
a bounded eight-expert materialization buffer for actual selected
compressed misses, then calls the existing qualified raw arithmetic.
Duplicate IDs share the first selected staging range. Promotion
expands directly into the destination GPU slot; both copy queues
retire and an error flag is checked before table publication.
GPU-resident weights and raw RAM entries continue to use original
Q4_K. When there are no compressed entries, the normal indirect
projection is unchanged. This is staged lossless compressed-RAM
execution, NOT fused arithmetic on RVQ/DICT codes. It may produce
little or no compression on high-entropy quantized weights; startup
reports compressed expert count and actual savings. No physical
traffic or performance claim. Rebuild roots-rax-runtime once for the
new CUDA materialization functions.


### RAX 4.9 — exact activation-result memo

Set ROOTS_RAX_OPERATION_MEMO_MIB=256 (unset/0 disables).
Requires +ready, +elastic or +compact. Allocate one bounded mapped
pinned-RAM record area under the same retained Fabric owner, split
by immutable model tensor. Each record contains exact FP32 activation
bits, ordered router IDs and original FP32 projection output. A hash
only selects a candidate record; compare every key word before reuse.
Never infer equality from group membership, approximate activations,
or the hash alone. Records are process-local and may contain sensitive
activation data; no disk persistence or mesh sharing.

A CUDA lookup kernel on the borrowed ordered decoder stream copies a
hit's result; the prepared activation and routed projection kernels
return early, without reading expert weights. On miss run the same
qualified arithmetic, optionally materializing RCP1 sources, then
publish a record only after valid status and materialization checks.
Use system-visible writes before the valid flag; the entire model
session is single-threaded for decode. No per-projection host wait.
Kernel dispatch still occurs on hits; speed depends on hit rate and
mapped-memory costs. The startup qualification repeats an exact
one-token input and compares all output logits against independent
stock projections, requiring every selected node to hit on the second
pass. Failure is fail-closed for the opt-in mode. The cache survives
expert-pool resizing with its RAM backing.

Telemetry splits logical selected expert slots into GPU, mapped RAM,
and memo-reused slots. expert_gpu_hit_rate is over executed weight
slots only; expert_executed_slots and expert_memo_slots are explicit.
operation_memo_hits/lookups are projection-node counts. Group memo
still observes actual router IDs even on operation hits. Prompt
checkpoint reuse is separate. This does not cache complete answers,
change sampling, or promise faster novel-token decode. Recompile the
RAX runtime archive; no upstream GGML CUDA rebuild required.


### Validation commands for 4.7–4.9

Rebuild the standalone roots-rax-runtime archive and relink the
retained host/probe against it. Do not rebuild the upstream GGML
CUDA archive merely for these extensions. The CPU tests exercise
the slot ledger, lossless RCP reader/codec, and exact memo keys.
The opt-in rax-ready-extensions-gpu fixture checks mapped RCP
expansion, raw versus compact routed output, actual memo hits,
activation/ordered-ID changes under a forced single-record
collision, duplicate routing IDs, and failure to publish corrupt
compact input. It does not need a model file.

    cmake --build build/rax-reference --config Release --target roots-rax-runtime rax-ready-extensions-gpu --parallel 4
    build/rax-reference/Release/rax-ready-extensions-gpu.exe

Then relink roots-rax-host, first try gpu@auto+elastic at 30 GPU
layers with operation memo unset, then enable the memo, then
+compact. This isolates placement, resizing, memo and representation.


### RAX hybrid elastic workers

Use `gpu@auto+elastic+workers` (or `gpu@auto+workers+elastic`).
Plain +workers and +elastic remain controls. The hybrid retains the
four read workers, two asynchronous transfer lanes, retained RAM and
elastic GPU segments, and request-level ready group profile. In addition,
every 16 retired tokens it can replace up to eight cold GPU experts
with repeatedly observed current-request experts, using decayed recent
executed demand plus historical heat. At most 64 online replacements
per request, in addition to the original request-boundary policy.
No speculative IDs, no activation values or output persistence.
No replacement while compute or a previous promotion is in flight.
Demotion publishes mapped RAM aliases before slot reuse; both DMA lanes
retire before new GPU addresses become visible. Existing resource limits
and resize admission remain authoritative. Operation memo hits do not
train the online executed-demand score.

Status/report: elastic_workers=yes, online_worker_batches,
online_worker_replacements. Compare against +workers and +elastic
on the same diverse prompts, same VRAM budget and memo settings.
This is a bounded experimental scheduling policy, not a performance
guarantee or an additional host-thread pool. The existing fixed
32-expert request-boundary policy remains for historical adaptation.


### RAX multi-prompt checkpoint memo

The retained API now uses a byte-bounded LRU of exact prefix
snapshots instead of replacing the only previous checkpoint. Set
ROOTS_RAX_PROMPT_MEMO_MIB=256 for a multi-question experiment. Actual state sizes determine how many entries fit.
Longest exact token prefix wins, always leaving a live token to
regenerate logits. No cached answers, approximate matches, disk
persistence or generated continuation states. Capture/restore uses the
same full sequence state and existing numerical startup qualification.
Allocation is bounded by aggregate vector payload capacities; container
metadata is additional. Invalid/partial snapshots are not published;
restore failure still clears/disables memo and resets the decoder.
Status adds prompt_memo_entries and prompt_memo_evictions.
The original single-snapshot Memo remains a tested building block.
Operation-result memo is separately controlled by
ROOTS_RAX_OPERATION_MEMO_MIB; do not infer its hit rate from prefix hits.

Native fusion timing log now also includes per-check means; the legacy
split_projection_ms and fused_ms values are sums of valid comparisons
and split timings exclude preparation. The program cache key changes
when the implementation digest changes, so an initial recompile after
this build is expected.


### RAX interleaved elastic worker scheduling

Hybrid mode now bounds each DMA submission to 32 expert weights;
partial queue publication lets subsequent tokens use completed
promotions while remaining batches are in flight. Demotion uses
a dedicated pinned table staging allocation and CUDA event instead
of a blocking host stream synchronization. The borrowed decoder
stream waits on the metadata event only; both copy lanes are ordered
after it. Publication of the new GPU aliases still waits for both
lanes. Previous compute must retire before any victim is reused.
Resize and shutdown retain their existing retirement requirements.

Online and boundary replacements share a score and a 25% relative
gain threshold (minimum eight score units). Protect admissions from
reverse replacement within the request. Online batches vary between
4 and 16 based on recent mapped vs GPU executed slots; total online
cap remains 64. The existing 32 boundary cap remains. No new
background CPU threads are added; four startup I/O workers and
two nonblocking CUDA transfer lanes remain. Logs expose
async_demotion_batches and compute_demotion_event_waits, which count
event dependencies, not measured hardware overlap. Plain workers
and elastic paths remain matched controls. No change to owner VRAM
floor or pool admission rules.


### Memo capacity and associative reuse

The 512-record ceiling and fixed 512/256 MiB operation/prompt limits
are removed, including the HTTP completion validation ceiling and
64-entry checkpoint cap. Owners specify actual RAM budgets in MiB
using ROOTS_RAX_OPERATION_MEMO_MIB and ROOTS_RAX_PROMPT_MEMO_MIB.
Zero/unset disables. Numeric overflow, addressable extent and allocator
limits still apply. Do not allocate more pinned RAM than the machine
can spare: expert backing alone consumes roughly 8 GiB for the 30
selected Gemma gate/up tensors. No automatic unbounded allocation.

Operation records now use four-way buckets, with empty ways preferred
and a deterministic victim on overflow, plus a nonzero sampled
fingerprint to avoid most full mapped-RAM key comparisons on a miss.
Every hit still compares the complete exact activation and ordered
expert IDs. Model-local weights are immutable, no approximate output
reuse or disk persistence. Check the per-request hit rate and
end-to-end performance; genuinely novel activations will miss.
Example: 4096 MiB operation and 1024 MiB prompt budgets if sufficient
physical RAM is available. Existing 256 MiB configuration remains
valid but will not retain a full 15-question decode cycle.


### Persistent memo and cross-layer routing prediction (experimental Windows host)

Opt in with ROOTS_RAX_PERSIST_DIR pointing to a private local directory.
ROOTS_RAX_CROSS_LAYER_PREDICT=1 enables advisory adjacent-layer routing
prediction in +elastic+workers mode. Both are independent opt-ins.
Cache identity binds the full GGUF and statically linked host executable
SHA256, selection, context, thread counts, placement, operation table
geometry, device UUID, CUDA versions and native dispatch settings.
The model identity scan is an additional full model read at startup.
A rebuild or configuration change deliberately selects a new directory.

The background writer receives only copied retired operation records.
Each record uses its fixed table slot on disk with a torn-write checksum;
no full 8 GiB snapshot per request. Up to 32 MiB of dirty records are
staged per request/idle poll, with 64 MiB total queued/in-flight payload.
Graceful epoch retirement drains dirty records and writes retained KV
checkpoints and expert profiles; abrupt termination may lose unflushed
records. KV blobs are individually written and atomically replaced, with
old files pruned to the configured KV budget. Checkpoints larger than
the staging limit are not persisted. Operation file size is bounded by
the configured slot count and record size. The cache is not encrypted
or authenticated; use only a trusted owner-local directory, never
import another user's cache. The lock prevents simultaneous Windows
writers to a model directory. Integrity checks detect accidental
corruption, not malicious modification. Persistence does not replace
startup qualification, and does not guarantee every prior record remains.

The profile retains expert heat and adjacent-layer transition counts
(not individual co-access group masks). The predictor uses the last
retired token's upstream route to score likely later layers of the
next token, adding a small bonus to the existing online promotion
ranking. It uses the same two DMA lanes and replacement limits; no
extra graph synchronization or change to actual router IDs. Counters
predicted_promotions, predicted_useful and predicted_late track
prediction-assisted promotions and first subsequent executed uses.
These are not isolated causal speedups. Benchmark unseen prompts
with exact memo disabled to measure prediction independently.


The HTTP parent gives a persistent child its own Windows process group
and allows up to 300 seconds for an explicit quit/drain (rather than
the original five-second termination deadline). A forced kill, closing
the console or power loss can still lose unflushed work. Saved record
counters count successful writes, not a power-loss durability guarantee.
Use the existing Ctrl+C graceful server shutdown. The final native
rax_persistent_cache_shutdown=flushed record indicates writer drain.
Predictive prefetch bytes are counted when the DMA submission actually
occurs, not when an admission is queued. CPU restart/torn-record and
profile regression: ctest -R "rax-persistent-memo|rax-ready-groups".


### Unified RAX indexed archive v1

The persistent store now creates one model.rax in its compatibility
directory. No separate memo, KV, profile or lock files are written.
The little-endian header contains explicit offsets, dimensions and
a checksum. Operation slot N has a direct index entry and payload
address. Variable-length KV records carry indexed keys, generation,
length and payload checksum; two bounded banks permit compaction
without overwriting the committed bank. Startup reads the index
headers and validates payloads before loading them. Expert profile
has two generation-stamped copies. Only one writer can open the
archive. The Windows backend uses native 64-bit offsets, requests
sparse-file support and calls FlushFileBuffers; POSIX uses
pread/pwrite/fsync. Logical file size includes reserved address
ranges and may exceed actual allocated disk blocks. KV space uses
two banks each of the configured checkpoint budget. Operation data
is updated in place; torn records become misses, not recovered results.
Flushed counters report successful OS flushes, not absolute guarantees
against hardware power-loss behavior. The archive is trusted local
storage and is not encrypted/authenticated.

This format is a cache package, not yet a self-executing model. The
directory can evolve to carry model weights, executable sections,
execution graph, ABI and entry-point metadata. No GGUF or compiled
kernel is embedded yet. Old multi-file caches are left untouched:
the existing full host binary compatibility fingerprint intentionally
changes on rebuild, so there is no unsafe automatic import.

The v1 header embeds the 64-character compatibility SHA256 and original
GGUF byte length. The identity must match even if the archive was
renamed or copied into another directory. The identity is still
computed against an externally supplied GGUF and host executable;
this does not make the cache executable without those dependencies.

### Stable numerical compatibility identity

For Windows builds using the separately built static RAX runtime, the host
now hashes the actual linked llama, GGML CPU/CUDA and RAX libraries, selected
host arithmetic/state contracts, compiler settings and routed dispatch body.
The model key also retains full model contents, hardware/driver, context,
selection and memo geometry checks. Host-only archive or API changes need
not invalidate the cache. Bump the resident-sequence ABI on semantic changes
to sequence state/reset/capture/restore/decode; bump the routed ABI for
changes to the exact operation binding contract not covered by the digest.
Library rebuilds may still conservatively change identity, even if outputs
are identical. Builds without the verified static library inventory keep
the full executable identity fallback. This one-time identity policy change
starts a new cache; do not import older archives without exact compatibility.

### Model package increment: embedded GGUF and declarative entry point

Use rax-package.py inspect, pack and run. Pack requires a closed indexed
cache, the original GGUF and an explicit JSON launch recipe. It creates a
new file, preserving the original cache. The GGUF is appended at a page-
aligned address beyond the entire mutable archive bound. The package
stores a checksummed section directory and SHA256 digests of the recipe
and embedded model. Run verifies and stages the model into a temporary
GGUF, then uses the existing trusted Windows API launcher and the package
itself as the writable cache. The native host rejects mismatched model,
numerical identity, geometry and configuration rather than silently
starting cold. A package is still owner-local trusted data, not signed
code; never run a package from an untrusted source. This is not direct
GGUF loading from an offset, does not embed compiled CUBINs or a runtime,
and requires the compatible installed host. Staging temporarily needs
space for the entire GGUF. The original archive is not deleted or migrated.


Example launch recipe for the existing Gemma benchmark (all values,
including native-cache/fusion switches, must match the cache's original
configuration):

    {"selection":"gpu@auto+elastic+workers","gpu_layers":30,"context":512,
     "threads":20,"threads_batch":24,"operation_memo_mib":8192,
     "prompt_memo_mib":1024,"prediction":true,"native_cache":true,"native_fusion":true}

Save it as recipe.json. After graceful shutdown:

    python native/rax-reference/rax-package.py pack --cache CACHE/model.rax --gguf MODEL.gguf --output MODEL.rax --recipe recipe.json
    python native/rax-reference/rax-package.py inspect MODEL.rax
    python native/rax-reference/rax-package.py run MODEL.rax --exe build/rax-live/Release/roots-rax-host.exe --staging-dir R:/

The pack command does not overwrite existing output or migrate incompatible
archives. An archive produced by an older whole-host identity is not
compatible with the new stable numerical identity. Verify the same
model/configuration on an ordinary restart before packaging. A launch
recipe's switches must have been explicitly set to 0 or 1 on the source
server (default/unset has a distinct key). Use a trusted local package.
Test the binary packaging path with python native/rax-reference/rax-package-check.py
or ctest -R rax-package. The synthetic test is not inference qualification.
