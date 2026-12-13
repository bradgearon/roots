# RAC1: Roots affine-compressed arithmetic

This experimental typed CPU/CUDA execution layer is distinct from RCP1
lossless byte transfer and RCT lossy model dictionaries. It does not change
the existing RFA wire ABI, live DMA allocator or tensor scheduler.

## Numerical format
Each independent block of up to 256 values has a signed integer base B,
nonnegative exact GCD stride S, and packed unsigned lane q (constant, 4-bit,
or 8-bit), with a shared binary exponent e across the tensor.
The represented real value is (gain*(B+S*q)+bias)*2^e. The immutable base,
stride and lane arrays are uploaded once; gain, bias and e are passed as
metadata to kernels. ADD_GRID, MUL_GRID, ADD_FLOAT (exactly aligned), and
MUL_DYADIC (integer numerator times a power of two) change only metadata.
SCALE_POW2 changes e. All metadata changes are checked; an invalid change
leaves the previous state intact. Float packing automatically finds a
common exact dyadic grid or accepts an explicit e. Float exact mode rejects
off-grid values; approximate mode rounds to nearest with ties away and
reports half-grid error per value, propagated under scalar transforms.
NaN/infinity are rejected; signed zero is numerically canonicalized.
Wide blocks and excessive signed grid envelopes reject instead of silently
clipping. Arbitrary FP32 tensors are not guaranteed to fit this format.
The GPU packer for this numerical format is future work (CPU pack today).

## Direct execution
For each block, the integer dot is
  Ba*Bb*n + Sa*Bb*sum(q) + Ba*Sb*sum(r) + Sa*Sb*sum(q*r)
where B and S have the global affine transformation already applied.
A conservative envelope bounds all intermediate and final signed int64
accumulators; unsupported ranges reject. The result is exact as a dyadic
integer/exponent pair relative to the encoded operands. CPU and CUDA dot
and matvec implement identical algebra; CPU also supports sum. CUDA
expands nibble groups only into integer registers, performs unsigned
DP4A lane dot/reductions, adds offset correction, and writes int64
results, not an expanded FP32 or int32 weight array. DP4A is packed
integer arithmetic on CUDA cores, not tensor-core MMA. Results retain
the exponent sum and can stay on the GPU. A final binary64 conversion
may round once; this is not identical to arbitrary sequential IEEE
floating-point operations or a guarantee of model-level quality.
Approximate mode exposes a local conservative dot-error bound, excluding
final output conversion rounding. Nonlinear ops, different grids for
elementwise operations, and requantized output are later gates.

## Qualification
CPU tests cover exact FP32 grid selection, subnormals, metadata-only
negative/dyadic transforms, zero, GCD, constant/4/8-bit lanes, tails,
overflow and rejection, approximate error bound and dot/sum.
CUDA tests compare exact integer/exponent results to the CPU and compare
a 1024x4096 dyadic matvec to an independent dense binary64 oracle.
Measured times include output allocation and synchronous completion;
uploads are excluded. Storage counts device descriptors and lane payload,
not allocator granularity, host metadata or result/scratch. The synthetic
fixture is not model weights or end-to-end tokens/s.

## Exact graph chaining (GPU output repack)

REPACK.EXACT consumes the device int64 accumulator from DOT/MATVEC, shifts
to an explicit target binary exponent, adds an integer bias on that grid,
optionally applies ReLU, and creates a new compact RAC1 image. The GPU
analyzes each block in warps, finds exact GCD strides, scans sizes, then
writes constant/4/8-bit pages. It reads only 12 bytes of validation/bound/
size metadata to the host; no intermediate tensor payload or dense FP32
array is materialized. A device int64 accumulator and bounded scan scratch
are still allocated. The next matvec consumes the new packed image directly.
Exact mode rejects off-grid, overflow and wide blocks before publication;
it also rejects approximate-source provenance (graph-wide error propagation
is not implemented). The input result remains valid after rejection.
A two-layer 256 -> 768 -> 64 synthetic network tests independent integer
parity, mixed lane modes, biased ReLU, invalid conversions and tail cases.
This is a synchronous typed API, not yet generic graph IR/AOT, fully fused
matvec/repack, arbitrary nonlinear inference or a real model benchmark.

## Fused tile output (MATVEC.PACKED)

The alternative `device_tensor::matvec_packed` path performs row dot
products, exact regrid, bias/ReLU, min/max, GCD and output packing within
a CTA owning one 256-value output codec block. Int64 accumulators remain
in registers; a bounded 1 KiB shared int32 tile is used for analysis.
The kernel writes provisional packed slots (at most 256 bytes per tile)
and descriptors; a scan and compaction allocate the exact-size resident
payload. Only 12 metadata bytes return to the host before publication.
No global dense output accumulator or FP32 tensor is allocated. This still
uses temporary packed slots, scan buffers and synchronous retirement.
The alternative split path is retained: fewer CTAs in fused execution
can reduce GPU utilization, so fusion is not assumed to be faster.
Qualification compares both paths, including every packed descriptor and
lane against an independent CPU oracle on a 4099x1024 nonconstant
dyadic fixture with a partial tail block. Explicit diagnostic readback
is outside timed execution. This is not yet a generic scheduler lowering.

## Adaptive input compression with an explicit precision budget

PACK.ADAPTIVE is a CPU encoder for the existing RAC1 numerical format.
The caller supplies a maximum absolute per-value error, maximum lane width
(0, 4 or 8), and a conservative integer grid envelope (default 2^20).
It selects a common binary exponent with integer headroom, then tries
constant, 4-bit and 8-bit candidates per block in that order. It considers
exact GCD, integer and power-of-two strides and alternate anchors. Every
accepted value is checked against the original FP32 input with an upward
rounded absolute error bound, including a post-encoding check. The search
is deliberately bounded and can reject feasible inputs; it is not a global
rate-distortion optimizer. Zero error is exact-mode only. IEEE NaN/infinity
are rejected and signed zero is canonicalized. The stored error is carried
by state and the existing conservative dot-error calculation. Unsupported
constraints fail closed. The existing int64 accumulator check still applies.

The GPU consumes the resulting packed representation directly, with exact
integer dot parity against the CPU and a bounded difference from the
original FP32 data. Approximate inputs remain marked approximate; exact
graph output repacking rejects them. Adaptive approximate graph output,
per-block binary exponents, GPU numerical input encoding, and model-level
quality evaluation are separate later milestones. No actual Spark tensor
or inference benchmark is claimed by these synthetic tests.

## Spark real-weight slice qualification

The owner-only GRASSHOPPAH job reuses the existing bounded local Q8_0
GGUF importer and its configured model path. It exports the same matrix
slice (up to 2048 x 4096) as FP32 values and original 34-byte Q8_0 blocks,
retains them only in runner temporary storage, and removes both fixtures
after testing. No model download or artifact upload is added.

The standalone CUDA harness sweeps exact and bounded approximate modes
at several fractions of the actual peak weight, including a 4-bit cap.
It reports rejected profiles without inventing results, and requires at
least one accepted profile. For each accepted profile it verifies every
weight against its certified error, every GPU row against the exact
integer CPU result, and the row error against the independent FP64
reference and a weight-error bound. It reports normalized RMSE, output
cosine, packed bytes including descriptors and ratios against both FP32
and the actual source Q8_0 byte count. Activation is a reproducible
synthetic exact dyadic vector, not a recorded model activation.

Separate simple GPU FP32 and native Q8_0 reference kernels are checked
against the same reference. All timing includes output allocation and
synchronous completion, excludes upload/readback, and uses the median
of nine post-warmup calls. These are reference microkernels, not tuned
llama.cpp or cuBLAS comparisons. The source is already Q8_0 quantized;
error is relative to those decoded weights, not the original training
checkpoint. One matrix and one input vector do not establish inference
quality or whole-model compression. Tensor cores remain a later step.

## Batched U8 tensor-core arithmetic (experimental)

MATMUL.BATCH takes compressed weight rows and compressed activation rows,
returning row-major int64 results with a combined exponent. Each 16x16
output tile uses CUDA WMMA U8 16x16x16 operations to accumulate the
cross term in int32 per 256-wide codec group, then applies the existing
affine correction and accumulates in int64. U4 lanes expand only in an
8 KiB shared operand tile, not global memory. Native U4 MMA is not used.
A single-launch DP4A backend uses identical operands and result geometry.
The harness checks exact integer parity across partial tiles, negative
metadata and constant/U4/U8 modes against an independent dense synthetic
oracle. The Spark fixture compares both backends for batches of 16
synthetic activations on the first accepted and predominantly U4 profiles.
Timings include allocation and synchronous completion, excluding readback.
This is a correctness-first microkernel, not full inference or a claim
of single-token speedup.

## Local rate-distortion encoding

RATE.PLAN uses a fine shared binary exponent with grid headroom and searches
constant, U4 and U8 candidates independently for each codec block. Candidate
anchors and strides are refined by bounded least-squares iterations. The
local empirical normalized RMS error cap prevents low-energy blocks from
being discarded solely because a few weights dominate the global peak.
The plan starts from the lowest-error available encoding, then spends a
global measured RMS error budget on candidate changes ordered by incremental
squared error per byte saved. It retains exact pointwise absolute error
certification and verifies the final decoded tensor against the source.
This greedy search is not globally optimal. RMS gates use floating-point
measurements, not formal interval bounds. The caller must provide the same
source for plan construction and encoding; the final checks reject any
constraint violation. The encoded ABI and existing DP4A/WMMA kernels are
unchanged; this is local stride/width selection, not per-block binary
exponents. CPU tests exercise exact and reduced storage profiles and zero
norm; Spark sweeps 1%, 2.5%, 5%, 7.5%, 10%, 15% tensor NRMSE with a 20%
per-block cap, reporting accepted/rejected budgets, actual Q8_0 savings and
single synthetic activation output error. Model-level accuracy is untested.

## Opt-in variable-width packed execution

The original default constant/U4/U8 encoding is retained. An optional
all-widths flag on the CPU packer and rate planner permits any width 1..8
with unchanged 16-byte descriptors. Each block is a contiguous little
bit-order stream of lane codes, zero-padded to a 32-bit word boundary.
The four-lane decoder reconstructs register lanes from one or two words;
the logical tail length prevents reading into the next block or allocation.
Existing U4/U8 fast paths remain. DP4A, CPU dot/sum, GPU matvec and U8
WMMA consume these lanes without a dense global weight allocation.
GPU output repack/fusion still produces the original 0/4/8-bit format.

The rate planner considers widths 0 through 8, including 1 and 7, and
uses actual word-rounded storage costs. Spark runs the old and opt-in
rate planners with identical tensor and block RMS constraints; each
result reports a histogram for widths 0..8. Exact CPU/GPU tests cover
every width, cross-word groups and partial blocks, plus both GPU batch
backends. Native sub-byte MMA is not introduced by this change.

## Variable-width exact graph outputs

The fourth field of repack_op, all_widths, enables exact 0..8-bit
selection in CPU REPACK.EXACT, GPU split repacking and fused MATVEC.PACKED.
Default false preserves 0/4/8 compatibility. Each packed word is written
by one lane/thread, including codes straddling two words. No extra
global dense tensor is needed for fused output; the existing provisional
packed slots, scan and compaction are retained. The shared 16-byte
descriptor and binary exponent remain unchanged. Exact regrid, source
provenance and range rejection are unchanged.

The test exercises every width on multiple tail lengths and a mixed-width
2081x256 synthetic matrix, validates every output descriptor and payload
word against independent expected integer row values, and executes a
second matrix-vector operation directly on the fused result. It compares
resident bytes with the original 0/4/8 output format. Approximate output
graph propagation, scheduler lowering, and real model activation
qualification are still separate gates.

## Bounded approximate graph execution

DOT, MATVEC and MATMUL.BATCH now carry a conservative absolute per-output
error bound derived from both operand state errors and represented-value
envelopes: K*(Ea*Vb + Eb*Va + Ea*Eb). Nonnegative bound operations round
up, including nonzero underflow. The bound concerns ideal real arithmetic,
not the rounding of a final diagnostic binary64 conversion.

REPACK.BOUNDED and MATVEC.PACKED.BOUNDED accept an explicit target exponent,
bias, optional ReLU and a maximum absolute output error. Regrid rounds
nearest with ties away from zero. It adds at most half a target grid step
when coarsening; bias and ReLU are nonexpansive. The inherited bound is
retained in the packed result and used by later layers. Nonfinite or
excessive budgets/ranges reject; no clipping beyond requested ReLU.
The exact path remains strict. Fused output does not allocate a global
dense accumulator. Host error metadata is not a tensor readback.

This is a conservative scalar envelope, not a per-row statistical estimate,
automatically selected exponent, full transformer operator coverage, or
proof of model-level quality. A two-layer synthetic fixture compares the
encoded outputs with an independent reference using original non-dyadic
FP32 weights/activations, tests budget rejection and exact provenance,
and compares split/fused packed output and propagated bounds. CPU
reference inputs and device_result metadata are trusted internal values.

## RAG1 adaptive planning and compiled schedules

A bounded, linear chain compiler validates all stage shapes, fixed real
dyadic biases, exponent ranges (at most 32 candidates), error budgets,
and split/fused/automatic policy. The CPU and CUDA executors try the finest
permitted grid first and reject if no candidate can represent the output.
The split search reuses one accumulator. Fused search avoids the global
accumulator. An opt-in CUDA session calibration compares medians of three
retired calls after warmup, selects fused only when it is at least 5% faster,
and retains that preference per stage for subsequent calls. It does not
assume timing is portable. The stage trace includes the actual route,
exponent, bytes, error, attempts and calibration timings. Old intermediate
images are released after the following stage retires. The compile-time
logical packed intermediate bound excludes input, weights and scratch.

The standalone roots-rag-compile tool converts the text schedule to RAG1
v1 (little-endian 16-byte header plus 36 bytes per stage). The loader checks
size, version, flags, geometry and policies before execution; test fixtures
serialize and reload the plan. This is ahead-of-execution schedule
compilation, not emitted PTX/native machine code, persistent CUDA graphs,
general DAG lowering or integration into the existing RFA AOT/JIT engine.
Tests verify forced and calibrated backends against the CPU encoded oracle,
including error propagation and malformed plan rejection.

## RAG1 real Spark weight slice chain

The worker imports a second local Q8_0 matrix, excluding the observed
blk.0.ffn_down.weight source used by the first fixture. The harness
takes matching 256- or 512-wide square prefixes from these distinct
tensors and applies two compressed matvecs with synthetic dyadic
activation and intermediate ReLU. It uses the all-width rate planner
at 1%, 2.5%, and 5% measured weight NRMSE, and derives a bounded exponent
range from represented operand envelopes. The second policy is
calibrated against the CPU encoded intermediate for this fixed input;
these are conservative qualification budgets, not model quality targets.
The actual text schedule is compiled to RAG1, written to a local file,
loaded and executed by the calibrated GPU session. Every packed output
word and stage error metadata are checked against the CPU encoded
reference. The independent original-weight FP64 chain measures actual
hidden/output NRMSE, cosine and the propagated bound. Timing excludes
diagnostic readback. Temporary schedules/fixtures are removed, with
no model upload. This is a synthetic two-layer chain of real weight
slices, not the native Spark FFN topology or token inference. Attention,
normalization, gated activation, residuals, KV, tokenizer and actual
model graph import remain unsupported by RAG1.

The GPU graph executor owns retired intermediate images through move-only
handles. The explicit move constructor transfers allocations and invalidates
the moved-from tensor; copy construction and assignment remain disabled.
The CUDA graph test covers moved-from rejection and exact parity after moving.

## RAX1 prepared execution package

A trace-specialized RAG1 plan freezes each successful exponent and
measured backend. Runtime still validates the new activation and its
error envelope; a failed specialized execution rejects rather than
silently widening the budget. Adaptive execution remains available.
RAX1 v1 combines a checksummed RAG1 schedule and one sequential packed
weight record per stage. Each record contains count, exponent, trusted
encoder absolute error, descriptor/payload lengths and a checksum.
All extents, widths, offsets, padding and integer envelopes are checked
before a packed image is published, without allocating dense weights.
FNV-1a is an accidental-corruption check, not cryptographic integrity
or authentication. Numerical error metadata is trusted producer
provenance, not independently proven against the original model.

The file-streamed GPU executor reads and uploads one compressed weight
at a time, then retires that weight after its stage. Its logical
budget includes the input, previous packed intermediate, current
weight and upper bound for the next packed output. It excludes
CUDA allocator overhead, transient accumulator/scan/provisional
scratch, other live allocations and the host OS cache. File read
uses host staging; direct NVMe-to-VRAM DMA and prefetch are not yet
implemented. The current RAG1 32-stage, per-image 2^28-value limit
still applies. This is a bounded chain package, not a whole model.
Qualification compares adaptive, prepared resident and file-streamed
execution on the same Spark slices, checks identical outputs, tests
invalid metadata/corruption/truncation/budget rejection, and reports
actual compressed bytes uploaded. File timings can include OS cache
hits; they are not cold-storage benchmarks.

## Combined RCT/RAC integration

Both parent histories are retained. RCP1 has one shared implementation
(the source blobs were identical). RCT's optimized RVQ, RFF1, resident
CUDA graphs, Fabric leases, expert pipeline and live GGML projection
replacement are retained. RAC1/RAG1/RAX1 remain independent numerical
formats and execution paths. The original RCT GGUF catalog, full-layer
importer and preferred-cache fingerprint are unchanged. The RAC fixture
adapter uses the same catalog and tile importer, adding optional raw Q8
bytes and distinct bounded matrix selection.

The merged qualification compiles both native targets, runs RCT CUDA
bridge/resident graph synthetic tests, RAC GPU and real-weight tests,
and a same-translation-unit CPU contract using an exactly representable
matrix in both codecs. A synthetic GGUF tests both CLI paths and the
full FFN importer. No shared mixed-codec GPU graph, RFF1/RAX1 wire
compatibility, whole-model replacement or new live decoder result is
claimed. Future shared scheduling should reuse RCT Fabric residency
and graph replay rather than duplicate those layers.
