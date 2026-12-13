# Adaptive resident transformer execution

Native typed tensor ISA upgrade; no RFA wire changes or production
llama.cpp backend replacement. Existing defaults retain a 2^28 program
work budget; a trusted owner can set program.work_budget up to 2^38.
Tensor extents remain limited to 2^28 logical elements. F16 geometry
retains previous limits. Quantized and F32 projections are automatically
partitioned across output tiles, with a per-launch MAC budget (default
2^28), at most 1,048,576 blocks per launch and 65,536 projection chunks
per submission. No split-K or out-of-core paging inside the kernel.

Dispatch: AUTO chooses the existing 256-thread Q4_K/Q6_K GEMV for M=1,
a four-token weight-reuse kernel for M>=4 (if budget permits), otherwise
one-token generic 128-thread projection. TILED forces four-token
geometry with tail handling. TENSOR_FP16 is explicit opt-in (not AUTO):
16-aligned M/N/K, SM70+, aligned output. It decodes to a 1 KiB shared
FP16 A/B tile and uses WMMA FP32 accumulation. Precision differs from
FP32 and may overflow on large values; validate model tolerances first.
No quantized INT4 tensor-core arithmetic, no production autotuning.

RMSNorm and softmax default to 256-thread per-row tree reductions.
The old serial row kernels remain selectable. Finite inputs and at
least one finite score per row required; accumulation order differs.
Additional packed formats: Q4_0/Q4_1/Q5_0/Q5_1; 10 total including
Q2_K..Q6_K/Q8_0. IQ, BF16, MXFP4/NVFP4 and other formats remain unsupported.

execution_options.graph=true builds an explicit CUDA DAG from byte-range
hazards; independent kernels are eligible for overlap. Shared parallel-sum
scratch adds serialization edges. Up to 16 exact-parameter graph execs are
cached; all addresses are validated and allocations held on every replay.
Graph launch is synchronous at the Fabric owner boundary. No guarantee of
physical overlap, no cross-owner/distributed graph execution. CUDA graph
kernel parameters and copy nodes use driver APIs; graph keys include
resolved addresses, selected kernels, program fields and launch options.

GGML lowering: tensor-ggml-lowering.h converts pinned type IDs, dense
rank-2 ne/nb and resident ranges into typed operations. Optional
tensor-ggml-bridge.h reads actual ggml_tensor nodes; unsupported
strides/broadcasts/masks/precision/ops fail closed. Owner must select
supported topologically ordered nodes and supply ready external tensors.
No live llama.cpp graph hook, KV ownership, backend scheduler registration,
model-layer parity, or full inference engine support yet.

Build existing tensor targets and roots-tensor-projection-bench. Run
CTest regex memory-fabric-tensor-. Optional actual GGML header check:
configure ROOTS_MEMORY_FABRIC_GGML_INCLUDE_DIR to pinned ggml/include
and build roots-tensor-ggml-bridge-check. Benchmark usage:
roots-tensor-projection-bench M N K Q4_K|Q6_K. Trial 0 is warmup;
sampled output validation outside timing, not full large-matrix parity.
Compare same geometry/format/route, graph false vs true. Packed bandwidth
is weight bytes divided by GPU time; TFLOPS are matrix-equivalent.

The concurrent grouped projection, fused SwiGLU, gated epilogue and
projection-residual routes are preserved in AUTO with fusion enabled,
when the group fits one launch budget. Explicit matrix policies and the
DAG path use ungrouped passes so their dependencies remain exact.
