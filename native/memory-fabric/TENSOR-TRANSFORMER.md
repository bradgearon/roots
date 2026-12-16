# Resident transformer subgraphs (prototype)

The typed ISA adds F32 MATMUL / MATMUL_TRANSPOSE_RHS, SILU, weighted or
unweighted RMSNORM, stable row SOFTMAX, interleaved ROPE with explicit
per-row cosine/sine tables, DEQUANT_Q4_K, MATMUL_Q4_K (M=1 is GEMV).
FP16 MATMUL and its Tensor Core route remain unchanged.

Q4_K is the GGML b11960 block_q4_K layout: 256 logical values in 144 bytes
(two FP16 scales, 12 packed six-bit group scales/mins, 128 packed nibbles).
Weight views are [output,input] with row width a multiple of 256;
activation views are F32 [tokens,input]; output is F32 [tokens,output].
The CUDA direct projection decodes weights inside each dot product and
uses 128 threads and a fixed shared-memory reduction per output. No
expanded weight buffer is needed. F32 matrix uses the same block geometry.
These are correctness-oriented GPU kernels, not optimized production
GEMV/GEMM or quantized Tensor Core kernels. CPU dot uses ordered FMA;
GPU parallel accumulation has a different rounding order. Row normalization
and softmax currently use one thread per row; finite inputs and at least one
finite score per softmax row are expected. All-masked rows are not supported.
RoPE supports adjacent pairs only; caller generates position-dependent tables.

Subgraph planner compiles existing safe fusion passes then conservatively
orders all earlier conflicting byte ranges (RAW/WAR/WAW), including aliases
across register IDs. The wave scheduler linearizes independent ready sets;
the existing CUDA executor runs the linearized program on its single stream,
holding Fabric bindings until completion. No concurrent wave dispatch yet.
The feed-forward builder creates RMSNorm, independent Q4_K gate/up
projections, SiLU and multiplication, down projection, residual.
The single-head attention builder creates Q*K^T, scaling, optional explicit
additive mask, softmax, and P*V. K/V can be views of caller-owned resident
cache. No fused attention, cache management, multi-head broadcasting,
quantized activation format, production GGML lowering, or Vulkan backend.
No wire format changes; existing work limit applies to entire program.

Tests: roots-tensor-transformer-check and roots-tensor-transformer-cuda-check.
Independent Q4_K fixture exercises every scale/min field and packed nibble,
two blocks per row, multi-token direct projection. Gated MLP checks
dependency waves and scheduled CPU parity. Attention covers rectangular
matrix products, RoPE and explicit mask. CUDA test compares resident results
with CPU for both interpreted and compiled routes; readbacks are outside
execution timing. No GPU tensor payload transfers during execution.
