# Tensor assembly v0.2: matrix, parallel reduction, binary fusion

Typed MATMUL uses dense row-major rank-2 F16 A/B and F32 C, overwrite output.
The existing WMMA PTX and scalar CUDA fallback are reused. AUTO checks shape,
actual pointer alignment, compute capability and pre-submit JIT availability;
TENSOR requires eligibility and never silently falls back. Scalar and WMMA
may differ in accumulation order; CPU FMA reference is a numerical baseline,
not a promise of bitwise Tensor Core parity. Matrix MACs count toward the
existing 2^28 work limit. No F32-to-F16 implicit conversion or quantization.

SUM remains ordered, with its previous GPU size limit. SUM_PARALLEL is explicit:
256 lanes per block, up to 1024 blocks, grid-stride lane sums, fixed binary
tree, then one final 256-lane block. F32 additions are rounded individually;
results can differ from ordered SUM. CPU reference uses the identical tree.
4 KiB persistent device scratch; no payload readback in execution.

Fusion now handles in-place binary consumers using the same original
independent RHS or the current result as both operands. Self operations get
separate internal PTX opcodes. No algebraic simplification, cross-destination
fusion, matrix epilogue fusion or arbitrary DAG reordering. Existing
unary fusion and RFA1 remain unchanged. F16 COPY preserves bits.

Tests: existing CPU and CUDA tests plus tensor-accelerated hardware test.
Optional matrix benchmark: roots-tensor-accelerated-check.exe 128 (or 256,
512); compares resident scalar vs automatic/forced WMMA end-to-end
MATMUL + fused pointwise + two-stage SUM_PARALLEL. Includes output readback
outside timing. No claim of physical GPU performance before testing.
Vulkan, owner integration and quantized layouts remain separate milestones.
