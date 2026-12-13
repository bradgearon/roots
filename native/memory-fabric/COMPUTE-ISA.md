# Hardware-independent compute assembly (initial contract)

Source baseline: llama.cpp b11960, ggml/src/ggml-vulkan/vulkan-shaders.
155 compute sources, 30 shared GLSL includes. The generator expands macros,
formats, fused operations and specialization parameters into additional variants.
The catalog is a complete filename-to-family inventory for this pin, **not**
a claim of semantic porting, backend coverage or shader equivalence.

## Layers

1. Semantic assembly (existing RFA1 affine and typed GEMM lower to compute requests).
2. Validated object ranges and access intent (no driver handles or raw pointers).
3. Trusted owner/provider selects based on the full request and residency.
4. Provider implements scalar or matrix path, returns after actual completion.
   Do not retry failed submitted work: it might already have mutated output.

`compute-operations.h` is a portable C++17 contract. It is not yet connected
to the persistent owner, Docker assembly parser, RPC or ggml graph. Existing
RFA1 bytes, CUDA kernels and Vulkan inference remain untouched. The fake
provider in the contract test checks dispatch semantics, not numerical GPU
results. Implement concrete owner-bound CUDA, Vulkan and CPU adapters before
advertising support. Automatic matrix selection is capability-based;
mandatory matrix selection rejects if unsupported.

## Inventory and coverage

- elementwise: 11 source files
- layout: 15 source files
- indexing: 3 source files
- quantization: 29 source files
- reduction: 7 source files
- sorting: 5 source files
- convolution: 9 source files
- normalization: 6 source files
- activation: 9 source files
- attention: 15 source files
- position: 5 source files
- matrix: 26 source files
- recurrent: 6 source files
- expert: 4 source files
- training: 4 source files
- transform: 1 source files

Audit a pinned source checkout (top-level production compute shaders, not
feature-test probes). Optionally inventory actual compiled SPIR-V opcodes:

```powershell
python native/memory-fabric/audit-vulkan-operations.py <llama-source>
python native/memory-fabric/audit-vulkan-operations.py <llama-source> --spirv-dir <shader-build> --grammar <spirv.core.grammar.json>
```

The audit fails on added/removed/duplicate source entries. Optional binary
census counts instructions from all retained modules, including variants;
it does not disassemble operands, validate modules, or infer semantics.

## Next executable ISA work

- Add typed tensor views: format/block encoding, shape, strides, bounds,
  broadcasting, accumulation/rounding, masks and alias rules.
- Map ggml semantic operations (not SPIR-V opcodes) to these instructions.
  First add copy, elementwise, reductions, norms, quantized GEMV/GEMM,
  RoPE, softmax and attention. Preserve quantized weights and KV residency.
- Register concrete backend implementations using existing shader pipelines
  on Vulkan and CUDA kernels/Tensor Cores on NVIDIA; scalar/reference routes
  must be independently qualified. No implicit host readback or cross-device
  migration. Subgroup width, matrix tile geometry and extension choice are
  backend details, not assembly semantics.
- Feed access spans into the existing completion-gated graph and keep
  allocation lifetimes through completion. Do not add arbitrary code or
  native pointers to the remote protocol.
- Differential tests for each dtype/layout/fusion, against pinned ggml CPU
  and Vulkan; compare tolerance, exceptional values, quantization blocks,
  odd dimensions, barriers and alias rejection. Only then expose coverage
  as executable, and introduce a separately versioned graph wire format.
