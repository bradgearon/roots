# Wider packed projections and real GGUF FFN qualification

Existing AUTO behavior is retained except when a measured GEMV choice is
cached. Set execution_options.tune_gemv=true on a standalone Q4_K/Q6_K
single-token projection to benchmark generic vs specialized with a private
device destination (one warmup, median of three). Cache is per executor,
format/shape/launch budget; no persisted profile. Later AUTO projections
can reuse it. Tuning costs are separate from steady-state kernel time.
The tuning path is not a numerical oracle; both candidates have their own
regression tests. Avoid tuning under other GPU workloads.

Explicit tiled8/tiled16 use one weight decode for 8/16 activation rows,
128 threads and warp shuffles (SM70+). Partial output tiles are supported.
Explicit tensor_shared uses two WMMA warps, 32x16 output, shared 16x16
decoded B, shared 32x16 A, FP16 inputs and FP32 accumulation. Requires
M divisible by 32, N/K divisible by 16 and aligned output. No automatic
promotion of reduced precision. No double buffering or native INT8 dot
product yet. CUDA graph keys include the selected kernel identity.

Projection benchmark compares old and new routes, tune counters, graph
replay and sampled numerical checks. Run M=1,16,32,128 and Q4_K/Q6_K.
Existing tests exercise wide tails and shared WMMA. Rebuild all tensor
targets because headers changed. These new routes need GPU qualification.

Real weight check:
  python export-gguf-ffn.py MODEL.gguf layer.rffn --layer 0 --tokens 1 --epsilon 1e-5
  roots-gguf-ffn-check layer.rffn

Use PYTHONPATH pointing to the pinned llama.cpp gguf-py directory, with
NumPy and its required dependencies installed. The exporter uses actual
packed weights and independent gguf-py dequantization, NumPy matrix
products, and a standard dense Llama-style gated FFN. It checks all
intermediate outputs (norm, post-SwiGLU gate, up, down, residual).
Supply --input-npy for captured pre-FFN activations; otherwise synthetic
deterministic activations are used. Supply model-specific RMS epsilon.
Model architectures with additional FFN scaling, MoE, biases or different
normalization conventions are not covered. Not a live llama.cpp execution
comparison, nor a complete attention+FFN transformer layer. Fixture
contains model weight bytes; keep it local. C++ runner checks exact
extents, bounded work, all intermediate outputs, and graph replay.
No new production engine hook or model-specific changes.
