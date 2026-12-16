# Vector Q6_K, masked attention and resident positional data

Opt-in routes for the qualified single reusable graph. Preserve the existing
execution flags as a control. No speedup claimed until matched GPU benchmarks.

- --vector-gemv: aligned Q6_K low/high-plane 16-bit loads decode adjacent
  value pairs; v2.f32 activation loads; one warp per row. SM70+ and aligned
  input/weight addresses; other types/shapes use the existing route.
  --multi-row-gemv uses the same decoder with four independent warps per
  CTA, guarded tail rows, no shared reduction. Both apply to standalone
  specialized GEMV only; existing GEGLU/grouped projection paths stay
  unchanged. Floating-point accumulation order differs, so compare logits.
  Runtime autotuning remains on its original candidates.
- --dynamic-attention: fuse contiguous QK, in-place mask addition, softmax
  and V triplets (four passes per head). Up to eight independent query
  heads per launch, lengths <=64, width <=2048. Shared KV read inputs
  permitted; output aliases and hazards rejected. Model runner requires
  reusable context and validates causal contiguous binary masks with exact
  0/-1e30 values, current position included. For finite, ordinarily scaled
  Gemma activations, masked scores round to sentinel and probabilities to
  zero; the kernel skips masked QK and zero-probability V traffic.
  Softmax still scans bounded capacity. This is a model-specific fast
  path, not a general nonfinite/huge-activation arithmetic equivalent.
- --gpu-positions: load exact precomputed positional tables into one
  additional resident Fabric allocation, reuse static GPU descriptors
  and gather all current positional inputs in a single kernel dispatch.
  Position passed as launch scalar. No per-position tensor H2D payload on
  warm requests; one-time table and descriptor uploads are reported
  separately. RoPE values are not recomputed with approximate GPU trig.
  Descriptor pointers/ranges revalidated before launch. Gather is outside
  the graph timing, included in total request latency. Fixed backing
  capacity unchanged; no paged or physically expandable KV yet.

Acceptance: odd seven-row Q6_K at widths 256/512/2560, both warp counts,
linear/graph and CPU reference; masked attention at capacities 1/16/64,
causal, sliding and full history; resident position selection in nonmonotonic
order, descriptor reuse and bounds/alias rejection. Rebuild AOT inventory.

Benchmark old reusable plan with flags individually, then combined.
Expected telemetry: vector_gemv_launches, multi_row_gemv_launches,
dynamic_attention_heads, dynamic_attention_groups, position_upload_bytes,
position_table_upload_bytes, position_metadata_bytes, position_gather_launches,
position_aot_loads, position_ptx_loads. Warm position upload bytes should
be zero; sampling and token descriptor traffic still exists. Compare fresh
logits with the reference on port 8080, and use longer independent prompts.
