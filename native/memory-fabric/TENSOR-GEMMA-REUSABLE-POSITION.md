# Shared GGUF residency, accelerated epilogues and reusable context

Experimental opt-in compute routes on top of the qualified resident decoder.

- Resident embeddings now share physical storage with projection ranges
  fully contained in the same immutable GGUF table, aligned to whole rows.
  Duplicate symbolic IDs may bind the same physical registration only
  when every such binding is read-only and shared_readonly is enabled.
  Allocation lifetime belongs to the table; no alias is separately freed.
  --no-shared-weights restores separate allocations. shared_weight_bytes
  reports potential eliminated duplicate bytes for this plan (actual
  residency depends on executed positions). No dedup of converted formats,
  unrelated tables, or mutable scratch.
- --fast-gemv selects warp-shuffle tail reductions for specialized Q4_K and
  Q6_K GEMV on SM70+, preserving the original 256-lane reduction tree.
  Also selects existing grouped warp reduction and paired Q6_K decoders
  when compatible. Other formats retain existing paths. No approximate
  arithmetic or new Tensor Core precision change. Benchmark against
  baseline: a faster kernel is not presumed for every shape.
- --fuse-epilogues recognizes adjacent weighted/unweighted RMSNorm plus
  disjoint residual addition, optionally a scale in the same in-place
  add pass. Preserves the normalized output; final residual scaling
  follows primitive rounding. Fuses RMSNorm + full-width in-place
  split-half RoPE, retaining the rotated output. Only eligible exact
  patterns are fused; partial-width rope remains independent.
- --reusable-position --context-capacity N (1..64) exports ONE position
  template with full-capacity initialized KV arrays. A new indexed KV
  store reads a validated bounded mutable FP32 position; invalid GPU
  position values are guarded against writes. Mutable rotary tables and
  causal/sliding-window masks are precomputed, deduplicated and uploaded
  per position. Generic full-capacity attention computes over padded
  history; mask excludes future/out-of-window positions. Unrelated
  requests reset KV on-device. The same graph and scratch allocations
  replay at every position. Requires --session, --whole-token and one
  seed token. Existing fixed-position plans remain supported.
  This is bounded position-independent execution, not paged or physically
  growing KV; attention work scales with capacity, host positional
  uploads remain, and short attention fusion is not applicable to the
  masked path. No claim of performance improvement for this mode yet.

Qualification: rebuild standard AOT inventory, emit model-specific PTX,
compare fresh CPU logits against llama.cpp. Test shared table residency
with/without --no-shared-weights, fast GEMV with/without --fast-gemv,
epilogues with/without --fuse-epilogues. Use identical plans, hardware,
warm trials and token sequence. Then export --reusable-position with
capacity 16 and test distinct prompt lengths and repeated requests,
including the four-token reference sequence. Expect one graph build
followed by prepared replay for each subsequent token position.
Telemetry: shared_weight_bytes, fast_gemv_launches,
fused_norm_residual, fused_norm_rope, reusable_position,
position_upload_bytes, graph_hits, prepared_hits and total_run_ms.
