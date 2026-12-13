# Live native expert placement qualification

Initial bridge between measured MoE route capture and real scheduling.
The existing pinned live scheduler hook isolates the first layer's
ffn_gate_up_exps and ffn_down_exps MUL_MAT_ID operations for single-token
decode only. Prefill and all other graph nodes remain stock. The model
and all original quantized allocations stay in CPU RAM. This experiment
does not free or modify the original GGUF weights.

Read the actual selected IDs and the correct broadcast/per-expert F32
activation vector. First-demand experts execute in a reusable CPU GGML
matvec allocation using their original native packed weights; a second
demand may promote that projection into a private, bounded RTX 5080
cache. Resident hits use native CUDA matvec. Retire each graph before
reuse or LRU eviction. Cache capacity accounts for the actual GGML
weight/input/output buffer sizes, not just logical weight bytes.
CPU workspace is bounded separately; backend internal workspaces and
the stock model/context are not included in those counters.

No dense weight decoding or re-quantization. The GPU route uploads
the native quantized projection only on a cache miss; uploads F32
activations and reads back F32 outputs on each call because the stock
graph is CPU-owned. Source identity, type, geometry, extent, host
ownership and supported operations are checked. Ineligible operations
fall back to stock before publication. Errors abort the qualification.
The entire output is published in original router-slot order, leaving
stock gating, router coefficients, shared experts, normalization and
reduction unchanged.

Compare 22 teacher-forced decode tokens from two prompts with stock
inference, check both substituted projections and CPU/GPU route
coverage, audit a GPU result against the CPU native graph, and enforce
top-1/KL/NLL gates. Report actual weight transfer and activation bytes,
CPU and GPU projection times, upload cost, residency and decoder
throughput. This is deliberately a serial, first-layer experiment.
Second-hit promotion is not yet a measured-cost or prefetch optimizer.
The next integration can use these costs to choose placements, then
substitute previously qualified RIX1 or RVQ records for suitable
projections and overlap execution. No live compressed RIX1, mesh
transport, all-layer dispatch or allocation elimination is claimed.
