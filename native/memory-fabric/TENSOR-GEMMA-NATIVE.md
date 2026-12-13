# Native dense Gemma4 qualification (experimental)

Pinned semantics: llama.cpp b11960 src/models/gemma4.cpp, src/llama-model.cpp.
GELU (tanh approximation), weighted/unweighted RMS, split-half rotary,
unscaled grouped-query attention, per-head FP32 KV history, post-attention
and post-FFN norms, per-layer embeddings and optional scalar, final RMS
and soft-capped vocabulary logits. Existing SwiGLU remains unchanged.

Export real weights with a local GGUF Python package. The default checks
layer 0 across a supplied sequence (1..32 token IDs) with independent
NumPy and gguf-py reference intermediates. The same cache objects remain
resident between tokens, with causal prefix/sliding-window views.
--all exports all dense layers, reuses shared KV according to b11960,
and computes the last input token's full vocabulary logits in chunks.
The runner returns greedy token ID, not text or an autoregressive loop.
--reference additionally computes a mathematical full-model oracle,
which can be slow and consume large CPU RAM. Default --all is execution
only; compare logits and selected IDs against the pinned engine before
claiming inference parity.

The exporter selects actual embedding rows on host and constructs
position tables; model projection and per-layer embedding math execute
on device. No live GGUF mmap integration, tokenizer, automatic generated
token feedback, speculative inference, MoE, multimodal input, nontrivial
RoPE scaling, or F16 KV parity. The directory contains model weight bytes;
keep local. Export duplicates weights to disk. Stage loading is outside
executor timing; explicit uploads and reference/logit downloads are not
included in zero execution-payload counters. All program ranges and
read-before-write initialization are validated before GPU execution.
Do not run untrusted manifests. Native allocation lifetime follows
last use; cache and hidden-state objects stay resident through consumers.
