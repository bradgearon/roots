# Resident tokens, prepared replay and bounded variable context

Opt-in extensions to the qualified four-prediction Gemma4 native engine.

1. --gpu-embeddings loads the original packed token and PLE tables into
   separate read-only Fabric allocations (up to 8 GiB additional table
   bytes). One grouped gather dispatch per table/token per position writes
   the requested scaled FP32 slices. Supports the ten existing packed
   formats, F32/F16/BF16. No repeated embedding-row reads/uploads on warm
   requests. Kernel descriptor uploads remain. No duplicate-table
   elimination against the vocabulary projection allocation yet.
2. --gpu-greedy reduces the complete vocabulary in two CUDA dispatches,
   checks finite inputs and chooses the earliest token on ties. Reads back
   one 16-byte result per prediction. Requires --quiet, temperature zero,
   whole-position graph batching, no logit file. Host sampling and
   logit/probability reporting remain the reference path.
3. --prepared retains an opaque metadata-free graph ticket per stage.
   Replay skips instruction compilation, DAG planning, kernel selection
   and graph-key reconstruction. Every saved Fabric registration and
   native range is revalidated under the owner lock, and pointer identity
   is checked. Missing/evicted graphs fall back to normal execution.
   Graphs with shared interpreter metadata are deliberately excluded.
4. Export --multi-head to batch Q/K/V RMSNorm over head rows and batch
   full-width split-half rotary operations. Partial-width rotation stays
   per head. Independent contiguous score/softmax/value triplets can
   execute in one dispatch with one CTA per query head (up to eight,
   history <=32, width <=2048); raw score/probability outputs retained.
   Shared K/V inputs allowed, cross-head write hazards prohibited.
5. --context-capacity N (1..64) exports a position-specialized direct
   generation plan using one seed token. The native --session protocol
   accepts "complete N token token ..." where prompt length + N - 1 is
   <= capacity. It stops on EOS or requested count. The HTTP adapter
   accepts variable prompt and n_predict under the same bound.
   Allocations are lazy by position, KV backing capacity is preallocated
   on first use, valid history grows as positions execute. Each unrelated
   prompt rebuilds its prefix. No unbounded or physically reallocating KV,
   no single position-independent graph, no prefix sharing. Current
   prefill computes vocabulary logits even for positions where sampling
   is skipped. At positions >32 attention falls back to existing kernels.

AOT: rebuild standard inventory, then emit exact model plan PTX and
compile incrementally. New kernels included in standard inventory.
Test baseline --multi-head --fuse-ffn generation with CPU logits and
llama.cpp comparison; then --prepared --gpu-embeddings --gpu-greedy
--quiet --repeat 2 without --logits. Compare greedy IDs and telemetry,
including prepared_hits, multi_attention_groups, token_scalar_bytes,
token_metadata_bytes, embedding_table_bytes, and upload_bytes. GPU helper
dispatches/time are outside the tensor executor's graph launch and gpu_ms
counters; total_run_ms includes them. Cold loading/VRAM increase due to
resident embeddings. No speedup claim before hardware qualification.
