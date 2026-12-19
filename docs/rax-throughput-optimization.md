# RAX ordered throughput optimization

Branch: feature/rax-ordered-diagnostics. Based on the Windows native GDS merge.

Changes:
- Retained archive readers, bounded ordered publication, parallel checksum work outside the archive file lock. Persist the already-retired prefix during restore.
- Exact generation-stamped segment digest reuse and per-head-group query SHA preparation. Entirely masked segments emit zero mass without evaluating attention.
- Bound the memo-conditioned projection grid with a grid-stride row loop; preserve each row's existing reduction order. Probe directory headers with warp ballots.
- Compact GPU greedy sampling for ordinary routed requests: reject nonfinite values, choose the lowest ID on exact ties, treat signed zeros equally. Full logits remain available for observer/knowledge/diagnostic requests; ROOTS_RAX_CPU_SAMPLER=1 selects the host fallback.
- Canonical indexing uses immutable snapshots, one retained owner worker, up to four verification workers, and one queued snapshot with backpressure rather than dropping work. Request diagnostics label the prior completed result separately from current snapshot submission.
- Coalesce contiguous dirty segment records for persistence.
- Test batch prefill admission before running the serial reference. A rejected batch remains unqualified, rather than bypassing numerical validation.

Validation: build with the pinned llama source and CUDA, then compare ordered traces and Nsight summaries using identical prompt, context, archive starting state, and seed/sampling policy. Compare full logits where applicable and generated tokens on greedy runs. The new GPU path and projection launch geometry require actual CUDA testing. The archive file lock and retired-boundary GPU publication remain necessary; one-shot process exit drains canonical work. A truly fused device-conditional projection graph is not implemented here.

New diagnostics: gpu_sampled_tokens, cpu_sampled_tokens, segment_memo_content_digest_hits, canonical_snapshots_queued, canonical_previous_completed, canonical_snapshot_ms, kv.canonical.worker, kv.canonical.verify_worker, kv.canonical.queue.backpressure. See the ordered trace analyzer for comparison.
