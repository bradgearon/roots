# Lotus — native demand-paged value cache (v3)

**CUDA-first v4 supersedes the CPU-first default.** See [paired GPU K/V paging](poetic-lotus-cuda-pages.md). This document describes the retained CPU V-only fallback.

Status: experimental reference, not a production distributed inference system.
The previous exact checkpoint and Quest reference modes remain available.
This increment implements live query-driven remote value-page access, not
cross-model KV projection or arbitrary context composition.

## Contract and execution

Two private, explicitly paired and authorized peers select byte-identical
model, b11960 engine binary and libraries, and identical policy. The new
paged-values mode is opt-in and CPU-only for this qualification increment.
The native exporter accepts plain full-attention Llama, Qwen2 or Qwen3,
single-stream F16 transposed V, unrotated K/V, and an ordered logical prefix.
Unsupported architectures/layouts fail closed; do not use Gemma/SWA,
hybrid/recurrent models, multiple concurrent sequences or speculative decode.
The existing 4096 context, 3000 prompt, 320 generation and combined 384 MiB
state limits still apply. No context shifting.

1. Quieting compiles the shared background and preserves the immutable source.
   The owner prefills. Native slot save writes metadata, token IDs, complete
   numerical keys and V layer descriptors to the core file, plus independent
   numerical V files. No full serialized V cache is written to the core.
2. Each V file holds a single layer's 16-token interval, all KV heads,
   component-major, original F16 bytes; final interval may be shorter.
   Lily indexes each by address (layer, logical page) and SHA-256. The
   inventory binds run, revision, core digest, address, length and content.
3. Axon sends the key core using existing hash/delta/residual transport.
   The receiver obtains the V inventory and seeds first/last pages per layer
   in revision 1. It does not pretend it restored a complete native slot.
4. The first writer produces the opening and Quieting can reactivate notes.
   The revised key core and V inventory are published. The worker's native
   restore reads metadata and K and materializes only the final V page per
   layer. Earlier V pages are registered against the real destination cell
   indices, not an assumed token-to-slot equivalence.
5. During inference, Quest scores live Q/K extrema and masks unselected
   pages, as in the previous increment. A custom CPU graph node uses actual
   post-softmax attention weights to identify the union of needed V pages.
   Every needed missing page generates a bounded local request. The host
   requests only that advertised address/hash on the existing private TLS
   session, verifies the frame and SHA-256, then atomically publishes its
   exact bytes in the private scratch directory. The native graph hydrates
   the temporary V tensor; skipped imported values are zeroed. Local
   generated values remain from the native cache. No silent zero fallback
   on failed fetch. The last page stays resident to permit the ordinary
   final-prompt-token re-evaluation. Any attempted overwrite of an earlier
   imported cell terminates the isolated model process rather than using
   stale values.
6. Previously verified page hashes may be reused within the same run,
   including from revision 1, even when their numerical address differs.
   This is byte identity, not semantic compatibility. The receiver can
   satisfy later attention from the local run cache; it never exposes a
   public or cross-peer page directory. The owner validates page receipts
   against what was actually transmitted. All native scratch is removed on
   normal completion/cancellation. Original notes and result journal are
   local persistent knowledge, not a public numerical state archive.

## Build and run

On both Windows devices update feature/lotus-cognitive-state. On a developer
terminal build the patched native engine:

    build-poetic-quest.cmd -Cpu

Copy the entire matching engine directory to the other device; do not replace
your normal inference engine. Rebuild/restart Roots, launch
launch-lotus.cmd --poetic, select the matching engine and GGUF, enable the
Demand-page native V cache checkbox on both devices and use matching Quest
budgets. Use a small compatible model, e.g. a plain Qwen3 or Llama model.
Select Quest=0 for the exact-attention control with demand paging; every
visible value can fault in. Then try Quest=4 or 8 and a long enough background.
Use an optional context budget of 100% for a controlled comparison.
Prepare the owner, arm the worker and run the same two-writer process.
Both Roots hosts must use the v3 wire; older hosts are incompatible.

## Observability

The journal records core bytes and dedup/compression, V inventory pages/bytes,
pages requested on Axon, bytes received, locally reused pages/bytes,
resident pages/bytes and framed V bytes. The restore and final stages report
separate snapshots: the difference is hydration during inference. Framed V
counts binary inventory/data and their framing, not request JSON or TLS
overhead. Full logical state size is key-core bytes + V inventory bytes;
combined transport must include both channels of this single session.
A native cache hit is not itself evidence of sparse transport. A paged
result is marked unqualified if the worker doesn't report near-full prefix
reuse or additional page hydration during inference. A sparse run may
eventually fetch all V pages as queries/heads change. Savings are observed,
not guaranteed. The initial seeded revision is an additional cost.

## Limitations and qualification

- Full keys must be resident. This is not lazy K or compressed key-summary
  selection. Numerical V pages are per-layer and all KV heads, not a sparse
  per-head transport. The union across heads can be large.
- The native reference still builds a dense temporary V tensor and performs
  dense matmul; it allocates the normal cache. No GPU memory or throughput
  improvement is claimed. Local demand hydration uses a private file broker
  and bounded polling, not a fused CUDA page table or memory mapping.
- There is no eviction beyond the run, cross-run reuse, trained relevance
  predictor, remote page lease across agents, or non-prefix/cross-model
  correction. Future K-page summaries, CUDA page pools, batching and
  scheduling should build on the same immutable address and hash contract.
- A bound peer's native state is still trusted, not sandboxed. Page payloads
  can encode sensitive data; private authenticated TLS and explicit
  one-use worker consent remain required.
- Model-free CI checks manifests, hash verification, invalid address/order,
  revision/core binding and existing delta transport. The native CI smoke
  uses a pinned tiny public Llama GGUF and actual llama-server save, restore
  and generation, with a local file broker standing in for Axon: exact
  attention continuation must match the owner, and Quest must leave some
  V pages unrequested. This does not test physical two-device networking or
  output quality on a production model.
