# Live integration gates

## Current boundaries

- ResidentModel owns context, cache and VMM lifetime. The SDK move is a source
  organization change, not a new numerical route.
- KV mesh consumes graph-published operands; ProjectedTail is an independently
  qualified Q8_0 tail-producer prototype, not a production Gemma rewrite.
- Index Bounds, retrieval Candidate/Selection and Arc Sensitization are
  portable services. The retired-boundary MetadataStore now persists index
  summaries and Arc heat via the existing archive profile machinery, with a
  separate model identity, bounded bytes and an archive restart contract.
  It is not yet connected to the live GGML VMM page producer.
- An owner-leased CUDA local/peer transfer ticket and byte-roundtrip test
  now exist in sdk/src/kv/kv-transfer.cuh. It waits for the producer event,
  retains both regions through consumer retirement and refuses unsupported
  peers or dynamic graph capture. It is not wired to the live mesh or proof
  of physical peer bus traffic. Unsupported peer pairs still require the
  existing Fabric staged route or stock fallback.

## Required implementation order

1. Connect the existing VMM owner to generation-stamped borrowed page leases.
   Relocation preserves content identity. Writes, shifts, masks and restore
   must invalidate the appropriate generation. Use the actual GGML
   key/value layout and never expose uncommitted cells.
2. Publish device-local page metadata and measured attention feedback.
   Keep an exact full evaluation control. Stale or unknown bounds cannot
   omit pages. Arc is a scheduling hint only; record durable identities
   and write behind retired requests through existing persistence machinery.
3. Join the projection producer to the actual model subgraph. Gemma requires
   Q/K/V normalization, position transforms, shared K/V and the real weight
   format before the new tail is consumed. Do not remove any graph nodes
   until the fused producer publishes the same complete KV tail and matches
   full logits. Test cold projection and exact memo-hit paths separately.
4. Implement peer DMA through the existing Fabric provider with verified
   device access and event ordering. Lease source/destination until the
   consumer stream retires. If peer access is unavailable, use explicit
   staged host transfer or stock fallback. Never pass a raw peer pointer
   as local memory or wait on a producer CTA that might not be scheduled.
5. Add actual replay telemetry for projection, attention, index/Arc updates,
   DMA bytes and wait times. Benchmark stock versus each independently
   enabled service and the combined configuration. Keep archive compatibility
   conservative and qualify the actual generated tokens.

A release build must not mark any of these as implemented merely because a
reference fixture passes or a graph node was submitted.
