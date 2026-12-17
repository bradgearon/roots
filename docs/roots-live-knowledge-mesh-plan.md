# Roots Live Knowledge Mesh — integrated implementation plan

Status: staged delivery, not a completed runtime or performance claim. Extends
[the existing TMA plan](rax-kv-tma-performance-plan.md) and
[the distributed knowledge index](../design/knowledge-index.md).
Do not create a second KV allocator, a parallel authoritative knowledge store,
or replace the existing projection memo or prompt cache.

## Existing implementation and distinction

ResidentModel already retains an exact decoded chat prefix, restores persistent
prompt state with llama_state_seq_set_data, and feeds the native KV owner.
The RAX projection memo is separate from prompt reuse. Lotus Quest has a
lazy imported value-page mechanism (a constrained layout), not a general
network tensor address space. kv-page.h, kv-index-archive.h, kv-retrieval.h,
kv-activity.h and kv-live-cache.h supply identity, bounds, activity and exact
recursive state primitives; they are not yet one live service. CUDA VMM and
TMA use actual backing storage and residency proofs. Preserve all of these.

Knowledge ownership: Tree/Branch records and verified service result revisions
are authoritative. IGFBP2 is a logical index/relationship and context directory;
IGF2BP2 resolves and acquires payloads; Arc schedules by activity; Lotus
orchestrates allowed retrieval; Axons are authenticated network relationships,
Astro supplies compute; RAX reuses exact operations; native KV is a materialized
attention view. No service may directly write into an executing GPU graph.

## Phase 1: live text ingress and owner boundaries

Request-scoped bounded asynchronous inbox with monotonic sequence, source,
content digest and deduplication; trusted local parent routes service results
as data, never system/role tokens. At retired token boundaries append a literal
tokenized evidence frame into the existing model context. Reserve context space
for additions; preserve actual fed token order for prefix checks. Track
publication epoch, source/content identity, logical position, generated-before,
token count, rejected and unconsumed arrivals. Continue without waiting for
network; late results cannot enter another request. Explicitly provisional
streaming; no claim of undoing already committed output. No model-initiated
network access until explicit broker capabilities exist.
Gate: portable concurrency/dedup/late-rejection test, live real-GGUF delayed
publication with actual changed continuation, no model reload; control with
same ordered tokens, exact numerical comparison at equal policy.

## Phase 2: canonical live page ownership and relocatable directory

Extend existing PageId/PageDescriptor, not a replacement. Bind to actual
llama KV write/seal/restore/shift/reuse/clear lifecycle; owner, generation,
layer, head, native encoding, exact position and mask, complete model,
numerical policy, dependency/prefix digest and canonical content. Immutable
sealed pages and copy-on-write tails. Region handles may move across VRAM,
peer GPU, host, NVMe and authenticated remote peer. Separate physical location
version from content generation and logical position. Leases pin storage
through stream retirement; publish prepared device directory snapshots by
epoch. TMA descriptors follow allocation/layout lifetime, never raw network
addresses. DMA and hash validation run outside graph hot path; graph-safe
stable pointers or explicit recapture. Reuse existing index archive and
retirement boundary; no duplicate canonical payload pool.
Gate: relocation preserves exact output and hits; stale generation, partial
mapping, changed mask, sequence shift and in-flight readers are rejected safely;
actual Gemma and routed model traces, CUDA/Vulkan/CPU.

## Phase 3: Lotus/Axon/Astro service and knowledge retrieval

Integrate existing CognitiveLotus, CognitiveKvStore, NativePrefillContract,
LotusStreamProtocol, AxonDesire and DesktopMeshService.LiveLotus with the
request-scoped ingress. Service requests carry query/context ID, permitted
capability, deadline, evidence scope, correlation ID and cancellation.
Internet/tool data is untrusted; explicit per-action authorization and no
credentials or private prompt forwarding by default. Reuse existing identity,
TLS, signed manifests, Tree revisions, native binary stream and chunk ledger.
No public raw native stdin or pointer RPC. Providers can push updates;
model-issued structured retrieval intent goes through a capability broker,
not arbitrary tool execution. Support local, remote, parallel and late results;
cancel at request end or retain only under authorized Tree policy.
Gate: real local service and authenticated peer exchange; late, stale,
tampered, revoked, duplicate and unauthorized payloads; no cross-request leaks.

## Phase 4: direct precomputed representations

Reuse current exact live/persistent prefix and Lotus page mechanisms first.
Expose compatible sealed representations as references to the existing owner.
Attach only when model/tokenizer/template, dependency prefix, positions,
layer/head, encoding/mask and numerical identity are compatible; digest is
not enough. If mismatched, tokenize and recompute affected dependency suffix.
Never concatenate independent contextual KV as an exact result. Optional
adaptive selective recomputation is a separately qualified approximation
(CacheBlend-style); compare same-input logits and task quality before admission.
Gate: same-token and logit parity, relocated prefix reuse, independent-context
negative tests, exact fallback, measured prefill and end-to-end latency.

## Phase 5: editable versioned active context

Append/attach/detach/replace/fork transactions at graph/token retirement.
Preserve immutable pages and use COW; maintain causal dependency edges,
position maps and epoch journal. Correction invalidates dependent downstream
KV and operation keys; rollback/replay only the affected suffix from a
compatible checkpoint, with explicit emitted-output revision semantics.
Forks share sealed prefix pages and retain independent tails. Moving physical
bytes alone must not invalidate math. Do not modify weights or retroactively
change emitted tokens. User-visible output commits only after required
retrievals or explicit partial-result policy.
Gate: correction midway through generation equals explicit replay oracle,
branch isolation, cancellation, output revision and restore tests.

## Phase 6: unify elastic RAX reference and Arc

Connect existing exact projection memo, kv-live-cache recursive state and
Arc activity to live directory; no fixed per-tensor policy ceiling for
reference storage, subject to resource limits. Use expandable persistent
shards and cold indexed lookup across VRAM/RAM/SSD/peer, exact full key checks,
dirty retirement and nonblocking retrieval. Do not block GPU on disk/network;
miss recomputes or schedules a dependency. Attention partial key includes
full Q, page generation/content, layer/head, mask/bias, scale/softcap and
numeric policy. Arc activity/prefetch is advisory, not permission or proof
of attention significance. Improve lookup/conditional execution fusion,
output projection coverage, persistent archive identity and measured bypass.
Gate: cold/warm/restart and unrelated query, hot/cold relocation, nonresident
retrieval, zero false hits and actual executed-versus-bypassed counters.

## Phase 7: distributed recursive attention

For the same query, layer/head, mask and position/numerical policy, a provider
can return independent (maximum, normalization mass, weighted numerator).
Integrate using common maximum and rescale; never double-count a page or
skip visible data in exact mode. Bind reply to immutable page digest, query
digest, context epoch, signed peer identity and deadline. Validate finite
states, remote trust and error tolerance; missing or untrusted parts fall
back to local payload/computation or explicit failure. Network RTT and
bandwidth must win relative to local retrieval; no per-token RPC by default.
Gate: independent CPU oracle, actual GPU/network results, duplicate/missing
segments, stale epochs, timeout, peer fallback and data disclosure policy.

## Phase 8: fine-grained in-process update and qualification

After token-boundary path is proven, explore layer/segment-boundary
publication with prepared immutable snapshots, stream dependencies and
persistent CUDA/Vulkan kernels. An update cannot be applied retroactively
to already evaluated Q or downstream layers without replay. Measure
retrieval latency, tokens/s, first-token latency, publication latency,
recompute, actual DMA/MMA, cache hit and bypass, GPU/host pressure, energy,
and correctness separately. Compare stock, unchanged mesh, same-route
cold/warm/restart and service-delayed runs on actual GGUF, not fixtures alone.
No claim of twofold or 400 t/s until measured.

## Implementation status

Phase 1 implemented in the fixed-resident C++ owner and trusted local
RaxDecoder parent: opt-in ROOTS_RAX_LIVE_KNOWLEDGE=1, request-scoped inbox,
literal evidence ingestion at retired token boundaries, actual token history,
bounded reserve, publication receipts, and completion accounting. Local
providers call complete_live(body, reserve_tokens, retrieve, on_token=None);
retrieve receives a publish(source, content) function. A successful publish
means sent; only the returned receipt proves consumption. Token callbacks are
provisional. The provider may perform authorized local/remote retrieval but
the native host does not grant network permission or expose a public endpoint.

Build rax-live-knowledge-check and roots-rax-host. The test
tests/rax-live-knowledge-check.py uses a real GGUF and a loopback HTTP service
that returns evidence only after generated tokens have been streamed. It
checks publication at a nonzero generation boundary and same-route baseline
prefix parity; later tokens must differ. Portable C++ test compiled and executed successfully using GCC C++20,
with exact Git blob matches for live-knowledge.h (4a7a96b),
live-knowledge-check.cpp (5168abf), and portable-sha256.h (6409daf).
Result: rax_live_knowledge_check=passed scope=yes ordering=yes dedup=yes
retirement=yes. Actual native CUDA build and GGUF test are not yet run.
Phases 2–8 remain open: canonical
page-write binding, Lotus/Axon service wiring and model-issued intent,
precomputed cross-context fusion, correction/fork replay, cold-tier lookup,
Arc integration and distributed attention.
