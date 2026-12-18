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

## Implementation status (phases 1–3 increments)

### Phase 1 — native live ingestion

One shared ResidentModel::generate path accepts request-scoped external
text across dense, routed_resident and paged_routed GGUF owners. Paged
MoE accounting includes every additional evidence token's expert work;
the private transport retains the inbox across an expert-pool resize.
Ordinary commands do not start the reader unless live mode is enabled.
The opt-in is ROOTS_RAX_LIVE_KNOWLEDGE=1. The owner appends literal tokens
only at retired boundaries, preserving exact fed order and returning
content-digest/position receipts. External text remains untrusted.
Local providers use complete_live(body, reserve_tokens, retrieve, on_token).
Provider publication is asynchronous; a receipt, not a queued result,
proves that the model consumed it. Output already streamed is provisional.

### Phase 2 — actual slot index and portable relocation leases

The pinned b11960 llama cache get_n_kv hook runs after actual apply_ubatch,
not speculative prepare or init_full. The CUDA VMM owner registers real
K/V layer tensors and physical cells, records logical positions, assigns
fresh generations before writes, and retires pending rows only after
successful synchronized decode. It resolves only retired, mapped native
row spans for the current generation. Sequence clear/edit/shift/restore
invalidates the affected cache group conservatively (including speculative
SWA purges); this can lose index coverage, never authorize stale bytes.
Owner destruction invalidates the native tensor pointers. The row API
is owner-local; no network pointers. Index is opt-in via ROOTS_RAX_KV_INDEX=1
or live knowledge. It is limited to existing eligible contiguous,
single-stream, nontransposed CUDA VMM K/V groups. Native index records are
aggregate layer rows, not sealed per-head canonical content digests.

The existing kv-live-cache Service now also owns a ReferenceDirectory
for verified sealed pages: independent content generation and location
version; compare-and-swap relocation; backing leases that keep old
storage alive; generation tombstones; content/policy validation through
existing Service::bind. A relocation is allowed only after the owner
verifies the new backing against the same canonical content/positions.
This is a portable reference contract, not yet a native DMA migration
implementation. Connecting actual retired rows to canonical per-head
content/dependency digests, live backing leases, restore reindexing,
device snapshots, physical relocation and GPU attention/RAX consumers
remains open. Do not substitute a logical row observation for a content
digest or export a raw tensor pointer. No new authoritative KV allocator.

### Phase 3 — explicit service/Axon relay

The Python loopback RAX adapter now offers authenticated, opt-in
/roots/live-knowledge/open, /complete, /publish and /cancel under
/roots/live-knowledge. Requires ROOTS_RAX_LIVE_KNOWLEDGE=1 and an explicitly
configured nonempty ROOTS_RESIDENT_API_KEY; normal no-key inference is
unchanged. No browser Origin/Referer, remote URI, path or pointer accepted.
One native model owner remains serialized; a bounded concurrent HTTP
ingress queues source-labelled evidence during its execution. Open returns
a scoped random request identifier; complete accepts request, reserve_tokens
and completion; publish accepts request, source and content; cancel closes
only ingress, not the already-running native generation. Deadline, byte
and event bounds, request retirement and late rejection are enforced.
A provider may use any explicitly authorized service or Internet client
and publish retrieved text; the native model does not obtain credentials
or arbitrary network access.

The Roots host's existing Cognitive Lotus route now exposes an explicitly
local authenticated /lotus/cognitive/live-knowledge relay taking request,
address, after. It uses existing OpenCognitiveAsync, private Axon capability
and TLS/journal correlation to read an authorized page of events; forwards
only Output events, UTF-8 bounded and source-labelled, to the configured
local RAX broker (ROOTS_RAX_PORT, default 18083). Rechecks private scope
before sending, no arbitrary destination. Return queued count/cursor,
not consumption. Actual remote two-peer qualification and model-originated
retrieval intent/capability scheduler remain open. The existing Cognitive
journal is authoritative, not the transient broker.

### Qualification and cross-model matrix

Portable tests run locally on exact committed Git blobs:
- rax-live-knowledge-check: passed previously (ordering, dedup, retirement).
- rax-kv-row-directory-check: GCC C++17 pass (staged, retired, stale, reset).
  Exact blob hashes 5aa089e / 0160da5.
- rax-live-knowledge-broker-check.py: Python pass (scope, concurrency,
  close and late rejection). Exact blob hashes 52c5414 / f8f4606.

Build and run rax-kv-index-archive-check for canonical relocation,
backing lease, mutation rejection, tombstone and persistence tests;
roots-rax-host --verify-kv-vmm additionally checks actual row addresses,
pending/stale/unmapped rejection. These new CUDA and archive checks have
not been executed here; neither has the .NET host build.

Run tests/rax-live-knowledge-check.py for each actual GGUF with --model,
--host, --context, --selection and --expect-route dense|routed_resident|
paged_routed. It runs an actual loopback evidence service after streamed
tokens begin, verifies same-route prefix parity, changed continuation,
receipt digest, and isolation of a fresh ordinary request. --require-index
additionally requires real CUDA VMM row counters; it must fail on an
unsupported layout instead of silently reporting success. Model names
are not route identifiers: selection and memory placement determine the
admitted route. Do not use a dense run to claim paged coverage.
Separate tests still required for Android/CPU/Vulkan and packaged RCT;
portable directory and broker contracts can be shared, but their native
generation/cache adapters do not implement these live hooks today.
The Python loopback adapter is the qualified target of the new HTTP
surface, not every alternative HTTP implementation.

Phases 2 and 3 are partial implementations with the gates above still
open. Phases 4–8 remain work items: direct cross-context representation
reuse, correction/fork replay, cold-tier lookup, persistent live Arc/RAX
binding, distributed attention and finer-grained publication. No real
model throughput or all-model qualification claim until those tests run.


## Phase 4–5 increment: exact checkpoint attachment and buffered reconsideration

Previous hardware validation (RTX 5080, Gemma E4B Q6_K): actual VMM address,
generation and unmapped protection passed; portable canonical relocation,
lease, persistence, exact attention and Arc checks passed. Actual dense and
paged Gemma ingestion and isolation passed. In the explicit exact dense run,
133071 operation records restored and 86172/86172 eligible lookups hit during
live ingestion. Attention was stock; prompt checkpoint memo was disabled;
the E4B answer did not include the expected evidence marker. Paged Gemma
did include it, but its operation coverage was low. No larger-model rerun
is required for this increment.

Phase 4 increment: ROOTS_RAX_LIVE_CHECKPOINTS=1 explicitly permits fixed
dense VMM sequence-state memo qualification. It must compare restored full
logits and output tokens before admission. Restore uses the existing
full-sequence serializer and physical commitment hooks; no partial SWA
slicing, raw external tensors or independent document KV concatenation.
The owner matches the complete actual token history including evidence.
A compatible saved checkpoint skips all matched evidence tokens except
the final token (live logits). Content digest stays in the journal, not
the model text. Reuse is model-owner-local; this does not yet implement
canonical per-head page content binding, arbitrary cross-context fusion,
remote direct attachment or persisted dense KV snapshots across restart.
Physical index entries invalidated by a restore are conservatively absent
until new writes. Host checkpoint payload is a bounded materialized view,
not a second authoritative knowledge store.

Phase 5 increment: trusted local complete_live accepts publish_after
(minimum generated token boundary, no waiting) and reconsider=True.
Buffered single-update correction discards the provisional output,
restores the original prompt checkpoint, encodes the evidence and begins
the requested answer again. Requires qualified snapshots and no output
stream; paged correction is explicitly rejected until accounting is
qualified. Actual receipt reports the original generated-before count
and new insertion position. Repeated correction can reuse compatible
evidence checkpoints. This is not arbitrary replace/detach/fork or a
revision of already streamed output. Missing original checkpoint rejects
the correction. Only one evidence event is accepted in correction mode.

Full RAX model qualification: use the small dense Gemma only.
```powershell
$model = 'R:\models\llm\gemma-4-E4B-it-Q6_K.gguf'
python -u tests/rax-live-knowledge-check.py --host build/rax-live/Release/roots-rax-host.exe --model $model --context 8192 --tokens 192 --reserve 384 --full-rax
```
The flag requires admitted all-profile exact GPU projection memo,
persistence, zero CPU layers, VMM index, admitted full-state checkpoints,
mesh and actual hardware TMA counters. ROOTS_RAX_LIVE_FULL_MEMO=1
enables lookup for all serial prompt, evidence and decode tokens, and
prevents stock batch prefill from skipping those lookups. Runtime rejects
a downgraded profile; all measured requests use the same RAX route.
Startup still uses stock numerical reference qualification, not a measured
stock benchmark. Test compares cold and warm evidence attachment at a
fixed token boundary, checks lookup coverage versus actual executed
tokens and eligible tensors, correction replay parity, both literal
evidence facts, and request isolation. Trace is intentionally enabled
for proof, not peak speed ranking. Exact tensor-local partitions now permit vocabulary-sized records up to the
existing individual archive payload limit, while legacy shared tables keep
their original extent. The output projection receives its own slice, not
a larger stride for every matrix. Large dirty slices are drained in bounded
chunks. The strict test checks the number of memo slices equals the number
of qualified matrices and that a vocabulary-sized slice exists. This is
all qualified projection operations, not every transformer operation.
Persistent recursive attention memo and Arc remain standalone, not live
GPU consumers. Do not claim full-stack caching until their binding.
A native RAX-aware batch graph is needed to accelerate cold evidence
ingestion without bypassing full projection memo; do not silently switch
to stock batch prefill in this test.

New native integration and actual GGUF qualification have not been run
here. Remaining work: bind retired native rows to canonical content,
safe multi-event correction/detach/fork, persistent cold-tier retrieval,
live recursive state and Arc, network attachment, and backend adapters.


## Native index, recursive memo, Arc and RAX evidence batch increment

Hardware evidence from the preceding full-RAX Gemma E4B run: 259/259
projection partitions admitted, actual TMA/MMA execution, exact KV prompt
qualification, 86/87 evidence tokens restored in 10.48 ms versus 949.96 ms
cold, warm 49987/49987 projection hits. Buffered correction discarded 24
tokens and restored 85/86 evidence tokens on repeat. The supplied log ends
before final semantic/isolation status; do not infer that it passed.

This increment reindexes successful full-state scatter restores before
publishing retired rows. The native evidence batch uses the admitted
single-row projection memo for every batch activation row in one llama
graph, runs TMA independently per query row, and leaves checkpoint/final
logits serial. It is enabled only after full-logit, output-token and
projection-coverage qualification versus the same serial RAX route. If
qualification fails it remains serial RAX, explicitly reported; no stock
batch benchmark is substituted. This is not a fused batched GEMM.

ROOTS_RAX_SEGMENT_MEMO_MIB selects a model-owned device working set of
native recursive states. A SHA256 tree keys the actual visible native
K/V bits, mask, Q, segment geometry, scale/softcap and guarded/TMA/MMA
route. On a match the CUDA CTA consumes the stored unnormalized state
before tile supply. It never reuses the portable FP64 reference output.
The existing persistent Store snapshots dirty native records at retired
boundaries and restores before graph admission. The initial GPU table
is direct-mapped and limited to nonempty segments up to 128 rows; collision
or contention computes the actual attention, not an approximation. The
64 MiB test working set is configurable and is not a complete cold-tier
reference archive. Rehashing visible rows on every lookup is expensive;
generation-keyed digest reuse and elastic resident/cold tiers are next
optimizations. No performance claim until actual model measurement.

ROOTS_RAX_KV_CANONICAL=1 captures the last evaluated query's per-head
recursive states and actual normalized segment masses. The owner proves
interleaved F16 head views, copies only mapped retired native rows,
verifies the exact GPU content digest from those bytes, then binds the
canonical decoded values and logical positions through the existing
IGFBP2 index archive. Arc records the actual normalized mass and measured
amortized retirement snapshot retrieval cost. These are real persistent
Arc observations, not tile counters. Bindings are owner/generation scoped;
the temporary packed snapshot is not an immutable GPU backing lease.
Only binary masks and supported interleaved F16 views are admitted;
unverified pages are omitted from the metadata, never from attention.
Arc priority is reported; live GPU eviction/prefetch scheduling is not
yet driven by it. Arbitrary physical relocation remains separate.

The small-model --full-rax test enables the new services and checks real
recursive lookups/hits, canonical pages, Arc observations and coverage.
Batch qualification failure is reported separately; the test does not
pretend serial execution was batched. Native code and actual CUDA model
qualification have not been run in the authoring environment.


## Recursive memo performance correction

The first live recursive-memo run on Gemma E4B/RTX 5080 regressed to
25.86 t/s with 49987/49987 projection hits. Its 36540 recursive lookups
obtained only 394 hits, while hashing 3613008 visible-span rows. Cold
evidence encoding took 3464 ms; warm checkpoint insertion 40.8 ms.
Canonical retirement cost was 382 ms outside decode. The native
batch qualification failed exact logits/serialized state, and semantic
correction failed; neither gate has been relaxed.

The corrected owner publishes monotonic row generations at actual
llama_kv_cache_context::apply/get_n_kv, not at graph construction or
speculative slot planning. Per-layer, per-query-group GPU digest records
are reused only when their physical row generation matches. Restore,
clear and position changes invalidate the stamps; unknown generation
or unsupported layout hashes the actual visible data. Publication uses
stable device storage and fences unretired ubatches before updating it.
The model's existing retirement synchronizes ordinary serial decode.
These metadata transfers and digest-cache allocations need actual GPU
measurement; no claimed speedup until qualified.

The segment and query key uses domain-separated parallel SHA256 trees
covering the same exact native bytes, mask, query and route. The canonical
host verifier uses the same row tree. The persistent native recursive
archive advances to v2 (v1 keys are incompatible); the table uses four-way
buckets, and the small-model test requests 512 MiB by default rather
than 64 MiB. ROOTS_RAX_SEGMENT_MEMO_MIB overrides that size. This is still
a bounded resident working set, not the completed elastic cold tier.
No stock projection fallback is added. The real-model test now requires
segment_memo_row_digest_hits. A graph regression checks exact native
results on repeat, changed row generation, and unknown generation.
VMM bitmap publication skips unchanged mappings. CUDA 13.5 compilation
and small-model performance remain unverified in the authoring environment.
