# Knowledge index and distributed search

Status: future feature / design proposal, 2026-11-29. Not implemented. Builds on [portable knowledge](portable-knowledge.md), [Network Brain](network-brain.md), [decentralized identity](decentralized-identity.md) and [Whirlwind](whirlwind-exchange.md). The existing Tree is the authoritative data source; search statistics and summaries are rebuildable projections, not a second knowledge store.

## Purpose

Find knowledge by subject, concept, language, relationships, provenance and available depth of evidence across local and remote Trees. A DID locates a participant or resource controller; the knowledge index locates relevant published Trees/Branches and then resolves their owners, routes and current availability. An Axon describes a knowledge desire/subscription; Astro describes available computation or retrieval services. Neither searching nor discovery grants access, transfers data, promotes a participant or authorizes a task.

## Local statistical projection

Maintain a revision-aware index over the local Tree/Branch records in SQLite (candidate tables: knowledge_topic_stats, knowledge_language_stats, knowledge_branch_summary, knowledge_index_checkpoint). Keep full local detail scoped to the user and independently produce an exportable projection from eligible public or explicitly shared records. Update incrementally from committed Tree changes, imports, deduplication, deletions and weight updates; persist a watermark, coalesce bursts, rebuild in bounded batches if definitions change, and avoid a full scan on each query. Do not require a model or GPU for initial lexical/structured search.

For each Tree/Branch and topic:
- Stable issuer-qualified resource ID, current revision digest, taxonomy/topic ID and normalized labels/aliases; language codes and supported schema.
- Deduplicated record/claim counts, distinct source/evidence counts, observation/revision times, typed relation counts, and weight distribution under an explicitly versioned weight definition.
- Coverage of indexed versus eligible records, provenance summary, contradiction/uncertainty indicators where available, and freshness. A missing field is unknown, not zero; volume, graph density and weight are not proof of truth, expertise or understanding.
- Optional compact topic vectors/centroids (embedding-space artifact fingerprint, preprocessing, metric, dimensions and quantization) after measured retrieval benefit. Never compare incompatible spaces directly; keep lexical/topic lookup available. A vector summarizes a Branch, not a claim about what a person believes or an exhaustive index of LLM weights.
- Retrieval profile and resource/manifest reference, scoped by controller policy. Derive actual Astro capability and online status from separately signed, expiring capability/presence announcements, not historic statistics.

Keep raw knowledge, evidence, graph details and GGUF/tensor data in the authoritative store. A local summary is not itself a new fact or a certification of participant competence.

## Discovery index and routing

Publish a compact versioned signed KnowledgeSummary only for material the controller is allowed to advertise, even if full retrieval requires further permission. Include publisher/controller DID, stable resource ID, revision digest, summary schema and taxonomy versions, eligible topic/language statistics, manifest pointer, publication sequence, expiry/refresh policy and signature. Separate private summaries from the public projection; do not expose the existence/counts/embeddings of unadvertised branches, private captures, conversations or sensitive interests. Apply source/license rules and aggregation/minimum-support safeguards where needed; coarse topics and counts may still disclose information. The user can disable remote indexing/advertisement without losing local search. Public published Tree summaries follow existing eligible publishing policy; no silent upload of private experience.

Use the same mesh directory and bridge catalogs rather than a new mandatory service:
- Exact lookup: DID/resource to signed manifest/summary and endpoint references.
- Chronological browse: sparse time-ordered catalog, with sortable UUIDv7-style publication/creation keys where appropriate (not a replacement for cryptographic DIDs); signed per-catalog sequences and Merkle range summaries support resuming and late insertion reconciliation. Empty milliseconds are not missing records and clocks are not proof of true join order.
- Secondary topic/language inverted indexes: normalized topic ID or language -> signed summary references (paged/sharded by topic and stable digest or time range). Replicate compact bridge references and selected index shards, not everyone's knowledge. DHT lookup of an exact key alone cannot enumerate all matching publishers.
- Optional semantic routing: local vector search over compatible, advertised Branch summaries; route to relevant index holders before retrieving actual content. Evaluate distributed vector indexing only if local shortlist/routing becomes inadequate.
- Active peer discovery: reuse BLE/LAN discovery, approved bootstrap and peer exchange, DHT/gossip exploration when supported, plus durable traversal/checkpoint state. Presence is separate from persistent identity/knowledge publication. Use bounded hops, fanout, time, bandwidth and retries; surface which catalogs/ranges were searched and what remains unresolved. No promise of full network coverage or online availability.

Cache and validate signed summaries by publisher/resource/revision; reconcile publication sequences and Merkle differences. Deduplicate replicated copies by stable source/record IDs where evidence allows; do not count repetitions as independent corroboration. Use explicit withdrawal/tombstone records, expiry, revision checks and revalidation before retrieval. Signatures establish provenance, not accuracy. Rate-limit spam, Sybil-inflated statistics and untrusted schema sizes; avoid ranking by claimed record volume alone.

## Search experience and execution

Search Knowledge in Roots should accept literal words, structured topic/language/branch filters or natural-language questions. Initially return matching local records and eligible remote Trees/Branches with topic, language, indexed coverage, available evidence, revision, controller, freshness, route and separately marked reachability. Explain matching terms/concepts and distinguish self-reported summaries from verified retrieved evidence.

1. Resolve local lexical and typed graph matches first; optionally expand aliases/translations and semantic queries using compatible validated models. Do not change the pinned translation or model runtime.
2. Query matching topic/language summary shards and known peer catalogs under an explicit network-search budget; optionally explore further. Avoid broadcasting raw sensitive queries; default private queries to local search and request approval for external disclosure.
3. Rank candidate branches by topical match, provenance/evidence, freshness, coverage, scope and reachability, with independent Axon preference and explicit trust signals. Keep unknowns and score semantics visible; do not infer a person's beliefs or knowledge from observed content alone.
4. Resolve publisher and manifest, recheck scope, retrieve only needed authorized records/chunks, validate hashes, provenance and revision, and perform deeper local retrieval. A user can subscribe an Axon to a relevant Branch if authorized; optional ongoing knowledge desires use the same query planner. Explicitly authorized Astro workers can search or investigate under their own limits. The index does not execute jobs or generate answers by itself.
5. Optional answer assembly may combine retrieved evidence with clearly marked gaps/conflicts; cite source references. Prefer source evidence and independently validated results over summary scores.

Example: search "Japanese orchestration and harmonic dissonance" -> matching advertised concepts/languages -> relevant Branch summaries -> DID/manifest resolution -> authorized records -> optional Axon subscription. No central website, full Tree download or shared LLM required for discovery.

## Staged delivery

1. Local statistics: SQL schema and event/revision projection; deterministic counts, topic/language labels and weight semantics; inspectable local search UI.
2. Public manifest summaries: policy-scoped computation, signed versioned schema and portable index snapshots, without disclosing private data.
3. Distributed secondary indexes: compact topic/language catalogs, signed sequence/chronological Merkle reconciliation, peer routing and resumption; initial exact and lexical search.
4. Network knowledge search: results with provenance, freshness, availability, budget and coverage; retrieve selected records using existing exchange.
5. Optional semantic/weighted discovery: benchmark compact vectors, multilingual query expansion, relevance ranking, Axon subscriptions/knowledge desires and scoped Astro investigation. Add only if validated.

Acceptance: incremental results equal full rebuild; duplicate/import/retraction/weight changes reconcile; an offline participant's late historical publication is found; indexed public totals do not depend on private records; incompatible vectors fail safely; replicated summaries do not inflate evidence counts; stale/tampered/withdrawn entries are handled; search resumes after restart; missing shards and offline peers are reported; no automatic access grant or task execution. Benchmark index size, update latency, recall@k on held-out queries, network bytes, time-to-first useful result, and accuracy against direct local search. Exact schema, taxonomy, vector model, shard/replication sizes and ranking weights remain engineering decisions.

## Lotus-related indices (proposed)

[Lotus intelligence network](lotus-intelligence-network.md) adds source/author/original publication-time aliases with native ID preference, timestamp precision/uncertainty, collision reconciliation and separate revision/occurrence IDs. Associate authorized intelligence results with exact source revision and operation profile. Add sparse scoped capability/performance and participant-to-Lotus/Axon projections with provenance, expiry and bounded coverage; no publication of private Experience or participation. These are additive indices, not a replacement for chronological catalog reconciliation or a grant to remote compute.


## Runtime knowledge materialization

The [Roots Live Knowledge Mesh](../docs/roots-live-knowledge-mesh-plan.md)
extends this discovery index with a request-scoped native execution view.
Tree/Branch remains authoritative. The native logical index links verified
revisions to compatible KV/RAX representations, not a second raw knowledge
store. Retrieval intent and publication require existing capability and
scope checks; external text is data, not system authority. The live native
append ingress is implemented separately from the still-open network
broker and physical page-directory integration.
