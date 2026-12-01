# Lotus — persistent distributed intelligence

Status: design proposal, 2026-11-30. Not an implemented wire protocol, service, financial product or performance benchmark. Copyright (c) 2026 We Develop Software LLC. All rights reserved; see [LICENSE](../LICENSE). This extends the existing Roots, Forge, Axon, Astro and Whirlwind designs without replacing their working interfaces or changing licensing.

## Purpose and design invariants

A Lotus expresses a purpose: a need, a conditional response rule, a system response agreement, or any combination. The purpose can outlive individual requests, models, processes, connections and devices. The requesting application addresses the Lotus, not a physical GPU. Eligible participants can seed existing knowledge, execute intelligence, verify results and move work among peers. A persistent translation Lotus is a reusable low-latency endpoint, not a fresh discovery operation for every text element. A research Lotus can be a durable distributed workflow.

- Local retained knowledge and device intelligence remain first-class; remote computation is optional and authorized.
- No requirement for a global scheduler, tracker, account, model provider, currency, blockchain, public identity or website. An individual request has a logical receiving authority; this is not a global coordinator.
- The resource owner controls each CPU/GPU, memory, storage, network, thermal, power and spending budget. Foreground local users take priority; a public listing or Lotus acquisition is not compute consent.
- Keep the current Forge service envelope, identity and signed provenance contracts, pinned model/engine versions, transport and local-first fallback. Preserve [transport security](transport-security.md): normal authenticated TLS/platform-secure channels, no second application payload/archive cipher. Signatures and hashes establish identity/integrity, not truth.
- Optimize the warm request path independently from the discovery/control path. No synchronous DHT lookup, broadcast, model download, database flush, credit settlement or new round trip per established request.
- Intelligence resources can come and go while authorized knowledge and Lotus progress survive. Do not promise uninterrupted service, exact aggregate token speed, global consensus, free electricity or automatic trust.

## Relationships to existing components

| Component | Role in a Lotus |
| --- | --- |
| Lotus | Purpose, desired outcomes, rules, authorized response agreements, lifetime, completion and cancellation conditions |
| Observation | Typed, scoped events with observed/source time, evidence, uncertainty and deduplication; never automatically disclose private observations |
| Rules | Deterministic, bounded predicates over approved events and state; identify allowed responses, not arbitrary executable scripts |
| Wind | Scoped, purpose-qualified direction: priority, urgency, expiry, constraints, response or inhibition; an operational profile of existing Wind, not a replacement for broader ChristEye Wind observation |
| Axon | Express, bind to, propagate and resolve outstanding knowledge/intelligence desires; demand and discovery hints |
| Astro | Local resource admission, leases, placement, rate/deadline budgeting, fair scheduling, availability, failover and owner-side enforcement |
| Lily | Recognition, partial identity matching, retrieval, distinguishing similar experiences, contextual and capability matching |
| Quieting / Waters | Bounded active working context and flowing information; minimize and meter data required for a response |
| Intelligence | Executes declared compatible operations through model/service adapters |
| Engram | Retained knowledge and versioned evidence/associations, not a claim that facts occupy a particular model weight |
| Astroengram | Proposed operational projection: retained accessibility, performance and conditions for activating an intelligence pathway; distinct from the underlying observation/feedback records |
| Roots | Durable knowledge, references, progress, histories, identity and contribution projections |
| Honey | Independent outcome evaluation and reinforcement of useful, receptive, correctable pathways; not popularity, raw activity or payment |
| Mesh / Whirlwind | Authenticated peer discovery, routes and transfer; use the existing BitTorrent-inspired Whirlwind rather than inventing a second swarm transport |
| Honeycomb | Sustainable, authorized relationships and neighborhoods; evaluate reweaving according to existing gates |

The conceptual inspiration is regulation rather than a central command to every worker: neurosecretory/neuromodulatory signals and activity-dependent neuronal/astrocytic memory recruitment suggest separate stores of knowledge and responsiveness. The Job 28, 37–38, 40–41 imagery of measured Waters, weighted Wind, prescribed paths, Lotus shelter and sealed shields suggests independently regulated integrity, receptivity and direction. These are software analogies, not canonical theological assignments, literal biology or evidence of divine authority. Strong retention must coexist with authorized correction; protect records without sealing conclusions against independent evidence. Existing [Network Brain](network-brain.md) engrams, [Honeycomb and Whirlwind](honeycomb-whirlwind.md) and [Lily Tendrils](tendrils.md) remain authoritative for their own proposed domains.

## Portable declaration and independent lifetimes

A signed, versioned .lotus manifest is immutable per revision. A stable Lotus ID belongs to an issuer/controller DID and a stable opaque ID; a digest pins the exact manifest revision. A mutable head requires the controller's signed revision, sequence and expiry; never infer identity or authorization from a friendly name. A public descriptor may contain the declared purpose, roles, capability IDs, discoverable Axon references, compatible profile, publication scope, and permitted rendezvous hints. Private inputs, credentials, leases and participation records are separate. Resolving/viewing/acquiring a manifest is read-only unless policy separately allows joining. Bindings, private inputs, mutable state and credit are not embedded in the immutable file.

Illustrative human-readable manifest (canonical signed encoding and schemas require conformance fixtures; placeholders are not credentials):

```yaml
schema: roots.lotus/1
id: <issuer-did>/<opaque-lotus-id>
revision: 1
name: Live translation
purpose:
  capability: translation
  target_language: en
lifetime:
  mode: persistent
  idle: dormant
  resume: authorized
needs:
  - axon_ref: <translation-axon>
    capability: translation.ja.en
    min_output_tokens_per_second: 30
    preferred_output_tokens_per_second: 80
observe:
  - event: surface.untranslated_text
rules:
  - when: authorized_untranslated_text
    respond: resolve_translation
    prefer: retained_knowledge
agreement:
  audience: trusted
  roles: [consumer, contributor, reviewer]
  execution: local_or_authorized_peer
  share_input: explicit_scope
  max_inflight: 4
  priority: realtime
  allow_bounded_propagation: true
  allow_paid: false
  retain_results: authorized_only
  yield_to_local_users: true
completion:
  condition: controller_revokes_or_closes
```

A Lotus can be single request, task-bound, session-bound, timed, persistent, conditional, agreement-bound or revocable. Separate lifetimes:

| Object | Lifecycle |
| --- | --- |
| Manifest | Published revision, superseded revision, revoked/closed; immutable exact revision remains referencable subject to retention |
| Active Lotus instance | Draft -> published/open -> active <-> dormant/suspended -> completed/closed/revoked/expired |
| Participant binding | Offered -> accepted -> active -> paused/left/revoked/expired; per-role and per-Axon consent |
| Capacity lease | Offer -> accepted -> active -> renewed/released/expired/revoked, with resource-controller authority |
| Request | Accepted -> queued -> claimed -> streaming/checkpointed -> completed/failed/cancelled/deadline |
| Work chunk | Pending -> leased with fencing epoch -> submitted -> accepted/rejected/retry; immutable accepted result reference |

Use per-instance IDs for running state even when a manifest describes a reusable template. Persistent does not mean a GPU stays reserved or a socket stays connected forever. A dormant Lotus releases reservations; resume from persisted scoped bindings and known eligible routes, renewing grants/leases as needed. Multiple consumers can join a published service, with independent session/return route, visibility and request namespaces. A requester restart resumes only explicitly retained operations; ephemeral Surface input is not silently persisted. No new global consensus requirement: request owner commits accepted outcomes, contributors sign their own events, and replicas are projections. Owner handoff, if supported later, requires explicit signed delegation and fencing; no implicit promotion by a peer on failure.

## Discovery, publication, and mobility

Use the existing [Internal/External Mesh](internal-external-mesh.md), [Network Explorer](network-explorer.md), [DID and device identity](decentralized-identity.md), [Whirlwind](whirlwind-exchange.md), and local BLE/LAN discovery. Namespaces, transport profiles and version negotiation must be reconciled with implemented Mesh contracts; do not advertise a capability until its adapter is verified. A Lotus swarm is an active, possibly overlapping group of eligible peers, analogous to torrent discovery and incremental peer exchange but not wire-compatible with BitTorrent.

1. An application opens/resolves an existing Lotus or publishes a signed scoped announcement once. Include Lotus/instance ID, manifest digest, issuer/requester Peer ID and authorized rendezvous locator or relay reference, required capability/profile, expiry, monotonic revision, and permitted participation roles. Public descriptors can omit private return addresses and state. Attach a fresh signed return route only to authorized discovery/participation messages.
2. Mesh fans out to bounded eligible neighbors using cached routes, topic/capability indexes, existing DHT/discovery and optional rendezvous. Announcements carry dedup ID, TTL/depth, fanout/byte budgets and scope. No broadcast of private prompt, raw screen/audio, contact graph, session secrets or private capability inventory. Coalesce outstanding compatible needs; no recursive flooding or re-broadcast per text segment.
3. Interested peers verify the manifest, their local policy and the requester's eligibility; bind to eligible Axons and send capacity/knowledge offers. Declaring or acquiring a Lotus does not reserve a GPU, widen data access or imply consent. Existing opt-in public Axon auto-join remains bounded and does not authorize private compute. The provider independently admits work and signs expiring grants/leases.
4. Establish or reuse direct authenticated multiplexed streams. Use local/nearby routes when suitable, public reachable address, permitted hole punching or approved relay where necessary. A relay may see the content if it terminates the secure transport: do not silently relay private data through an untrusted termination point. No new port per Lotus. Use one logical response channel per requester/session and authenticated physical streams per participant. Forwarders of announcements need not forward results; inputs and accepted outputs go only to authorized parties.
5. A website can list public signed Lotus manifests, links, roles, models, capacity hints and discoverable participants. It is an optional rendezvous/directory, not an intelligence proxy or authority. Extend the existing root:// scheme: illustrative root://id/<issuer-id>/lotus/<lotus-id>?revision=<digest>; local aliases such as root://local/lotus/translation resolve through scoped name records. The browser/Explorer can preview, import, join, bind Axons, demo models or contribute; each action checks independent grants. No new URI scheme required.
6. Maintain incremental added/dropped/updated peer hints, with signed records, bounded cache, expiration, backoff and refresh. Participant/history discovery continues while the Lotus is active. Neither a DHT provider result nor an address supplied by another peer proves membership, reachability or authorization.

On startup, network interface/address change, reconnect and wake, observe OS network-change events (debounce interface churn; no location/SSID collection required). Refresh eligible local discovery, current reachable endpoints, signed record and route tests; push the new address/availability record to authenticated existing neighbors and affected Lotus participants. Propagate the minimum authorized locator update through bounded Mesh paths. For example, a proposed `peer.moved` record contains peer ID, signed address sequence (persistent or versioned by signed epoch), eligible locators/relay hints, expiry and signature. Verify the peer/controller key, reject replay and stale sequence, use challenge/secure connection to validate reachability; never send arbitrary traffic to supplied targets. Scope local/private addresses to appropriate networks and omit precise location. On abrupt loss no departure can be guaranteed: close/fail leases on transport detection, expire stale records, refresh periodically with jitter, retry within deadline. A new network may be unable to dial the old network; if no direct or authorized relay path exists, use an alternate provider or local/offline fallback.

The same stable peer ID/DID and Lotus instance survive movement; recompute latency/eligibility rather than reimporting the knowledge or binding graph. Reconnect stream using session ID, authenticated identity, request ID, fencing epoch and last accepted sequence; never blindly replay side-effecting operations.

## Response channel and distributed work

Extend existing transport-neutral Forge envelopes with a versioned Lotus profile and negotiate support. Do not remove or proxy the current translation WebSocket through a second network hop. Proposed operations: lotus.describe, lotus.publish, lotus.bind, lotus.unbind, lotus.offer, lotus.lease, lotus.request, lotus.chunk, lotus.ack, lotus.cancel, lotus.resume, lotus.close, lotus.credit.receipt. Names are illustrative; use current correlation IDs and state-update conventions.

Control plane: discovery, bindings, offers, reservations, Wind updates, peer movement and feedback. Data plane: request payload/reference, stream/chunk, acknowledgment, error and cancellation. A persistent channel multiplexes multiple in-flight request IDs with independent sequence, deadline and flow-control windows; stream chunks for one request are ordered as its contract requires, while different requests complete out of order.

| Record | Required proposed fields |
| --- | --- |
| Request | instanceId, manifestRevision, requesterSessionId, requestId, Axon/capability/profile ref, input or scoped immutable inputRef, parameters, deadline/relative budget, idempotency key, accepted grant/lease ref, source/scene epoch where applicable |
| Chunk | requestId, chunkId, dependencies, sequence, attempt/leaseEpoch, input revision, contributor DID/device, model/runtime/profile fingerprint, payload/resultRef, checksum, terminal flag, status and provenance |
| Ack / cancel | requestId, chunk/sequence, accepted fence, reason/status, cumulative accepted cursor, credit/flow allowance where needed |
| Claim | chunkId, owner, participant, leaseId/epoch, expiry, resource reservation and authorized input scope |
| Progress | accepted result references, pending/dependency graph, remaining demand, authorized visibility, expiry and policy |

Use length-prefixed bounded binary or existing serialized frames over the secure transport, not extra payload encryption; explicit max frame, queue and context sizes, capability/schema version, compression limits and no arbitrary file paths or remote code execution. Receiver validates identity/scope, generation/epoch, hash, schema, deadlines, cancellation and request ownership before consuming; malformed, duplicated or late chunks cannot mutate committed output. Credits are separate from transport flow-control credits.

Each Astro may respond to an eligible Axon need with an offer; the request owner (or explicitly delegated coordinator) grants a bounded expiring claim on a ready chunk. This per-request arbitration prevents independent peers all executing the same expensive task. It can be implemented locally in the Roots service and is not a centralized network service. Store accepted progress as append-only signed/idempotent contribution events plus revision-bound projections, using the existing Tree storage conventions when appropriate. Only accepted, retained, authorized artifacts may be replicated. Lost claims can be reassigned with a new fencing epoch; old attempts may finish but cannot commit. Prefer small checkpointable operations and structured DAG dependencies; no exactly-once computation guarantee. Dedup acceptance, not execution. Avoid retrying side effects unless idempotent or explicitly reconciled.

Parallelize independent elements/segments, research subproblems and verification. Sequential operations can pass references to accepted intermediate state; recursive subordinate Lotuses inherit or narrow scope and share a bounded parent budget. Redundancy requires explicit budget and an independent verifier; distinguish duplicate echoes from evidence. Partial stream output can be presented speculatively only where the consumer supports rollback/fencing. A single autoregressive sequence cannot simply add token rates across GPUs: keep decode state pinned to a compatible provider unless verified state/checkpoint migration or actual distributed inference is implemented. On failure restart from an accepted application-level prefix only if compatible with the operation; do not claim bit-identical generation. Models and tokenizers may differ, so never mix arbitrary raw token IDs or KV caches. Independent translations can preserve context/glossary across chunks and render by stable element ID. Speech must preserve utterance/segment order, clock/sample indices, bounded jitter buffer, voice identity and discontinuity behavior; live frames must not wait on an unrelated slow chunk.

Applications can address a persistent Lotus through a local service handle (illustrative): `roots.OpenLotus("translation").RequestAsync(input, cancellation)`. Add a local OpenAI-compatible adapter for supported capabilities (/v1/models, /v1/chat/completions, /v1/embeddings, /v1/audio/speech, /v1/audio/transcriptions) only when request/response/stream compatibility is tested. Advertise exact supported profiles rather than pretend all models support all endpoints. Request model selection can be explicit (pinned model digest/profile/node) or capability-based under policy. No silent provider/model downgrade or cloud fallback.

## Astro capacity and retained intelligence performance

Every node can maintain a compact, live inventory of intelligence production per compatible model/capability. Measure output tokens/s and prompt processing tokens/s separately; also audio seconds processed/generated per wall second (define ratio; greater than 1 is faster than real time), frames/s, embeddings/s, retrieval ops/s, and bytes/s. Measure time to first token/audio/result, queue wait, RTT, jitter, p50/p95/p99 completion, input size/context, cold/warm model, runtime/quantization, observed quality with sample count/confidence and current availability. Include units, window, source and expiry. Distinguish advertised, locally observed and independently verified metrics. No universal token equivalence across models.

Astro reserves shared underlying resources rather than summing incompatible advertised rates. A GPU with multiple model profiles has correlated capacity; record GPU/accelerator/resource group, residency, memory/headroom, engine limits, CPU/power/thermal state, foreground workload and leases. Model weights, KV cache, activation/scratch and OS reservations all count; track free/committed capacity and adjust on contention. A reservation is conditional on admitted hardware and lease/SLA, not an unlimited guarantee. Support opportunistic, reserved, continuous, burst, deadline and verification profiles, with provider-side enforcement, backpressure, priority fairness and bounded queue. Local user/game takes precedence: stop new claims, release/yield at safe chunk boundaries, cancel/preempt if allowed; do not falsely claim instantaneous GPU preemption. Reassign future chunks to other nodes without rebinding the application.

Each node keeps a sparse per-category intelligence performance index (operational Astroengram projection):
- Most recent verified/observed operation and significant evidence-linked contribution, plus a bounded rolling aggregate and sample support; avoid retaining every operation or publishing private inputs.
- Capability, exact model/profile identity and conditions, source/result refs when shareable, node/DID, route/next-hop, distance/RTT, accessibility/grant and availability expiry.
- Separate observed local provider performance from hearsay/transitive reachability and current route quality; stale routes are hints, not authority. Keep top-k candidates and compact bridge summaries by category. Recompute when device moves; expire and decay measurements. A node can know a reachable neighbor has access to a specialist without storing every peer or request.
- Honey reinforcement rewards verified useful results, correction/reliability and successful resource agreements; do not collapse performance, trust, social rating and credit into a single score. Keep negative/contradictory evidence and allow revision.

Astro estimates end-to-end completion (queue + transport + prefill + generation/operation + assembly) and deadline/quality feasibility. It selects authorized compatible local/cache, known trusted peers, reciprocal or voluntarily shared capacity, and optional paid capacity if explicitly allowed. Axon propagates only remaining unmet demand with bounded depth/fanout and deadlines, not every request. Wind qualifies priority, context budget and constraints; when need is met or cancelled its signal diminishes. Known warm routes may bypass background discovery; no speculative duplicate execution by default. Cost, privacy and latency are independent constraints.

## Content identity and retained response knowledge

An observed content item can be recognized across languages, applications, partial OCR and edits using original source, stable source author ID and original publication time (normalize UTC while retaining original precision, offset, provenance and uncertainty). Prefer a verified native content ID/link when available. A canonical source+author+timestamp digest is a provisional alias, not proof of uniqueness; same-author same-time posts, rounded/relative time, edits, reposts, clocks and collisions require disambiguation using content fingerprints and evidence. Never silently conflate authors or posts. Keep native identity, logical Roots ID, content revision/hash, capture occurrence ID and semantic candidates separate. Lily resolves aliases and partial descriptions, with uncertainty and reversible merge/split; semantics are hints. Index eligible content by source/author/time ranges and revision; no public private Experience inventory.

Associate authorized retained translations, summaries, observations, verification, research and generated audio references with the logical content and exact source revision. Reuse key includes operation/profile, source content hash or verified revision, language, relevant context/glossary, model/version if required, access scope and output format; invalidation follows changes, not merely visual position. Share compact availability references or hashes only where disclosure is authorized. Reuse cached accepted knowledge instead of executing another model when compatible; old results remain provenance, not necessarily valid current answers. No persistent capture or publication when Experience is disabled/not consented; bounded private translation cache follows its independent policy. This augments the existing Surface element hash cache and dynamic scene IDs rather than replacing scene identity with publication timestamp.

## Real-time Surface and speech integration

First implementation target is existing Windows Surface / desktop gateway, then Android/browser and speech. Keep existing four parallel translation worker behavior, scored v2 binary WebSocket, dedicated out-of-order reader, independent cache-delivery/render path, language handling and stable optical element/scene epochs from [Dynamic Surface](desktop-surface-dynamic-scene.md). Do not reintroduce HTTP translation fallback, polling, serial dispatch, extra pixel checks, or translation coupling to Experience capture. Retain all short-label behavior and cache delivery. Local Roots host exposes a persistent translation Lotus backed initially by the existing model/stream; then select remote authorized providers inside the host, not a new rendering process or UI thread. Requests stay event-driven, can complete out of order and are correlated to the current element; stale source epochs are fenced before painting. Existing local translation continues if peer discovery fails. Speech uses existing authorized capture/separation/STT/TTS adapters; preserve background and original audio according to verified routing.

Keep Mesh/Axon advertisements, Astro route updates, history/credit writes, performance aggregation and model loading in background workers. Hot path is in-memory Lotus handle lookup, approved route/lease snapshot, existing correlation/request serialization, stream send, result match and delivery. No wait for a batch to fill, global lock, disk/network lookup or extra handshake per request. Use atomic route snapshots, bounded per-route queues, event-driven replenishment, warm connection/model where budget allows; local cache hit can skip remote inference entirely.

Engineering target (not measured): <=1 ms p95 incremental warm local dispatch/response routing overhead against the existing Surface path, measure p50/p95/p99 and separately report RTT/relay, queue, model, cold connect/model, OCR/change detection and compositor delay. No extra network round trip for an established path. Benchmark baseline vs Lotus wrapper on same hardware/input, cache hit/miss, tiny labels, bursts and four+ concurrent elements; verify first translation, last translation, stale result count, frame time, cancellation and no serial regression. Wired LAN/Wi-Fi/WAN overhead depends on actual route; cold discovery cannot meet the same target. Real-time rate agreements reserve sufficient capacity if admitted, not identical latency on every network.

## Participation index and discovery experience

Each Lotus maintains a scope-filtered participation projection separate from manifest revision: peer/DID/controller ref, role, bound Axon refs, first/last participation, evidence-linked accepted contributions, capability/profile, historic performance, available capacity/expiry and authorized locator hints. Store signed join/leave/offer/receipt events only as permitted; distinguish historical membership from live availability. Authorized users can view, browse and acquire a Lotus's eligible participants and merge verified hints into their local peer index. Reverse indexes Lotus -> nodes, node -> permitted Lotuses, node -> demonstrated capabilities, Axon -> eligible relationships; paginate, compact, expire and reconcile revisions. Public counts are partial observed coverage, not total network population. No public history of private membership, online presence, friend graph, identity correlation or precise location; allow pseudonymous/scoped identity when supported and revocation/deletion of local projections. Exported records may not be recallable.

Extend Network Explorer as Intelligence Explorer: browse published Lotuses, nodes, exact model/profile/digest and observed quality, hardware hints if disclosed, latency, throughput and freshness; demo in a sandboxed, rate-limited playground; view permitted participation; join node/Lotus or bind eligible Axons, volunteer or consume capacity. Filters include local/trusted/public, free/reciprocal/paid, capabilities and privacy. Clearly label advertised vs measured information, offline/stale, access scope, current queue and price/budget. A demo is an actual authorized bounded request, not arbitrary uploaded code, model activation, file access or implicit sharing. Optional website directories expose signed descriptors/linking only. Retain relationships after a particular request/manifest closes only according to participant agreement.

## Intelligence seeding, credit, and optional cost recovery

Joining a Lotus can bind to its eligible Axons; a node can subscribe to many dormant purposes, accepting work only within its local Astro budget. Seed intelligence through compatible retained knowledge, computation, translation, curated evidence, verification or other useful deliverables. When a contribution is accepted, recipient/authorized Lotus controller issues a signed acknowledgment; contributor retains it in Roots. A proposed receipt includes version, unique receipt/contribution ID, issuer/recipient and contributor DID/device, instance/revision, Axon, request/chunk and accepted result digest, capability/profile, actual metered quantities and units, timestamps, evaluation refs, agreement/credit policy version, accepted/rejected state and signature. Independent verification can supplement acknowledgment; a valid signature is not proof of usefulness or metering.

Start with bilateral/Lotus-scoped nontransferable reciprocity records, no global balance or blockchain. Distinguish service capacity, useful contribution credit, verified reputation/Honey, Doxa, financial liability and actual settlement. Tokens alone do not establish value; avoid rewarding verbosity, fake work or repeated cache answers to self. Deduplicate accepted contribution/receipt keys; validate signatures/controller, agreement, budget and accepted result, no double counting; support corrections, disputed/reversed receipts and auditable projections. Apply limits for new peers, Sybil/collusion/self-dealing and unverifiable metrics; do not treat unverified self-reports as spendable credit. User controls sharing and visibility of receipts. Credit can inform Astro's fair priority or reciprocal access only within an agreed policy, not an automatic obligation, global social rank or guaranteed debt.

Families/friends can form persistent private resource-sharing Lotuses: local children gaming or another foreground workload cause the provider to yield, a trusted friend's idle GPU takes over requests; overnight the local desktop can contribute to the friend's research under quotas. The requester keeps the same endpoint across networks. Separate personal/family/friend/public research agreements, permitted models and input rights. Private Experience stays local by default, remote providers can ordinarily read the input they process, and sharing idle compute does not imply sharing a filesystem or private knowledge.

Optional cost recovery/paid reserved capacity extends [economy and bounties](economy-bounties.md) only after separate legal, privacy, accounting, dispute and provider approval. Free/local/reciprocal modes must work without money. Explicit prices, units, billing caps/currency, acceptance criteria, cancellations/refunds, settlement terms and signed mandate with expiry/revocation before spending; no automatic fees from merely viewing/joining. Enforce budgets at admission/reservation and stop before exceeding them; aggregate small accepted receipts for periodic external settlement rather than require a payment per token. No assumption of custody, transferable token, regulated financial service, or guaranteed tiny price. Always show actual cost/consent and never conflate paid access with truth.

## Device-first intelligence

A small phone/laptop can maintain its own local understanding and specialized functions even if sophisticated reasoning is remote. An illustrative 4 GB inference-memory budget on a device-accessible NPU/GPU is a target, not a claim of dedicated 4 GB tensor cores or a universal hardware feature. Quantized small language models, PLaMo/tiny translation, embeddings, STT/TTS and OCR/vision may be loaded on demand; account for weights, KV, scratch, runtime compatibility, memory bandwidth, thermals, battery and OS budget. Do not assume all models fit concurrently or a given NPU supports a model. Astro controls residency and prefers fast local operations; local Lily/Roots recognition can retrieve results without a model. Keep useful offline behavior and no mandatory website; escalate complex or unavailable work only within the Lotus scope. Future OS assistant integrations can use the same logical endpoint and explicit platform permissions rather than assume unrestricted device control.

## Qualification and staged delivery

All items below are proposed and additive; retain the existing N1–N3, A1/A2 work and validation gates in [architecture](architecture.md). A local-only implementation should be usable before public seeding. Extend existing test projects and no new independent scheduler service by default.

| Stage | Deliverables and acceptance gate |
| --- | --- |
| L1 — Local persistent Lotus | Versioned manifest/handle, scoped observation/rules, reusable translation endpoint, lifecycle/cancellation, correlation and parallel dispatch; baseline vs warm overhead, cache and four-worker Surface regression tests. No remote behavior required. |
| L2 — Astro & identity | Existing DID/peer and grants, live capacity/lease/expiry measurements, operational performance index and route snapshots; synthetic fairness/resource overcommit, foreground-game yield, cold/warm measurements; preserved model pins. |
| L3 — Mobile peer mobility | Bounded announcements, signed movement/peer deltas, optional direct/relay route, reconnect and lease fencing; two real devices across LAN/Wi-Fi/Internet transitions, sleep, stale/replay/rogue address and permission denial; no manual IP requirement where discovery works, local fallback otherwise. |
| L4 — Swarm responses | Authenticated multiplexed streams, scoped Axon bindings, concurrent independent chunks, DAG and result receipts; two/three providers with heterogeneous capacity, loss/retry, duplicate/late/malformed output, cancellation and out-of-order Surface/ordered speech tests, no unauthorized replication. |
| L5 — Explorer & publication | Local/optional website discovery with signed manifests, permission-filtered history/index, model playground and bounded demos, OpenAI-compatible adapter conformance, private existence/metadata leakage and revocation tests. |
| L6 — Reciprocal sharing | Signed useful contribution receipts, local bilateral credit, independent outcome measures; duplicates, forged/fake claims, collusion, Sybil, disputes, refusal and foreground resource priority tests. |
| L7 — Device-first & optional paid | Memory/power/accelerator benchmarks, offline small model plus trusted fallback, friend/family sharing tests; separate sandbox settlement, price/cap and revocation tests before any real payment. |

Cross-cutting: characterize per-capability quality and model compatibility, hot-path latency distribution, queue limits, sustained rate/jitter, memory and energy, multi-device interruption, revocation race, malicious peer/oversized frame, public/private separation, independent verification and local fallback. Simulate unavailable tracker/website, rotating IP, abrupt power loss, no NAT traversal and insufficient capacity. Publish conformance examples and independent implementations before treating the profile as stable. Do not enable global discovery, anonymous remote execution, new money handling or new private-data sharing merely because a schema exists.

Open decisions: canonical serialization/signature domain and extension negotiation; exact mapping to existing Forge/Axon/Whirlwind envelopes; requester delegation/checkpoint schema; capability and tokenizer identifiers; production NAT/relay profile; measured route/lease thresholds and rate estimator; participation privacy and retention; verification and bilateral credit policy; actual platform NPU support and hardware measurements. Keep existing legal terms and model licenses unchanged.

**Principle:** a Lotus establishes the purpose; Wind directs, Axons propagate what remains needed, Astros allocate the intelligence, and Roots retains the continuity. Intelligence may move through different machines and processes while the application continues to address the same purpose.
