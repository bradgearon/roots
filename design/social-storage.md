# Roots social storage — living channels and streaming data plane

Status: proposed implementation specification, 2026-12-11. No deployment or new runtime is claimed. Builds on [Tree](tree-of-life.md), [binary records](binary-records.md), [identity](decentralized-identity.md), [Whirlwind](whirlwind-exchange.md), [social policy](social.md), [transport security](transport-security.md), [economy](economy-bounties.md), and [living experience stream](living-social-stream.md). Initial limits and performance goals are hypotheses to validate.

## 1. Design intent

A continuously changing collection of social life and knowledge, not a page of media that is repeatedly downloaded. Browsing creates local experience and can activate relevant parts of the mesh. Published knowledge streams, native posts, replies, Doxa, collaboration, nearby opportunities and optional dating share a presentation plane, not a universal permission domain. User interests affect local residency and navigation. A dependable archival floor preserves eligible cold content irrespective of popularity.

Start with Cloudflare Worker + R2 + local SQLite, using existing public Whirlwind routes. No mandatory D1, globally replicated SQL cluster, Kafka, paid VPS or cryptocurrency at launch. Add sharded hibernating WebSocket relays when live push is enabled, and independent Linux nodes for sustained indexing, relaying or replication. R2 is an object store, not a pub/sub engine; the application provides synchronization. Separate durable truth, routing, query projections and ephemeral updates. No global total order or instant consistency across offline devices.

## 2. Responsibilities

| Layer | Responsibility |
| --- | --- |
| Native Tree core | Existing SQLite/C++ core extended through C ABI; separate social database or tables, transactionally applied events, projection and cursor queries. Private observations remain private. |
| Axon | Named content and range desires, subscriptions, route resolution, pending-interest coalescing, replica leases. Existing AxonDesire.Target is a peer digest; add a negotiated social request body rather than reinterpreting Target. |
| Whirlwind | Existing public Iroh/libp2p transport, authenticated exchange and bounded transfer; never expose internal compute mesh. |
| Astro | Disk, network, power and compute admission; opt-in seeding, per-device budget, measured health and costs. |
| Lily | Local topic/relationship discovery and incremental indexes; derived data has provenance and cannot alter author records. |
| Cloudflare Worker | Stateless edge verification, access/rate policy, conditional writes/reads, edge caching and sync routing; no full timeline reconstruction. |
| R2 | Durable hosted event packs, payload objects, immutable manifests and versioned shard heads. |
| DO / C# Linux relay | Durable cursor/outbox, subscriptions and fanout. Optional for initial storage; needed for reliable live push. |
| Local client | Disk-backed replica, outbox, limited resident UI state, feed composition, live projection notifications. |

Use TypeScript for Worker/DO, ASP.NET Core for Linux persistent services, existing native Tree C++ and Rust Whirlwind. No rewrite for speculative efficiency. Provider-neutral interfaces (ObjectStore, HeadCAS, ReplicaSource, SubscriptionRelay, LocalSocialStore). R2 Worker binding and S3-compatible origin adapter; filesystem fixture for integration tests. Web client uses IndexedDB or OPFS behind same logical contract. TLS and identity policies remain unchanged. Public replication first; sensitive data uses separately authorized, non-public stores.

## 3. Canonical records

Use existing RBIN conventions: explicit LE fields, exact signed bytes, P-256 IEEE P1363, SHA-256 content hashes, bounded validation. New record IDs allocated in protocol/roots-binary-v1.json only with codec implementation and golden vectors. Do not use mutable dictionary indices as signed identity. Apply delegated device authority and revocation checks; distinguish user and device. Proposed logical names, not an existing root:// parser contract.

| Record | Required semantics |
| --- | --- |
| SocialEvent | Namespace, authority, signing device/grant, sequence, kind, stable entity ID, causal predecessor revisions, timestamp, payload, scope, signature |
| PostCreated / Edited | Stable post ID from author and creation nonce; new signed immutable revision for every edit; reply/quote refs; media by hash |
| PostDeleted | Author-authorized tombstone, terminal for ID in v1; stale content never resurrects it |
| Follow / Reaction | Stable actor-target-kind key, explicit add/remove revision; deduplicate counts |
| PublishedKnowledgeRevision | Tree/Branch identity, source revision, approved shareable records/chunks and coverage, provenance/license, policy, manifest digest |
| Profile / Channel | Owner-controlled versioned metadata and policy |
| Moderation | Separate scoped service or recipient decision, not an author edit |
| Segment / Head | Pack digest, coverage, offsets, preceding manifest, generation and publisher signature |
| ReplicaOffer / Lease | Scope, range/digest, serving identity, expiry, availability, budget; advisory, not a grant |

Event ID hashes exact signed bytes; entity ID stays stable across edits; revision ID changes. Device sequence detects replay/equivocation, not total order. Concurrent edits retain causal heads, deterministic lexicographic event-ID tie break and explicit conflict indicator; merge via signed successor. Delete wins over earlier/concurrent edits. Validate authorization before projection. Client clocks never establish billing or eligibility. Initial caps: text 16 KiB, event 64 KiB, 16 media refs; reject malformed nested sizes/decompression bombs before allocation. Media separate verified blobs. Raw capture, private understanding, private translations and private relationships never automatically become public records. Only authorized and rights-cleared material can enter the published knowledge stream.

## 4. Channel-shaped storage (Willow + NDN principles)

Use namespace, subspace (author/controller), hierarchical path and time-range coordinates, inspired by Willow. Use named exact-content and range interests, cache hits and pending-interest aggregation, inspired by Named Data Networking (NDN). These are design inspirations, not a claim of Willow/NDN wire compatibility. Evaluate actual Willow reconciliation implementation and license with conformance vectors; do not import Willow prefix-deletion semantics into social tombstones. Native IP/TLS and Whirlwind remain the transport.

Logical names:
```
/social/v1/public/author/<identity>/event/<event-digest>
/social/v1/public/post/<stable-id>/revision/<revision-digest>
/knowledge/v1/public/tree/<tree-id>/branch/<branch-id>/revision/<digest>
/social/v1/public/channel/<channel-id>/<day>/<shard>/<pack-digest>
/blob/v1/public/sha256/<digest>
```

A channel is an authorized range subscription plus policy, not another copy of all posts. A post can be referenced by many channels. Primary author log is separate from derived topic/time membership. Following and personal interests stay local unless explicitly published. Channel references are repairable projections; raw knowledge remains authoritative.

Reconciliation exchanges canonical per-range Merkle summaries (digest/count/coverage/epoch), splits mismatches, transfers only missing verified events and rechecks. Start with time/author shards; evaluate Willow region-based set reconciliation to minimize messages. Never send private-interest summaries or advertise private ranges to public peers. An Axon names exact content or a bounded range, with deadlines, hop limit, nonce, request aggregation, cancellation and byte cap. Local cache -> authorized healthy peers -> edge/R2, with bounded hedging and fallback; no uncontrolled gossip. Named content is independent of route. Mutable head lookup requires freshness; valid old signatures alone do not prove currency.

### Residency and mesh growth

Separate pinned author-owned, durable cloud/archive, community-leased, demand-cache and ephemeral viewport classes. Content has one local byte representation per scope; channel references do not duplicate payloads. Initial hosted durability floor: public posts accepted by hosted service are retained under stated retention/deletion policy even when no peer cares. Optional independent archive for provider loss; R2 replication alone is not an independent backup. Cache placement score may combine recent explicit demand, local relevance, coverage improvement, healthy independent replicas, transfer cost and disk pressure. Do not expose a reader's interest score. Cap disk, network and CPU; pinned and contracted data is not evicted without replacement/lease expiry. Peer replica counts are observations, not guarantees. Expiring advertisements plus challenge checks; pay for verified service only in later funded economy. Popularity cannot remove archival floor. Peer eviction does not delete canonical content.

## 5. R2-only durable starting point

Initial object layout:
```
v1/public/packs/<sha256>
v1/public/blobs/<sha256>
v1/public/manifests/<sha256>
v1/public/heads/<partition>
v1/public/checkpoints/<partition>/<sha256>
```

Partition by stable author hash and epoch; fixed initial shard count (e.g. 64), schema-versioned expansion with dual read during migration. Only public records in public namespace; bucket itself private behind gateway. Do not globally cache mutable heads or authorization-sensitive responses; immutable public object content may be cached by digest with bounded expiry and moderation purge policy. Client can fetch validated ranges or bounded chunks, not list all R2 objects.

Write sequence: (1) validate signature, authorization, sequence and quotas; (2) conditional-create immutable event pack and bounded manifest; (3) atomically CAS head using current R2 ETag (If-Match / If-None-Match); (4) acknowledge durable commit only after head CAS, then notify. Lost CAS reload head and rebase validated pending batch; bounded retries and retryable overload. Orphan unreferenced packs harmless until grace-period GC; never advance head to missing object. Retry same event ID with idempotent result; index device sequence/event membership in immutable checkpoint + bounded suffix, updated in same head CAS; never assume ETag is a content hash. Shard head is sole commit point, not a multi-object transaction. Crash between CAS and notification recovered by reconnect/head catch-up and optional durable relay outbox. Acknowledgment differentiates local pending, replicated, cloud committed, rejected. No "posted" durability claim for memory-only writes.

Batch modest hot packs (e.g. 64–256 KiB or 100–250 ms with max delay) when using relay; R2-only stateless gateway must commit individual or client-batched requests without waiting for worker lifetime. Compact cold packs to 1–4 MiB with manifest offset index, immutable pack digest and bounded index pages. Do not concatenate all history into one object. Compaction writes replacement snapshot and CAS publishes; retain prior generations until reader leases/grace expire. Keep logical event/revision IDs stable across packing. Deletion tombstones immediately suppress visible results, invalidate current indexes/cache; physically purge hosted content through policy-driven repacking, object expiry and backups schedule. Independent peers may keep already downloaded public bytes; explain limitation. Never store dating/proximity records in public immutable packs.

## 6. Live update plane

R2 has no persistent push subscription. First stage: conditional head fetch on foreground/reconnect, bounded adaptive intervals. Peer subscriptions may deliver live events directly. For cloud live experience, add DO WebSocket Hibernation or provider-neutral C# relay. Partition fanout by channel/shard; split hot fanout groups and avoid one global object. One multiplexed authenticated session per client, priority frames and bounded subscriptions. No per-post connection. DO state survives hibernation in persisted subscription/cursor metadata. Revalidate on wake/reconnect/policy change.

Messages: Subscribe(scope, channel/range, cursor, byteCredit), SnapshotBegin(head), SnapshotChunk, Delta(entityId, revision, kind, partition, sequence, optional small signed event), Invalidate, CursorAck, Credit, ResyncRequired, Unsubscribe. Do not allocate protocol IDs before fixtures. Deliver at least once; idempotent event apply and persisted cursors. A channel relay sequence is not global canonical event order. Snapshot fence: subscribe and establish watermark; load snapshot at that watermark; replay buffered later deltas; if backlog exceeds limit send resync instead of silently dropping. Head CAS committed before notifying; optional provisional peer data marked pending until durable. Lost notifications repaired from head and range summaries; reconnect resume per partition, or snapshot if retention window exceeded. Bound per-session queue (e.g. 256 KiB), coalesce superseded updates by stable entity and preserve tombstones/policy revocations. Disconnect slow clients with resumable cursor. Apply policy before any payload or existence hint; separate sensitive subscription domains.

## 7. Read and memory architecture

Disk is the collection; RAM is a small sliding window. Read visible rows immediately from SQLite projection; stream metadata/text in bounded cursor pages (e.g. 24–48), lazy media/large knowledge payloads via exact digest interests, bounded directional prefetch and cancellation on scroll/navigation generation. Never load complete channel, entire Tree or all followers into memory. Cursor key includes stable sort tie-breaker and snapshot generation; stable anchor on late insertion. Indexed query uses keyset seek, not OFFSET scan. Incremental UI keyed by entityId, revision-aware memoization, per-row change notifications and batched layout changes. Edits update existing row, new items show a non-jumping new-content indicator while reading, deletions remove/redact stale row, reactions update counter projection. Local outbox optimistic state clearly marked; reconcile conflicts/rejections without reloading page.

SQLite transaction: validate record -> insert exact bytes once -> update post/knowledge projection and channel membership -> write change journal + cursor -> commit -> emit targeted observation. Persist cursor only with committed data. Bounded native buffer ownership, spans/views across C ABI, explicit release, no JSON round-trip in hot loop; native/web platform stores implement same logical contract. Start with compression per bounded pack, not whole-history decompression. Avoid repeated full-text indexing on unchanged revision; optional FTS and semantic projections update incrementally. CPU-only baseline; model inference never on mandatory feed delivery path.

Proposed starting budgets: 64 visible/near-visible row projections; 8 MiB text/decoded metadata cache; 32 MiB decoded media on mobile (adaptive); 2 MiB incoming buffers; 3 foreground transfers, 1 background; local disk cache 256 MiB configurable excluding pinned items; 32 active channel subscriptions, consolidate ranges. Low-memory mode halves discretionary caches, cancels speculative work, preserves durable outbox and visible row. These are tunable initial budgets, not universal platform memory promises. Measure RSS/GC, SQLite query cost, network bytes, render latency, cold/warm route timing.

## 8. Economics and independent hosting

Measure cost by operation, not just raw storage. Approx model: Worker invocations + CPU + R2 class A writes/list and class B reads + GB-month + relay messages/duration + origin and moderation/backup. Coalesce head reads, cache immutable packs and serve peers where permitted; batching limits both R2 write amplification and latency. No unlimited automatic seeding on cellular. Add Linux node when measured hot fanout, indexing, CAS contention or relay economics justify it; it implements same named source, manifest, cursor and receipt contracts. Keep portable signed exports and independent bootstrap/origin routes; fail over without changing content IDs. Cloudflare is a hosted participant, not the entire Roots network.

Creator appreciation and infrastructure compensation use separate funded accounting per economy-bounties.md; raw impressions, browsing activation, cache hits and AI quality scores do not create financial entitlement. Explicit appreciation, tips, subscriptions and verified accepted service receipts. Payment ledger is strongly consistent, separate from eventually consistent content, with fraud review and payout batching. No inferred dating or private-interest data used in financial ranking.

## 9. Implementation sequence and acceptance

1. Protocol + native local store: signed fixture codecs C#/C++/Java/TypeScript, revision/tombstone/causal tests, transactional outbox, cursor queries and targeted UI changes.
2. Worker/R2 public text and approved knowledge manifests: CAS concurrency, duplicate retry, orphan recovery, bounded reads, deletion and restore from independent export; local+cloud two replicas with offline edits and gap repair.
3. Whirlwind named desires and selective channel reconciliation: same bytes and IDs across gateway/peer, no redundant payload copies; network partitions, revoked scope, corrupt peers, budget enforcement.
4. Live relay and unified stream: subscribe/snapshot/delta/reconnect, no full reload on edit, scroll anchor stable, bounded buffers/slow client resync, near-visible prefetch cancellation.
5. Experience-driven local activation and knowledge navigation, opt-in publishing/serving; separately gated proximity/dating overlay per living-social-stream.md. No raw private experience leakage.
6. Production qualification: cross-platform device soak, fault injection, cost and latency measurement, moderation/deletion/abuse and accessibility review; independent node failover. Later payment integration subject to separate funded/legal/security gates.

Targets to test (not observed benchmarks): cached text first screen p95 under 100 ms after local store opens; same-region committed update to visible row p95 under 500 ms on healthy connections; offline local creation immediate; stable memory over 10k scroll records, no full-history allocations; 10k concurrent simulated subscriptions partitioned by relay with reconnect storm, bounded queues and no missing durable deltas after catch-up. Load tests 1/10/100 writes/s, hot shard, 100k+ stored records and 10M synthetic archive metadata; report actual CPU/RSS/bytes/operation costs. Never silently drop deletion, permission invalidation or durable updates.

## References

- Willow data model and grouping: https://willowprotocol.org/specs/data-model/ and https://willowprotocol.org/specs/rbsr/
- NDN architecture: https://named-data.net/project/archoverview/
- R2 consistency and conditional commit: https://developers.cloudflare.com/r2/reference/consistency/ and https://developers.cloudflare.com/r2/api/workers/workers-api-reference/
- DO WebSocket hibernation: https://developers.cloudflare.com/durable-objects/best-practices/websockets/
