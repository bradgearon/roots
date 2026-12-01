# Roots binary records — first negotiated profile

Status: experimental implementation on the Lotus branch. Copyright (c) 2026 We Develop Software LLC. All rights reserved. Do not call this a stable wire standard before independent implementations and compatibility fixtures pass. The machine-readable allocation registry is [protocol/roots-binary-v1.json](../protocol/roots-binary-v1.json). This is an additive shared representation, not a new Mesh, transport, scheduler or identity system.

## Principles

Encode once at the boundary where a stable representation is needed. Pass an owned immutable byte buffer or a borrowed span/view; do not serialize and deserialize between Lotus, Axon, Astro, Lily, capture, Tree or Whirlwind unnecessarily. Keep frequently scanned fixed-width columns separate from variable text/PCM/tensor payloads. Roots may retain the exact authorized bytes with indexes; do not automatically persist capture, prompts, private routes, credentials, or participant history. Signed bytes remain unchanged when retained or forwarded. Storage/transmission/authorization are separate; use the existing secure transport, no second application payload cipher. Keep SQLite, GGUF, native GPU/PCM buffers, provider JSON APIs and human-readable configuration where appropriate.

## Record envelope (20 bytes)

All inner numeric fields are explicit little endian, unsigned unless noted. Never use native struct padding or compiler layout on wire. UUID bytes are RFC 9562 order (not mixed-endian .NET Guid bytes). Lengths are bytes, timestamps are signed Int64 Unix milliseconds, floating-point is IEEE754 binary64; profile-specific ranges and missing values are defined explicitly.

| Offset | Field | Width |
| --- | --- | --- |
| 0 | ASCII RBIN | 4 |
| 4 | Envelope major version (1) | u16 |
| 6 | Allocated record type | u16 |
| 8 | Record schema major version (1) | u16 |
| 10 | Flags (0 unsigned; 1 P-256 signed) | u16 |
| 12 | Body bytes, including optional extensions and signature | u32 |
| 16 | Core bytes | u32 |

Body = core + optional extension sequence + optional 64-byte P-256/SHA256 IEEE P1363 signature. Signature covers the exact header/core/extension bytes, not the signature trailer. The envelope magic/version/type/schema provide the signature domain. Verify with an independently authorized key; signature validity alone does not grant access. Unknown envelope/schema/flags fail closed. Extensions: tag u16, flags u16, length u32, value bytes; tags nonzero strictly ascending unique, flags 0 optional. Unknown optional fields can be skipped but must remain in retained signed bytes. Critical/unknown flags rejected until understood. Add optional fields using allocated tags; never change established core offsets, IDs, units, or meaning; allocate new schema/profile for incompatible changes. Validate total, nested lengths, ordering, UTF-8, finite numeric bounds and resource limits before allocation or consumption. Global record bound 16 MiB; transport/type-specific smaller bounds apply. Larger blobs use separate bounded chunks, not an oversized control frame.

## Mesh references and snapshots

Do not put IP addresses in peer identities, Lotus membership, capability, participation, receipt or graph records. Addresses/multiaddrs are replaceable scoped transport locators behind Mesh resolution. Identity namespace is a u16 scheme + u16 byte length + raw canonical identity bytes. Registry distinguishes existing TLS certificate SHA256, REP public-key SHA256, libp2p binary PeerId, opaque UTF-8 DID and Iroh key. They are not automatically aliases. Validation of method, key possession and signed alias/enrollment belongs to identity authority. A byte match across different schemes does not identify the same peer.

**0x0101 dictionary snapshot** core: 16-byte dictionary UUID, u64 revision (>0), u32 count (<=65536); then sorted unique identity entries, ordered first by scheme then unsigned lexicographic bytes. Snapshot immutable within its authorization scope; receiver retains original bytes plus offset index. **0x0102 peer set** core: same dictionary UUID/revision, u32 count, contiguous strictly increasing one-based u32 indexes. Zero reserved. Index only means something in that exact snapshot; no reuse across revisions, processes or recipients. No implicit route/permission. A signed portable record uses full typed identities or a separately authenticated digest-pinned dictionary; do not sign mutable index meaning. Later signed snapshots/deltas need owner, scope, predecessor revision/hash, expiry, revocation/tombstone, resync on gaps, and bounded partial coverage. Do not infer permission from presence, discovery, or identity deduplication.

## Live codecs

**0x0201 Astro status**, signed, core 208 bytes plus ASCII model name (1..128). Private Mesh TLS identity profile, independent of REP/DID reconciliation.

| Offset | Contents |
| --- | --- |
| 0,36 | Sender and recipient typed refs: scheme 1, len 32, raw digest |
| 72 | Nonce, raw 32 bytes |
| 104,112 | Issued/expires Unix ms i64 |
| 120 | Capability u16 (1 translation) |
| 122 | Backend slots u16 (0 unknown, <=256) |
| 124 | Flags u16 (bit 0 model digest present; others forbidden; compute disabled) |
| 126 | Model name byte length u16 |
| 128 | Model SHA256 raw 32 bytes (all zero when absent) |
| 160,168,176 | Sample weight i64, prompt tokens i64, prompt duration f64 ms |
| 184,192,200 | Output tokens i64, output duration f64 ms, observation Unix ms i64 |
| 208 | Model name bytes |

Use existing grant, authenticated pinned TLS and member proof; recipient, nonce, identity, expiry and measurements validated as before. Same raw signed frame held in the existing private report cache until expiry; not persisted or public. Peer-reported timing not independent benchmark, and no remote compute grant.

**0x0301 knowledge inventory** unsigned within authenticated session. Core prefix u32 total, u16 row count (<=256), u16 flags (bit 0 more). Then count fixed 44-byte rows followed by packed UTF-8 topic arena. Each row: raw 32-byte SHA256 ID; u16 demand <=1000; 3 lowercase ASCII language bytes (zero third byte for 2-letter code); reserved zero byte; u16 topic byte length; u32 offset relative to start of core. Topics contiguous without padding/gaps, 1..120 UTF-16 code units and <=360 UTF-8 bytes, sorted unique IDs. More requires nonempty page; cursor is last raw ID. IDs and demand can be read without allocating topic or decoding a JSON object. Preserve existing graph identity hashes and cursor semantics; current Tree API still uses hex IDs and strings, convert at that boundary. No change to what the private Mesh shares.

### Negotiation and compatibility

On existing private Mesh TLS v1, request opts in with `binary_status_v1` or `binary_inventory_v1`. After existing member proof, server returns small existing JSON response marker plus ordinary big-endian length-prefixed raw RBIN frame immediately, no extra RTT. Legacy peers ignore opt-in and return old JSON; receivers accept old response only when no binary marker exists, not after invalid binary. Read/validate whole binary frame before reuse of session. Existing authentication/control JSON and legacy want/need/deliver remain. Do not send new frames to unnegotiated peers. No new port, route, crypto or disclosure. Not all JSON is eliminated.

## Long-term migration map (allocate exact schemas only when qualified)

| Family | Existing location | Migration |
| --- | --- | --- |
| Identities, presence, Axon links, peer lists | DesktopMeshIdentity, AxonRegistry/PeerStore/Subscription, public footprints PR #22 | Typed reference table and scoped signed snapshots/deltas; preserve current protected credential store and publication policy |
| Public directory descriptors | native/whirlwind/src/directory.rs (JSON + hex) | Canonical signed binary records; separate negotiated/versioned DHT namespace or explicit dual read, no silent rewrite of old signed bytes |
| Astro capability, performance, leases | Astro local/peer, retained profiles | Measured numeric fields, shared resource-group ID, units/validity/source/time; exact profile digest, unknown values explicit, no permission by advertisement |
| Lotus, Wind, participant and work | LotusRecords, chunk ledger | Controller, scope, stable ID, manifest revision, capability/model, request/attempt/lease/sequence, deadline, payload reference, accepted result digest; signed receipts remain separate from payment |
| Knowledge manifests and archives | DesktopKnowledgeManifest, DesktopKnowledgeArchive, Android equivalents | Packed 32-byte IDs already exist; next binary partition root/count arrays, checkpoint and ack ranges, bounded binary fragment headers + payload arena, compression after packing; preserve prior hash domains and archive recovery |
| Observations and capture | SurfaceWire, native desktop surface, Experience Tree | Keep current binary socket/PCM/GPU; stable observation header and payload offsets, selective persistence and indexed retrieval; avoid text decode when unchanged; qualify legacy behavior first |

Use namespace record type ranges in registry, not separate magic numbers per feature. Future storage segments need a bounded append-only record/index contract with schema/scope, digest, offset/length, crash recovery and deletion/revocation; retain SQLite as current authoritative Tree until migration is verified. Use memory-mapped or pooled ownership only after lifetime and concurrency tests; never serialize a raw pointer or hold an unowned pooled buffer.

## Qualification

Independent fixture hex vectors for dictionary, peer set and inventory are in protocol/fixtures; managed checks compare exact encoded bytes, test mixed identity types, revision isolation, malformed lengths/offsets, UTF-8, extensions, signature/replay/expiry and legacy encoding. Native conformance check is an independent minimal reader; full C++, Java and Rust codec integration, mixed-peer and hardware tests, signed public descriptor/peer list exchange, binary archives, capture and storage migration remain future gates. Measure allocations, bytes, p50/p95 dispatch/transfer, CPU, cache and copy count versus the same JSON workload before making performance claims. No model/provider changes and no new remote execution.

## Archive profile extension

0x0302 manifest core is exactly 64 ordered rows of root SHA256[32], u32 count. The root digest still uses the existing ordered lowercase hex ID strings. 0x0303 archive core is u32 count followed by each u32 row byte length and row bytes. Each row has 84-byte fixed header: kind u8 (0 legacy, 1 fragment, 2 branch), reserved zero u8, four u16 UTF-8 field byte lengths, reserved zero u16, ID SHA256[32], provenance digest[32] (all zero for legacy), observed Unix ms i64 (0 legacy), then four contiguous UTF-8 fields. Legacy fields language/topic/text/link; graph fields source/external key/observed language/text. Derived graph fields are recomputed and existing ID/digest verified before retention. Unknown legacy envelope extensions use the legacy profile rather than silently dropping fields. The existing compression/hash/ack limits apply after packing. Negotiate per request with binary_manifest_v1 and binary_archive_v1; old peers ignore, new peers send marker then exact bytes. No extra RTT or new data scope. 0x0304 desktop checkpoint core u32 count, sorted 100-byte rows bucket u8, flags u8 (1 complete, 2 cursor present), reserved u16, remote/local/cursor digest[32] each. Cursor must belong to bucket, absent cursor all zero. Atomic .inventory.rbin written on existing checkpoint path; old JSON read if no binary file, invalid binary forces rescan. Android retains SQLite typed checkpoint rows. Public receipt archives still use existing JSON persistence/Tree projection; migration of durable content receipts remains separate from wire conversion. Independent graph fixture shared by Java/.NET verifies exact bytes.

## Public directory binary profile

The Rust DHT publishes canonical RBIN 0x0103 descriptor (scheme=3, raw PeerId length u16, revision/expiry i64 Unix ms, u32 capability bits=1 directory only, u16 display-name bytes, u8 topic count, reserved u8, raw peer ID, UTF-8 name and u8-length ASCII tags). 0x0104 wrapper core is u16 public-key length, u16 signature length, u32 inner-frame length, exact descriptor bytes, canonical libp2p public-key protobuf, raw libp2p signature. Signature covers exact inner frame, verified against expected DHT owner. Outer and inner frames currently require exact core (no unknown extensions until Rust extension parsing is qualified). No private locations or additional capability claims. A distinct /2 DHT key preserves old signed /1 JSON records. During migration publish both, query both in bounded batches, select newest verified matching public card (prefer binary at equal revision). Missing one version is normal. JNI/CLI still project verified records for display. Provider lists already use native binary libp2p PeerIds. Live signed public Axon footprint/peer-list exchange from PR #22 is separate and must be reconciled with that branch's existing publication scope before enabling; no private relationship listing inferred from discovery.
