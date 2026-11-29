# Decentralized identity, device association and channel promotion

Status: proposed implementation plan, 2026-11-29; not implemented. See [architecture and roadmap](architecture.md), [root:// protocol](root-protocol.md), [Whirlwind exchange](whirlwind-exchange.md), [product](product.md) and [transport security](transport-security.md).

## Goal and invariants

Recognize the same participant across Android, desktop, server and future independent Roots/Anaiero implementations. A participant may promote a user, device or Axon to establish more complete Axon (knowledge desires, subscriptions and exchange) and Astro (capability discovery, resource allocation and authorized work) relationships. Identity must be independent of a specific transport, installation, website, company or authentication provider.

Every installation operates without registration, an identity server, blockchain, DNS lookup or website account. Website linking and a self-hosted account-management instance are optional convenience features. An account provider cannot unilaterally assign, transfer or recover a decentralized identity. A DID proves control of cryptographic keys, not a legal name, reputation or entitlement to resources. Anonymous/pairwise participation remains possible. Public-by-default eligible knowledge and Axon advertisements do not make identity bindings, private data, credentials or compute grants public.

## DID profiles and existing foundation

Use [W3C DID Core](https://www.w3.org/TR/did/) for identifier syntax, DID document verification methods and resolution contracts; DID Core does not define a single registry or authorization system. Use the [did:key method](https://w3c-ccg.github.io/did-method-key/) for self-certifying device keys (and initial user authority keys). A did:key document resolves locally from the encoded public key; it cannot rotate its embedded key in place. Do not equate its immutability with revocable device membership.

Current code to extend, not replace:
- `src/Wds.Roots.Host/Tree/DesktopMeshIdentity.cs`: persistent P-256 ECDSA mesh certificate, fingerprint, enrollment/member grants and challenge proofs.
- `android/contextual-overlay/src/main/java/com/wds/sixstars/contextoverlay/EncounterService.java`: Android Keystore signing key and encounter discovery/exchange.
- `src/Wds.Roots.Host/DesktopTlsIdentity.cs`: persistent desktop TLS endpoint identity.

Inventory all existing Android/desktop mesh, encounter and Whirlwind identities before unification. Derive supported did:key encodings from suitable existing public signing keys (P-256 or Ed25519, according to the method and platform support); never derive a DID from a TLS pin, token, account ID or arbitrary hash and call it did:key. Where a separate application signing key is needed, create it in the platform keystore and link the legacy identity by proof of possession. Preserve existing pins, grants, Axon files, peer IDs and connection behavior; an identity migration must not silently regenerate keys, re-enroll peers or change the TLS protocol.

### Stable participant identity

Distinguish a participant from its current authority keys and devices. A person, organization, service or Animon may have a participant identity; an Axon is a separately identified resource under a controller, not automatically a person. Device DIDs are independent and never share a participant's authority private key.

Phase 1 supports a locally generated participant authority DID and an independent recovery/export mechanism. A did:key authority can remain the same when an authorized device is replaced, but cannot survive loss/rotation of that authority key without an explicit migration. Before advertising recoverable, permanently stable user DIDs, select and qualify an update-capable decentralized DID method. Prefer an existing suitable method if its trust, availability, recovery, licensing and interoperability requirements fit Roots. If none fits, specify a proposed Roots DID method (illustrative `did:roots:<genesis-digest>`, not a registered or implemented method) with a content-addressed genesis, signed versioned control log, separate recovery authority, create/read/update/deactivate operations and resolver tests. Anchor the stable identifier to the genesis, not a mutable current key. Method selection is a design gate; do not ship an invented identifier as a standards-conformant DID or promise in-place did:key rotation. Any transition from an initial authority DID must require explicit verified continuity, preserve historical attribution, and not silently transfer grants.

## Local operation and linking devices

1. First launch: load the existing device identity; create missing application/participant signing material once. Record whether this is a standalone participant or a device waiting to join an existing participant.
2. Add device: the existing trusted installation shows a short-lived QR code or pairing link with session ID, nonce and rendezvous information. The new device proves control of its key; both sides confirm the same pairing transcript and display a comparison code. The participant authority signs the new device's scoped membership after explicit approval. No private keys, bearer tokens or Google credentials in public QR advertisements.
3. Exchange the membership proof and current participant authority state. Save locally and synchronize authorized records over the existing mesh; reconnect by saved device/Axon bindings. Existing authorized devices remain functional while offline.
4. An added device can inherit the participant's selected relationship policies, not another device's private key, local private history, compute budget, or administrative authority. A device owner can block, limit or revoke access independently.
5. Show device names, current verification state, membership scopes, last observed time, pending enrollment, revocation and recovery controls. Provide export of public identity and recovery instructions. Unlinking an account must not destroy a participant or device identity.

## Optional Roots website and user management

The official Roots website, if deployed, may expose profiles, passkeys, Google/OpenID Connect login and optional device management. The same account-link protocol may be hosted on a user's own server or organizational identity-management instance. A local configuration selects an optional HTTPS account-provider endpoint (null by default); support switching or removing it without changing the DID or existing mesh trust. No mandatory WDS API or external sign-in dependency.

- On an already authorized device, choose **Link Roots Account**, authenticate to the chosen website, and prove DID authority over a short-lived, single-use, domain/audience-bound challenge. The service verifies current authority and records a private mapping from account to participant DID, with link time, provider, status and audit. The participant approves the link; never match by email, display name, social handle or unauthenticated DID claims.
- For Google or generic OpenID Connect, use authorization code + PKCE in the system browser (see [RFC 8252](https://www.rfc-editor.org/rfc/rfc8252)); validate issuer, signature, audience, nonce, expiry, state, redirect URI and client binding. The service identifies the external account by the verified issuer and subject (`iss`, `sub`), not email; pairwise subject identifiers may differ by client/sector. See [OpenID Connect Core](https://openid.net/specs/openid-connect-core-1_0.html). Keep provider tokens in protected local/service storage; do not circulate them in the mesh.
- On a new installation, sign in to the same account to discover the previously linked DID and submit a signed join request. Require an existing authorized controller's approval or the preconfigured recovery policy before the new key gains membership. The site can relay the request and show device state, but cannot mint authority on the user's behalf solely because a website session exists.
- If all authorized devices are unavailable, use an offline recovery key or previously configured recovery quorum. Optional provider-assisted recovery is explicit, scoped and opt-in, never assumed by sign-in alone. Recovery must not imply that a lost private key can be recreated from an account.
- Link/unlink, delete website account, change provider, handle conflicting mappings without merging identities, and manage devices. A signed unlink or explicit service-side removal disables the account association; revoking website sessions is independent from revoking mesh credentials. A website outage/deletion must not interrupt existing direct mesh authorization or local functionality.

## Identity and relationship graph

Use typed versioned signed records with canonical serialization, protocol/domain separation, issuer, subject, audience/scope where applicable, schema version, record ID, revision, previous revision digest, issue time, optional expiry, key ID and signature. Define canonical encodings and fixture vectors before enabling remote trust. Store in existing local transactional persistence; project only verified, currently applicable state.

| Record | Meaning |
| --- | --- |
| ParticipantAuthority / DID document | Participant controller and valid verification/recovery methods under the selected DID method |
| DeviceMembership | Participant authorizes a device DID and explicit scopes; device proves possession |
| ResourceController | Participant or delegated controller owns/manages a Tree, Axon or Astro resource |
| AccountAssociation | Private website/provider association; never a public mesh credential |
| RelationshipPolicy | Local directional promotion, visibility, preference and inheritance rules for a participant/device/Axon |
| CapabilityGrant | Explicit issuer-to-subject authorization for bounded operations, resource, expiry, audience and limits |
| Revocation / AuthorityUpdate | Signed change to membership, authority, grants or record status |
| DiscoveryReference | Minimal public identity/resource pointer with signed provenance, sequence and freshness |

Identity discovery extends the distributed mesh index and compact bridge references: cache and replicate public, minimal signed identity records; resolve from local cache, known peers, approved relays or mesh traversal. Do not require every node to retain the entire graph. Keep private links, account identifiers, provider tokens, private subscriptions and capability grants off public indexes. Verify issuer, signature, chain and freshness before applying remote records. If competing valid revisions/forks are observed, surface conflict, retain evidence and suspend affected privileged changes until resolved by the method's verified policy. Never select a controller solely by timestamp, popularity or untrusted peer count.

The [knowledge index and distributed search](knowledge-index.md) extends this directory with DID/resource resolution, sparse chronological catalogs, signed publication sequences, Merkle reconciliation, active peer exploration and secondary topic/language indexes. Creation timestamps are sortable hints rather than global join order; completeness is bounded to known catalog revisions. Public knowledge summaries are separate from private identity associations and live presence.

## Axon and Astro promotion

Promotion is a directional local preference and optional cooperation policy, not a globally assigned rank or proof of trustworthiness. Support independent per-target Axon and Astro channel levels and allow specific overrides for users, devices, Axons or resource controllers. When promoting a user, verified current and future member devices may inherit the chosen policy according to a visible inheritance toggle; device-specific restrictions win. Revocation removes inherited authority. Promotions do not transitively propagate to friends or contacts.

| Level (illustrative UI) | Axon channel | Astro channel |
| --- | --- | --- |
| Discovered | Public manifests and discovery | Public capability discovery |
| Connected | Subscriptions and ordinary exchange of authorized material | Capability visibility and request routing |
| Promoted | Preferential synchronization, knowledge desires, replication, richer manifest relationships | Cooperative scheduling preferences, approved resource requests |
| Trusted | Explicitly granted additional Branches or private knowledge scopes | Explicit scoped compute grants and Lotus delegation |
| Own participant | Authorized cross-device relationship/preference synchronization | Approved personal device resource pooling |

A level is a preset, not an access token. Public eligible knowledge remains discoverable without promotion; private Trees need explicit owner authorization. Astro resource-owning devices verify every operation against their own policy and a scoped grant: task type, resource/model, data access, requester, time/compute/network/storage budget, concurrency, expiry, cancellation and delegation depth. No arbitrary remote code execution, private capture, filesystem access or automatic remote resource allocation merely because a user is promoted. Evaluate UCAN-style signed capability delegation or an equivalent interoperable profile; finalize wire format, attenuation and revocation semantics before use. Restrict subdelegation to explicitly permitted narrower rights, never expand scope. Grant acceptance remains independent from relationship preference and account authentication.

## Security, recovery and lifecycle

Keep existing TLS/platform security and Axon authentication. Identity signatures are authenticity/integrity proofs, not extra payload encryption; do not add a second encryption layer to knowledge, messages or archives. Protect local private keys with Android Keystore, Windows DPAPI/appropriate platform keystore or equivalent local secret protection. Separate device, participant administration and recovery keys. Do not export private keys in ordinary Tree/GGUF/Axon data or send them to the optional website.

Use fresh challenge-response and channel/session binding, replay protection, validated key types, strict size limits, bounded lookup hops, rate limits and audit. For high-risk Astro operations and membership changes, require fresh verified authority/grant status; fail closed when stale, unavailable, conflicted or revoked. Public knowledge may continue under existing public policy. Offline revocation is eventual; define maximum grant lifetimes and freshness windows, persist revocations, reject rollback and stop/cancel jobs on receipt of applicable revocation. Revocation cannot erase previously shared knowledge. Support recovery, key rotation and deactivation only as provided by the selected DID method; never imply did:key itself supports update/deactivation. Compromised-account recovery alone does not authorize mesh takeover. No global guarantee that all offline participants have seen the latest state.

## Implementation sequence and acceptance gates

1. **Contracts and inventory**: define DID resolver/key adapter, signed record envelope, identity roles, relationship/grant semantics and golden test vectors shared by C# and Android. Validate the current identity paths and compatible encodings. No transport or model updates.
2. **Local decentralized identities**: persistent identity creation/loading, offline did:key resolution and challenge verification, platform key storage, explicit legacy-key links and migration tests. Retain stable identity through restarts and reconnect with saved Axons without rebuilding them.
3. **Participant/device association**: controller approval, QR/manual enrollment, signed membership, independent device revocation, explicit recovery/export, and qualified mutable DID method before promising permanent key rotation. Test desktop/phone association without internet or accounts; different device keys, one participant; reject forged, replayed, expired and mismatched links.
4. **Mesh identity discovery**: exchange minimal signed public records and authorized membership proofs through existing connection paths and bridge indexes; implement bounded cache, conflict/rollback detection and eventual revocation sync. Test offline partitions and reconnection, legacy peer compatibility, privacy and forged publications.
5. **Axon/Astro relationship controls**: local promotion presets, separate channel settings, resource-controller verification, authorized inheritance for new devices, scoped task grants and budget enforcement. Test no unauthorized escalation, no transitive promotion, denial of expired grants, device overrides and cancellation on revocation. Synchronize only selected authorized preferences.
6. **Optional web/OIDC integration**: define provider adapter and account linking API; use a local test issuer before website/Google integration. Verify same account can discover an existing DID, cannot bind a device without valid authority, can unlink and switch providers, and does not publish account metadata. Test provider outage, conflicting links, session compromise and recovery.
7. **Interoperability and experience**: document versioned DID/record/resolution interfaces and publish fixtures; test independent implementations, identity/relationship UI and localization, accessibility, audit and recovery. Integrate Anaiero and Lotus as scoped actors only after owner-side enforcement is validated.

Suggested services (names not finalized): IdentityService, DidResolver, DeviceBindingService, IdentityProvider, RecoveryService, RelationshipService, CapabilityService, IdentityMeshIndex, AxonChannelResolver, AstroChannelResolver. Keep protocol records and cryptographic policy in shared testable contracts, not UI code. Optional website deployment, chosen mutable DID method, capability profile and precise resource budgets are explicit open engineering decisions. This plan does not claim any new runtime functionality.
