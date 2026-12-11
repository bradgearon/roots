# Living social stream — experience, knowledge and human connection

Status: design proposal, 2026-12-11. Companion to [social storage](social-storage.md), [product](product.md), [Garden](garden.md), [social policy](social.md), [Network Brain](network-brain.md), [knowledge index](knowledge-index.md) and [Knowledge Wave](knowledge-wave.md).

## Product thesis: the return of social networking over media

Roots is a place to encounter people, their thoughts, creations and growing knowledge, not a consumption-only media feed. One continuous application stream combines conversation, public native posts, unfolding research/knowledge, discovery of people and scoped nearby opportunities. Navigation changes what parts of the mesh become active rather than replacing the application with disconnected pages. Users can stay in the stream while following a Branch, opening a person's profile, seeing a live reply, switching perspective or finding a nearby Garden. Actual shareable knowledge records stream in, not only links and generated summaries.

## 1. A single presentation plane, multiple authorized sources

| Stream item | Source | Behavior |
| --- | --- | --- |
| Post / thread / reply | Public social event projection | Live revisions and reply counts; stable anchor |
| Knowledge unfolding | Explicitly published Tree/Branch stream | Incremental record/chunk/revision arrival; show provenance, original and new development |
| Discovery | Local Lily associations + permitted public index | Suggest relevant branches/creators, explain why, user can dismiss or follow |
| Fellowship / collaboration | Explicit opt-in Garden opportunities | Introductions and shared projects, availability checked at action |
| Nearby | Scoped coarse region and purpose | Expiring candidate cards, no precise location or tracking |
| Dating | Separate adult-only mutual opt-in | Distinct labeled card mode, compatible declared intent, separate interest/consent |
| Doxa / support | Authorized recognition or funded offer | Optional appreciation, clear payment consent, never pay-to-rank |
| Local experience | Owner-only experience timeline | Private activation and navigation; not published without explicit separate grant |

One StreamItemKey = source domain + stable entity ID + item kind. View model contains current revision, display fields, provenance, policy version, expiry, permitted actions, optional next-page/knowledge cursor. No shared catch-all public entity for private candidates. Typed source adapters each provide cursor snapshots and change events to compositor; permissions enforced before compositing and again before action. A card from a different module does not inherit posting, discoverability or messaging rights. A single layout is not a single public log.

## 2. Experience as a local activation field

While browsing, visible or selected items generate bounded local ExperiencePulse observations: local ID, source/entity/revision, action type (visible, opened, selected, followed, dismissed), observation epoch, optional duration bucket and policy. Explicit interaction stronger than exposure; no assumption that reading indicates endorsement, desire, attraction or factual truth. Existing capture/experience permissions respected; no automatic upload of outside-app screen or microphone content. Local feature can work offline without model or remote call. Current experience is not a global presence broadcast.

Lily resolves permitted subject, author, channel and relation edges from the local index. An activation accumulator raises bounded transient priority for relevant knowledge/people/conversations (decaying over minutes, limited propagation hops and degree; start 2 hops/8 neighbors). Negative feedback and dismissed sources suppress speculative work. Only explicit follows/pins change durable subscriptions by default. Preserve distinction between observed experience, derived relevance, author truth, Doxa and earnings.

Proposed local activation:
```
activation_next = clamp(decay * activation + weighted_observation + bounded_neighbor_signal, 0, 1)
```
Measure half-life, exploration budget, false positives, background CPU/data and usefulness; no automated engagement-maximization objective. Relevant activation creates a candidate Axon desire, not a permission. Astro admits a bounded fetch of named public data only after policy, budget and source checks. Dedupe against active requests and local replica; cancel on viewport/navigation epoch change. Peers receive minimum public range/name needed to fulfill request, never the browsing history or private reason for activation. Explicit serving opt-in lets a node advertise eligible cached published data with lease and budget. This is how local exploration can make related public data grow near the user without broadcasting private experience. No global private-interest index.

Example: reading a Japanese poem activates its author, explicitly linked poetry Branch and a permitted topic index. Local text renders immediately; nearby cached translations or published research revisions arrive over the same stream. A Branch update replaces only its existing revision or appends new knowledge records. A new related collaborator card may appear if both source and recipient permit discovery. Author and topic remain navigable; the user's viewing history is not sent to the author. If user chooses to publish a new understanding, it becomes its own signed record with provenance and rights, not a rewrite of original material.

## 3. Navigation as changing channel interests

Keep one SPA shell and stream compositor. Navigation state: current focus (home/person/Branch/Garden/thread), authorized channel/range set, filters, snapshot cursors, scroll anchor, selection and local history. Changing focus diffs subscriptions: cancel obsolete prefetch, retain overlapping ranges, subscribe to new interests; start from cached projection, stream missing rows and details. Return navigation restores scroll anchor and cursor; deep links resolve stable identities. Opening knowledge can expand inline or use an in-shell detail panel, not force a full-page fetch. Desktop/web/mobile share logical contract, not necessarily UI framework. Tabs/filters (Following, Discover, Knowledge, Nearby, Dating when enabled) provide clear user control over mix. Default home does not contain dating unless deliberately enabled in stream settings. A reader can mute whole item types or choose chronological mode.

Targeted update pipeline:
```mermaid
flowchart LR
  E[Signed event or scoped presence delta] --> V[Policy and revision check]
  V --> S[Scoped local projection]
  S --> C[Change journal: stable entity key]
  C --> R[Visible row update]
  R --> A[Local experience pulse]
  A --> L[Lily activation]
  L --> X[Budgeted Axon desire]
  X --> S
```

New arrivals respect scroll position; no forced jumps, interruptions or fake activity. Visible edits replace revision in-place; delete/withdraw immediately removes content once known; a stale queued item cannot reopen an unavailable person. Derived suggestions arrive independently of essential feed. Use bounded fair mixing with user-selected category limits and variety; do not optimize purely for dwell time or exposure. Match local accessibility, reduce-motion and bandwidth settings; keep plain text useful when media or inference unavailable.

## 4. Actual shared knowledge streams

A published Tree/Branch channel carries approved signed record revisions, typed edges, source/license and manifest references; not raw private SQLite/GGUF or model KV state. Producers emit on committed changes, not periodic whole-tree snapshots. Start with explicit publish + subscribe; optional authorized auto-publish rules name allowed Branch, record classes and audience with preview/revoke. Use versioned manifests and bounded chunks. Receiving node verifies exact bytes, provenance, rights and coverage before local graft/index; distinguish author's evidence and local derived inference. A live card may indicate new records available and show progressive expansion. Deduplicate by scope and content identity, preserve corrections/tombstones, support partial subscription by author/path/time/subject. Separate ephemeral exploration from durable authoritative knowledge. Private discussion or private derivations remain local unless authorized. Never make public knowledge receipt an endorsement.

## 5. Proximity and dating are in the same UX, never the public mesh log

Respect existing Garden and social policy: explicit adult-only dating, separate friendship/professional/fellowship/dating availability, matching intents, no inferred attraction/orientation, no social-score rank. Non-dating features remain accessible without dating. Use user-selected coarse region and expiring mode-specific pseudonym; no continuous precise tracking, exact distances, location histories, or public DHT/NDN names carrying region/identity or romantic intent. Coarse presence and discovery are hosted by access-controlled service initially (DO or C# transactional store with TTL), not public immutable R2 packs or peer caches. Do not publish sensitive names, payloads, interest signals or match state onto public mesh. Recheck audience, consent, age eligibility, block/report, policy version and expiry on delivery and introduction. Suppress sparse cohorts; stable region buckets, randomized/capped candidate exposure, query rate limits, anti-triangulation and stalking abuse tests. No location permission necessary for manually chosen region.

Separate private subscription domain and non-correlatable scoped IDs; send minimum candidate data through authenticated transport, keep short local TTL, no cross-mode inference or telemetry. Pause/withdraw/block invalidates queued cards and introductions promptly and clears local stale candidates; offline client expires them and cannot take action until reauthorized. Mutual interest opens only an authorized introduction; no unsolicited agent messages and no automatic identity exposure. Public posts may remain public independently of dating. Avoid mixing sensitive data into social recommendation/creator income metrics. Provide user-controlled visibility, report/block, export/deletion and safety controls; safety and privacy review before public dating launch. Private messaging and age-assurance implementation are separate specifications/gates.

## 6. Acceptance and phases

Build the public text + public knowledge local stream first. Then add public live subscriptions and navigation channel diff. Then local experience activation, opt-in mesh seeding and knowledge unfolding. Then separately authorized Garden/proximity and adult dating adapters, only after policy/abuse gates. Preserve existing overlays and native Tree functionality.

- Editing a post from another client changes just its visible card without refreshing the stream.
- A live published Branch revision appears as actual verified records and can be expanded progressively.
- Navigation across person/Branch/thread reuses cached content and cancels stale desires; Back restores anchor.
- Reading changes local activation and may fetch related public content; network captures prove no private browsing events or private topics advertised.
- A user can opt into seeding a bounded public cache; turning it off stops new serving offers without deleting pinned content.
- Duplicate/reordered notifications and offline reconnection converge; stale revision cannot resurrect deleted post.
- Scrolling 10k items does not grow resident memory linearly; media and inference work yield to visible content.
- Nearby and dating can be separately off, paused, filtered or expired; blocked/unavailable users never become eligible through stale delivery. Underage or unverified eligibility cannot enter adult matching.
- No precise position, private dating preference, match or experience is included in public packs, peer advertisements or shared topic indexes.
- Human connection can occur through knowledge, conversation and mutually authorized introductions without ads, spending, ratings or AI ranking.
