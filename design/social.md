# Social ratings, recognition, dating and availability

Status: proposal. See [design index](README.md).

## Explicit product distinction

The optional social scoring feature is a peer-submitted rating of how cool, interesting, creative, funny, original, stylish, charismatic or enjoyable a person seems to other participating users. It is NOT an XP/quest system, a compulsory social credit score or an AI-assigned assessment of human worth.

A user can submit 1–10 ratings for chosen categories, skip categories, revise or withdraw a rating, and provide optional positive awards. Example categories: coolness, creativity, humor, interestingness, originality, conversation, style, charisma and inspiration. Category definitions, titles and level thresholds are configurable proposals. Do not treat subjective impressions as verified personality traits.

Profile display may show an opted-in aggregate, rating count, uncertainty and optional social level/title (e.g., Rising Star, Original, Luminary, Icon, Legendary, Mythic). Separate category mean from evidence volume; provisional small samples should not appear as precise rankings. Use one current rating per eligible rater/recipient/category. Consider Bayesian shrinkage or another documented confidence adjustment, independent-rater counts and transparent aggregation; do not lock in a formula before testing. Avoid rewarding raw follower counts or treating popularity as merit. No XP from quests is required.

Allow personalized discovery based on categories and ratings from people whose taste the user trusts, only when the rated person allows it. Keep unscored people discoverable. No scoring of nonparticipants. Content awards (Doxa), subjective peer ratings and measured content vitality remain distinct.

## Availability is separate from participation

A module may be enabled while the user is unavailable to receive interactions. The following are independent controls for each applicable mode, not one global toggle:

| Dimension | Examples |
| --- | --- |
| Feature enabled | Off / On; hide module UI when off |
| Outbound participation | Browse, give ratings, initiate permitted requests, or disabled |
| Inbound availability | Available, selective, temporarily unavailable, disabled |
| Discoverability | Nobody, approved matches, connections, selected communities, public where appropriate |
| Visibility | Private, selected audience, connections, public where appropriate |
| Approval | Direct permitted interaction, request approval, deny |
| Schedule | Optional expiry, pause-until, availability windows |

Apply to ratings (give, receive, display, discovery separately), awards, friendship, collaboration, professional opportunities, language exchange, fellowship, agent introductions and dating. Modes do not inherit each other's availability. A person can rate others without receiving ratings, receive ratings privately without displaying levels, pause dating while retaining settings, or allow collaboration without friendship requests.

Policy evaluation: feature enabled for initiating action; initiator allowed outbound action; target opted into applicable inbound mode; scope/audience match; no block or safety restriction; discoverability and approval check. Enforce on both retrieval and action endpoints, recheck before sending, default deny on uncertainty. Unavailable means not eligible for new matching/requests, not merely invisible UI. A person may browse non-matching public information when allowed but must be mutually eligible for introductions. Pause and revocation invalidate queued proposals. Provide clear explanations without revealing private settings.

## Dating

Dating is independent, optional, off by default, and limited to mutually opted-in adults with compatible explicit relationship intentions. Browsing, availability, profile exposure and ability to receive requests are distinct. No inferred romantic availability, no ranking by general social score, no coercive ratings or hidden compatibility claims. Keep dating information out of non-dating discovery and other agents by default. Use coarse user-selected location only where needed. Allow blocks, reports and immediate withdrawal; no contact after a block. No unsolicited agent messages.

Conversation suggestions can identify shared interests or possible topics, not determine attraction. Matching and introduction must honor both people's current settings and approval.

## Anonymous nearby presence and swipe discovery

The optional geographic component is shared across connection modes, not limited to dating. Preserve coarse region, pseudonymous identity, separate discoverability and availability, sparse-region protection, and voluntary disclosure; see [Garden participation](garden.md). Swipe discovery may support friendship and creative connection independently of dating. A swipe is not permission to contact or reveal identity; check mutual eligibility and explicit interest. External Forge characters are labeled and excluded from human dating matches. Native web profiles are separate from anonymous nearby presence unless explicitly linked.

## Abuse and privacy

Opt-in receiving ratings is mandatory. Consider connection-based eligibility, rate limits, anti-Sybil checks, minimum aggregate sample, detection/review of coordinated voting, moderation/reporting, blocking, and appeals. Avoid public shaming, lowest-rated lists, anonymous targeted abuse, exposing raw private votes, or allowing scores to restrict essential app features. Protect minors; adult-only public personal rating and dating are recommended launch boundaries pending review. Opting out must not penalize users or leave a hidden public score.

Record consent/version, evidence for moderation decisions, and retention policy. Permit export/deletion and rating withdrawal. Do not expose rating details beyond authorized audiences. Keep an audit trail of policy changes without retaining deleted personal content unnecessarily.

## Acceptance

- User can enable ratings, give one, and be unavailable to receive any.
- User can receive ratings privately and later hide or withdraw the aggregate.
- Dating can remain disabled while every other module works.
- An unavailable, underage or blocked candidate cannot be matched, rated or contacted through an ineligible mode, including stale queued agent results.
- Concurrent policy changes are checked server-side at action time.
- Small sample, coordinated votes and withdrawn ratings produce correct, explainable aggregate behavior.

## Composite search and life-supporting recognition

The [Network Brain](network-brain.md) combines permitted semantic/graph retrieval with typed ratings, recognition, coarse geography, availability and time indexes. Keep authoritative eligibility checks before ranking and recheck at delivery/action. Rating categories, uncertainty and consent remain separate from knowledge weights, current activation and distribution. Unscored users remain discoverable. Dating is adult-only, independent and off by default; no general score as romantic ranking, no inferred attraction, availability or orientation. Avoid rating or identifying nonparticipants. Do not expose private data, anonymous region or sensitive preferences through vectors, Branch metadata, paths, aggregates or shared feed explanations.

Doxa can express appreciation for art, beauty, creativity, intelligence, engineering, craftsmanship, kindness and service without suggesting that people with gifts outrank others in worth. No automated moral, spiritual, pride or beauty score. Recognition may inform discovery with the recipient's permissions, but a view, exposure or LLM classification is not peer recognition. Roots interoperable export does not override social policy; default exclude dating, anonymous presence, private votes and sensitive locations from shareable packages.

## Optional portable attestations and gifts

Signed off-chain attestations may support authorized Doxa and recalculable living score claims; optional blockchain anchoring is separate and revocable status does not erase public history. Never put private votes, dating, precise location or private associations on a public ledger. Money, recognition, eligibility and fellowship remain independent. Creator tips, friend gifts and optional Doxa gifts use explicit authorization and never imply attraction, consent or ranking. See [economy](economy-bounties.md).


## Unified native stream and storage

See [living social stream](living-social-stream.md) and [social storage](social-storage.md). Posts and published knowledge share a streaming data plane; proximity and dating are independently authorized scoped adapters in the same UI, never public immutable presence or matchmaking logs. Existing consent/availability policies remain authoritative.
