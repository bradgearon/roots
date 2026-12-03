# General-purpose cognitive Lotuses

The Android Roots app is the primary Lotus creation and conversation interface.
The optional Windows Lotus app also opens the general-purpose workspace. The
Telephone and Poetic experiment windows remain separate. Start with
launch-lotus.cmd, prepare a trusted local model on the primary, then enter a
title and persistent objective. GPU is the default when choosing a new model.
Select Local for a single-device run or one mutually bound private Axon as
worker. On the remote device, prepare the identical model/profile, enable
Astro sharing, then authorize the primary for one hour. Revocation stops new
worker admissions and cancels an in-flight worker through its lease monitor.

## Address and authority

A Lotus has a stable root://id/<primary identity pin>/lotus/<guid in N format>
address. The pin is a durable authenticated identity, not an IP or access
token. The primary is fixed at creation and serializes journal writes and
execution. A selected worker is an explicitly disclosed participant; only the
primary, the authenticated creator, and that participant can read or send instructions. Sharing the
address alone grants nothing. Other devices use existing private Axon binding,
pinned TLS and member proof to open the address or send an instruction. There
is no public publishing, arbitrary peer proxying, or remote model selection.

Local control endpoints under /api/tree/v1/lotus/cognitive use the existing
loopback/token boundary and reject browser origins. Mesh operations
lotus.cognitive.open.v1 and lotus.cognitive.instruction.v1 carry bounded
journal pages and idempotent instruction receipts. The primary persists an
instruction before acknowledging it. The UI polls by sequence and displays
actor, execution stages, actual cache metrics, and completed model output.
Closing the UI does not cancel the host queue; interrupted execution is not
replayed automatically after a host restart.

## Native state and execution boundary

The coordinator owns purpose, instructions and the public-facing stream; the
native cache layer owns inference state. For a remote turn, the primary
templates the objective plus successful prior exchanges and the new user
instruction. It prefills a verified exact prefix, exports revision 1 using the
existing native slot serializer, then prefills the new prompt and exports
revision 2. The worker negotiates missing binary blocks, restores the verified
state and generates from native tokens. This uses the same PoeticCache,
PoeticBackend, value-page protocol, existing worker restore implementation,
single slot ownership and Astro reservation. The transfer run ID is distinct
from the stable Lotus address. A local turn uses native prefill and completion
in the same slot. Output is persisted before the worker's final receipt.

The currently existing cache wire is a bounded two-revision exchange per
turn. When both devices explicitly enable retention, the shared cache layer
may reuse authorized retained numerical pages across turns. The stream reports
page transfer and GPU residency measurements. This increment does not implement
its own cross-turn GPU page residency,
multi-agent shared page pools, automatic primary migration, or token-level
streaming. Those can evolve behind the existing cache/worker boundary without
changing endpoint identity or journal semantics. The current native prompt
and response limits still apply. When necessary, the coordinator explicitly
drops oldest successful exchanges from the active prompt while retaining the
immutable objective and full local journal. Failed turns are retained in the
journal, not treated as successful assistant context.

Only one native slot runs on a device at once; busy or incompatible workers
fail visibly rather than silently dispatching to unapproved providers. The
first implementation supports one optional selected peer and the configured
model; the general Intelligence catalog is intentionally deferred. Journals
are private local files, bounded to 256 Lotuses and 256 instructions per
Lotus, with at most 8 outstanding instructions per Lotus. No public directory
advertisement or LAN HTTP endpoint is introduced.

## Android workspace

Open **Lotuses** from the Android Roots stream. New Lotus selects a saved
private Axon as the primary, displays its configured intelligence and optional
secondary workers, then creates the durable objective on that primary. Browse
lists only Lotuses the authenticated phone created or participates in. Open
address, Copy, Share and Send instruction use the same canonical address.
The journal stays on the primary; the phone owns the creator identity, not
its native inference process. The app follows bounded sequence pages while
visible and reconnects when reopened. No native KV files are sent to the phone.

The phone and primary must be mutually bound private Mesh Axons on the same
Wi-Fi. On the primary, enable existing Astro compute sharing (non-reciprocal
for this native experiment) and grant compute to the phone's identity. A
trusted model must have been configured on the primary once; if it is not
prepared yet, the primary prepares it when the first phone-created turn runs.
No Windows Lotus UI must remain open. The existing per-device compute grant
is checked during creation and execution, with an Astro native model
reservation; revocation cancels the active turn. The phone cannot supply
arbitrary model paths, network locators, or an identity in the request.

Catalog and creation are authenticated Mesh operations, not exposed LAN
HTTP endpoints. The creator is stored separately from the primary and
secondary worker; old journals use the primary as their creator. Catalog
pages are filtered by authenticated membership. The underlying GPU and
KV transfer paths are unchanged.
