# Axon device service and Astro capability admission

Feature code expresses an Axon desire (request identity, capability,
operation, target identity and deadline). Route credentials and sockets
belong below the device service boundary. Inbound private Mesh and
Encounter cognitive operations share one capability dispatcher, with the
authenticated identity and security domain supplied by the transport.

This migration places Android cognitive controls and scoped knowledge
requests behind AxonDeviceService. Windows private Mesh cognitive,
native state, translation offers/work, knowledge and presence connect
through OpenAxonAsync. Existing authenticated wire formats are retained.
Legacy paired translation discovery, Whirlwind setup and public archive
exchange remain separate adapters and are not yet fully migrated.

AstroCapabilityAccess separates cognitive admission from translation
reciprocity. The same AstroRemoteBudget accounts for remote physical
resource headroom. Explicit cognitive grants remain valid with translation
reciprocity enabled. Native-worker consent is independent. The local
bound-compute policy is an explicit opt-in for all unblocked bound Axons,
including automatic Encounters; it does not grant raw native-worker or
translation access. Per-peer revocation overrides the opt-in. Like existing
remote compute consent, these permissions are session-local. Temporary
hardware or native-slot constraints leave unstarted work queued; the queue
rechecks admission every three seconds while it has pending work. A race
between capacity observation and actual reservation can still fail a turn.

Android AxonPresence distinguishes active exchange, recent authenticated
reachability, no recent observation and blocked. Successful authenticated
control and exchange sessions refresh monotonic evidence, which expires
after 90 seconds. An ended archive transfer does not immediately imply
offline. Recent evidence is not a persistent connection, nor a guarantee
that a node can run a specific capability. Lotus membership is durable
and independent of presence. The phone lists its own identity and locally
observed member reachability separately. Continuous heartbeat routing for
all transports is not yet implemented.

To unblock an existing cognitive Lotus, update both hosts/app, then on the
leader open Lotus > Mesh setup / invitation. Grant the selected phone Axon
compute, or explicitly opt into Allow cognitive work from bound Axons.
Translation reciprocity is preserved by the scoped setting. Existing model
configuration and hardware admission still apply. The Lotus address and
queued journal do not change.
