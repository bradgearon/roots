# Cognitive Lotus: shared addresses, membership and native execution

The Android Roots app is the primary workspace. The optional Windows Lotus
window provides local configuration, Mesh setup and model preparation.

## Create and join from the phone

Open **Lotuses**, select **New Lotus**, and select a leader from the same saved
private Axon bindings used by the main Roots screen. The phone and leader
must be mutually bound. Additional participants are selected from the
intersection of the phone's saved bindings and the leader's bound peers.
One optional native inference worker can be selected; otherwise the leader's
configured GPU executes the work.

Creating a Lotus and authorizing intelligence are separate operations. A
mutually bound phone can create a bounded, durable journal and obtain its
address before model setup or Astro compute consent. The initial objective
and subsequent instructions remain queued until the leader has a configured
model, an available native slot, and explicit Astro compute permission from
the creator's binding. The queue skips ineligible Lotuses. Model preparation,
granting compute, or releasing the native slot wakes eligible work. Never
started instructions survive a restart; interrupted inference is not replayed.
Compute sharing grants remain session-local, as before.

The phone displays the waiting reason (Astro disabled, missing grant, missing
model, busy leader, etc.) and the next setup step. Foreground request failures
open a diagnostic dialog, and a failed creation leaves the form intact.

The address is root://id/<leader pin>/lotus/<GUID in N format>. The phone
displays the full selectable address next to Share and Copy. Entering another
Lotus address allows a bound phone to request membership for itself and
selected additional Axons. Only the leader or authenticated creator can
approve. Neither the address nor a pending request grants access to history.
All requested nodes must be bound on the leader. Approved members can read
and submit instructions; selecting a participant does not grant its compute
resources or change the selected worker.

Catalog, create, open, join, join-decision and instruction use existing
authenticated, pinned-TLS private Mesh operations. The local Windows admin
interface is loopback/token only; no LAN HTTP endpoint is introduced.

## Test on one Windows machine

Stop the existing hosts and Lotus windows before rebuilding after a pull:
    
    git switch feature/lotus-cognitive-state
    git pull --ff-only
    dotnet build src/Wds.Roots.Host -c Release
    dotnet build src/Wds.Roots.Lotus -c Release
    build-android.cmd :app:installDebug

Launch the ordinary primary host with launch.cmd in one terminal, and its
configuration UI with launch-lotus.cmd. From a separate terminal use:

    launch-lotus-node.cmd 2

This starts a Lotus-only host plus its own UI, independent persistent identity,
private Mesh listener and native inference process configuration. It does not
start a second translation stack or browser bridge. To reopen its UI without
starting another host, run launch-lotus-node.cmd 2 --ui.

| Node | Mesh TCP | Loopback admin | Native inference |
| --- | ---: | ---: | ---: |
| 1 | 8233 | 8224 | 8249 |
| 2 | 8333 | 8324 | 8349 |

Slots 2–9 use separate data directories under %LOCALAPPDATA%\Roots\Nodes\<slot>.
A slot retains its identity on restart; another slot creates a new identity.
Private invitations now preserve the real TCP port. Android stores same-IP
nodes separately by endpoint and identity. The normal port remains 8233.
The alternate node uses the existing direct LAN Mesh transport; public
discovery/relay is not enabled for these test nodes.

Use **Mesh setup / invitation** in each Windows Lotus window to enable
listening and copy its own invitation. Bind the two desktop identities to
one another and the phone to the selected leader in both directions. To
add the second node from the phone's list, bind the phone to that node too.
Keep private invitations private; the shareable Lotus address is a different
value. A second machine is not required for address, membership and input
testing.

For GPU execution, prepare a trusted local model on the leader, enable Astro
sharing, and grant compute to the phone's identity. When selecting a remote
worker, prepare the matching engine/model profile on both hosts and authorize
the leader on the worker. These are existing explicit permissions; a join
request never grants compute. Two independent processes on one physical GPU
still compete for the same VRAM and compute. Use a small model that fits both
processes for the remote-worker experiment, or select leader-only execution.
No automatic CPU downgrade or virtual extra GPU capacity is provided.

## Authority, execution and limits

The primary is immutable and serializes durable journal writes. Each turn
uses the same native checkpoint/cache worker pipeline as Poetic Lotus,
including the CUDA paired-page implementation where selected. The stable
Lotus address is separate from individual transfer run IDs. The journal
retains immutable objectives, instruction identities, execution stages and
completed results. Native work respects existing Astro reservations and
private route revocation. There is one active native slot per node, one
optional worker per Lotus, and up to eight additional member identities.
Member access is bounded; the leader stores at most 256 Lotuses and a
remote creator at most 32. No automatic primary migration, unbound public
joining, arbitrary third-party routing, simultaneous multi-worker inference
or shared physical VRAM across process boundaries is introduced.

Model-free checks cover identity/port isolation, real private TLS membership
and input, durable remote creation before compute setup, authorization and
restart semantics. Actual Android-to-Windows and two-process CUDA inference
require device qualification.
