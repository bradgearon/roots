# Cognitive Lotus: shared addresses, membership and native execution

The Android Roots app is the primary workspace. The optional Windows Lotus
window provides local configuration, Mesh setup and model preparation.

## Create and join from the phone

**Node-local intelligence mapping and on-demand loading:** the main node
can host the experimental model; a second node is optional. Each desktop
node creates its own intelligence-models.json in its Tree/Mesh directory.
The main node uses %LOCALAPPDATA%\Roots\Tree\Mesh\intelligence-models.json;
node 2 uses %LOCALAPPDATA%\Roots\Nodes\2\Tree\Mesh\intelligence-models.json.
This owner-local configuration maps stable need names to model profiles.
For example:

```json
{
  "version": 1,
  "models": {
    "native": {
      "backend": "native-kv",
      "enginePath": null,
      "modelPath": null,
      "gpuLayers": 99,
      "questPages": 16,
      "cacheMode": "auto",
      "stateProfile": null,
      "allowCpuFallback": true,
      "retainPages": false
    },
    "six-stars": { "backend": "six-stars-resident" }
  },
  "needs": {
    "intelligence.cognitive": "native",
    "intelligence.context-rank": "native",
    "intelligence.native-state": "native"
  }
}
```

Null paths use the installed custom b11960 engine, compatible prior local
settings or deterministic discovery of a compatible installed GGUF in the
shared AI runtime. An explicit absolute path takes precedence. Explicitly
missing models are not silently substituted. The local configuration is trusted;
Roots does not hash the engine/model, scan DLLs or probe the engine version.
A bounded GGUF metadata hint selects an architecture-specific cache adapter;
explicitly configured unfamiliar models use the opaque native path. Plain full-attention
Llama, Qwen2 and Qwen3 retain experimental page modes. Gemma 4 is admitted
through the exact native slot adapter, with sparse page kernels disabled. GPU remains preferred,
with an opt-in/out CPU fallback setting for eligible leader-only requests.

The node resolves the need, checks owner authorization and Astro resources,
selects the configured engine and model, and launches the process automatically
when execution is admitted. The engine reports its own loading failures.
The configured paths are not inspected for byte identity. Native model processes and their
page registries are currently isolated by turn/lease and unloaded afterward;
a long-lived model process with safe cross-turn KV reset is a separate
optimization. Neither node downloads or builds unknown assets at request time.
The optional secondary native-state worker resolves its own configured model,
and accepts only a matching operator-declared state profile. Its preparation handshake is
automatic for an explicitly authorized private worker; both nodes must run
the current worker protocol. The existing one-use Poetic experiment remains
separate from ordinary cognitive task mapping.

Cache modes are owner-local: auto selects the architecture's supported
path, exact uses the opaque native sequence slot, and paged requires an
experimental sparse-capable model and the patched engine. Gemma 4 auto and exact use the
llama.cpp engine's own mixed sliding-window/global cache serialization,
including any shared-layer storage. Quest selection and Roots V/KV sidecars
are disabled for Gemma. Its local turn explicitly saves, erases and restores
the numerical slot before inference; a remote worker receives two exact
revisions over the existing content-addressed Axon transfer. The native
profile describes the operator-declared compatible deployment and cache policy.
For numerical exchange set the same stateProfile string on both nodes, for
example gemma4-e4b-q6-deployment-1. The operator must use compatible model
weights and engine state formats and change the label when those change.
No model/engine file hashes are computed. Local-only inference needs no label.
Actual transferred checkpoint blocks still have integrity checks. Update both
nodes before attempting state exchange. Prefill requests sample at most one
next token and discard its text, requiring that the original prompt remains cached.
The existing 4096-token slot and 384 MiB checkpoint bound still apply;
exact transport is not a claim of sparse hydration or full cross-turn
cache persistence. Actual Gemma CPU/GPU equivalence and cache hit rate must
be qualified on the selected model and hardware.

To qualify a real installed Gemma 4 model without two simultaneous model
loads, run:
```powershell
python tests/native/gemma-exact-cache-smoke.py <absolute-engine> <absolute-gemma-gguf> --gpu
```
Omit --gpu for CPU. The test crosses a 512-token window, exports two
revisions, clears/restores the local slot, and restores the revisions in
a new model process. It checks exact saved/restored byte and token counts,
deterministic output and near-full prompt reuse. A failure is not a
qualification success. This test does not substitute for a two-device
authenticated mesh run.

The optional Six Stars resident adapter can be selected explicitly by mapping
both intelligence.cognitive and intelligence.context-rank to six-stars on
the normal desktop node. It uses the fixed loopback model endpoint; it does
not transfer experimental native pages. No arbitrary local executable path,
model path or inference endpoint is accepted from remote Axons. Other needs
(translation, speech, transcription and vision) retain their current provider
paths for now; the catalog names are reserved for future adapter migration.
Android submits cognitive needs to the selected bound leader; the custom
native model loader is not yet implemented on Android.

**Persistent numerical KV memory (leader-only native cognitive turns):**
The journal compiler uses stable instruction/output labels and derives
a cacheable token prefix by tokenizing a continuation probe (the probe is
never sent to inference). After an accepted answer, Roots retains the
native prefill checkpoint and its F16 page inventory under
`Tree/Mesh/Lotuses/NativeKv/<lotus-id>/` in the node's local data
directory. A new turn verifies the Lotus address, model/engine/layout
profile, accepted prior request, exact token prefix and every core/page
hash before restoring it into its own private scratch directory. The
newly appended instruction and prior answer are evaluated on top of
that prefix. The newest output text is journaled as usual; its generated
KV is not yet retained in the checkpoint (the saved prefix ends before
the chat template's closing markers). The native process still starts
and unloads per turn.

A restored sparse worker cannot re-export its ordinary dense buffers
without materializing the imported rows. The CPU V and GPU paired K/V
exporters now reconstruct those rows from the verified page files
before saving an extended checkpoint. No second sparse restore is
performed in that process; the imported page registry remains scoped
to its immutable first revision. The extended checkpoint is published
atomically only after output acceptance. The content-addressed store below
retains immutable revision manifests and removes unreferenced numerical blobs. Cache failure or a prefix/profile change must not lose journal
history. A native rejection of an imported checkpoint defers the same
instruction for fresh prefill. Cache events and backend-reported prefill
counts appear in the journal; bytes restored from disk are not claimed
as network transfer or persistent VRAM allocation.

Run `build-poetic-quest.cmd` to update the patched native engine. The
host checks the new exporter marker; older patched engines retain their
original per-turn behavior. Native profile changes invalidate prior
snapshots. The multi-worker state-transfer path and Six Stars resident
adapter do not yet use this cross-turn snapshot store. A retained exact
token prefix proves scope and token identity, not equivalence to dense
attention when Quest sparsity is enabled. The native regression runs
with full attention to verify immutable page bytes and cross-process
restore. Warm model residency remains a separate optimization.

**Incremental numerical storage:** the retained prefix store has a versioned
content-addressed format. Each Lotus has a private blob namespace under
`NativeKv/<lotus-id>/blobs/`. Both content-defined core chunks and
native F16 numerical pages are identified by SHA-256 and byte count.
Each immutable `rev-<generation>.json` manifest references those blobs;
`current.json` is published atomically after all new bytes are verified
and the answer is durable. Identical blobs are verified and referenced
without rewriting them. Current and up to seven older revisions are
retained, subject to the existing 2 GiB and 16-Lotus limits on actual
local disk use. Eviction removes older manifests first, then unreferenced
blobs. Legacy whole-checkpoint generations remain readable and migrate
on their next publication. Restoring a current revision reconstructs the
private scratch slot and verifies the core digest and each page digest.
The journal reports logical bytes, new bytes written, and reused bytes.
Native export still produces scratch files; this is incremental permanent
storage, not a zero-copy native export or cross-Lotus deduplication scheme.

**Native suffix append:** rebuild the pinned engine with
`build-poetic-quest.cmd`, which now applies `Apply-PoeticAppend.ps1`.
The authenticated private single-slot server advertises
`roots_kv_append_v1` in its props when `ROOTS_KV_APPEND=1`.
The host may send a native completion with `prompt` containing only
the appended token IDs and `roots_append` carrying `prefix_tokens` and
`prefix_tag`. The scheduler validates the actual idle slot length and
token tag, native memory position range, context budget, and unchanged
cache settings before combining the old in-process token vector with
the suffix. It rejects a lost cache prefix rather than silently
reprocessing or overwriting protected sparse pages. An empty suffix can
generate from the already loaded prompt, re-evaluating its final token
for logits. The host verifies reported cached token counts and requests
only needed response fields, not a prompt echo. The token tag is a
stale-state guard, not an authorization credential; SHA-256 verification
of persisted state, model compatibility and private server API-key
authorization remain separate. Older engines use the original complete
prompt request. The host still compiles and tokenizes the transcript
to prove exact prefix compatibility; it does not yet append journal
text directly without retokenization. The first implementation covers
the leader-only native paged path. Distributed worker protocol,
Gemma exact/hybrid checkpoint retention, warm model residency, direct
historical revision selection and branching remain separate work.

**Generation:** ordinary native cognitive turns have no separate 320-token
answer cap. Prompt compilation uses the actual supported native slot, and
generation receives the remaining context tokens. The pinned page/cache
layout still supports a 4096-token context, not unlimited sequence length.
Existing journal/transport bounds and lease timeouts remain. A context
boundary is reported rather than promising unlimited inference.

**My Lotuses:** the phone retains a private index of authorized address,
title and last observed status. The list opens immediately from this index
and refreshes up to eight bound leaders concurrently (four requests at a
time); a separate By leader action allows additional catalogs to be browsed.
A successful complete catalog replaces that leader's entries; a failed
lookup does not remove saved addresses. Opening a saved Lotus still checks
membership at its leader.

**GPU-first admission:** Astro measures the selected physical NVIDIA device
and passes its UUID to the native process when available. An existing paired
owner does not need an idle GPU or valid utilization percentage; actual
memory, foreground protection, fresh hardware readings and shared operation
limits are still required. The displayed requirement is a conservative
estimate (model file size + 1 GiB overhead + configured floors/operation
headroom), not a guarantee of a successful allocation. The app exposes
measured free memory and estimated required memory. A leader-only paired
request that cannot fit on the GPU or has unavailable GPU memory telemetry
can use the same experimental model and CPU V-page path when RAM admits
it; this is explicitly journaled. Remote native workers retain their
verified model/engine layout. No other model/chat service is substituted.
A reservation race before execution defers the same durable request.

**Context:** the leader compiles the objective, every preceding instruction
(including unanswered instructions), preceding outputs, and current
instruction in journal order. The native tokenizer checks the actual prompt
budget. If needed, model relevance scores over a bounded shortlist and
lexical relevance fold optional older outputs; every original remains in
the durable journal and can be selected again on later turns. The current
objective and instructions are required, and an explicit context-limit
error is reported if those alone exceed the bounded model window. Context
selection is not a guarantee of perfect model recall or compliance.
One-node paging exports/restores revision 1 with no parent; distributed
state uses the normal revision-1/revision-2 chain. The same experimental
native backend produces the actual answer. The current system executes
bounded model-generation turns, not arbitrary external tools or unlimited
autonomous multi-step actions.


### Existing intelligence pairing is sufficient

A normal launched Roots host recognizes the existing saved desktop connection
key (or its separate intelligence key) on the bound Encounter control route.
The phone proves possession using a domain-separated HMAC over the authenticated
REP/2 TLS transcript, leader identity, device identity and operation. No raw
key is transmitted. The host retains only a credential-bound, locally scoped
authorization receipt; key rotation, blocking or explicit revocation invalidates
it. The receipt allows cognitive execution for that bound device without turning
on public Astro sharing, granting translation-market access, or arming a remote
native worker. Resource capacity and limits are still checked by Astro.

When the phone creates or opens a Lotus, authorization is established
automatically using its saved credentials. Existing queued objectives and
addresses remain intact. No per-Lotus desktop grant or model selection screen
is required. The leader resolves the saved native provider if present; otherwise
it discovers the installed pinned experimental CUDA engine and selects the
smallest compatible installed full-attention Llama/Qwen2/Qwen3 GGUF from the
shared AI runtime. Native preparation resolves the configured paths and cache mode. If these assets are absent, it reports that actual prerequisite;
it does not silently start ordinary chat inference, download weights, or
substitute a translation model.

For a leader-only paged run the same native process prefills, saves a
checkpoint, indexes the numerical page inventory, restores the slot and
generates using that page representation. This is a local experimental
paging run, not a claim of inter-device KV transfer. Remote worker runs
continue to use the existing authorized Axon native state protocol.
The local restore path has native smoke coverage but requires real runtime
and CUDA qualification.


**Encounter Axon support:** the Android leader/participant picker uses the
same AxonRegistry as Roots Home and Encounters. An existing unblocked
Encounter subscription is sufficient; a legacy private .axon subscription
is not required. The normal desktop host accepts Lotus control over the
existing REP/2 TLS transport on TCP 8235. A live authenticated encounter
provides a transient route hint; a targeted UDP 8235 discovery request
resolves the same persistent signing identity when needed. All route hints
remain untrusted until the existing TLS-bound REP/2 proof succeeds.
The leader must recognize the phone's existing Encounter identity. No
private invitation tokens are exported or synthesized. The Encounter leader
identity is the canonical address for a Lotus created through this transport;
older private-LAN addresses are unchanged. These two identity domains are
not silently interchangeable.

The phone displays bound peers and their current connection status. Select
the connected leader, then choose additional participants from the same list.
The **Add Axons** button on an existing Lotus opens the participant picker;
a leader/creator can approve additions explicitly, other members request
approval. The current version requires the leader to recognize selected
participant identities too. Offline peers can be listed, but cannot receive
live work until their route is available.

Public knowledge permission is not GPU permission. Encounter membership
allows only scoped Lotus control; the owner must explicitly grant cognitive
compute via the desktop Lotus Mesh setup. Such grants do not authorize
private translation or raw native worker sessions. A Lotus created through
Encounter control currently runs intelligence on its leader; the separately
authorized private-Mesh native worker protocol remains available for
private-route Lotuses. Secondary same-PC Lotus-only nodes still use that
private route. No new BLE-only or Internet transport is claimed.

On updating the normal desktop host, allow its prompted TCP and UDP 8235
firewall rules for Private/LocalSubnet only. The host log prints
ROOTS LOTUS: authenticated Encounter control on TCP 8235. Its Mesh setup
shows the Encounter ID and actual listener port. Update both host and
Android application before testing. The model-free Windows integration
test uses actual REP/2 TLS, an Encounter-only peer, scoped creation,
participant instruction, join approval, blocking and private-route
isolation. Device testing remains required.

### Shared creation and execution semantics

Open **Lotuses**, select **New Lotus**, and select a leader from the same saved
private Axon bindings used by the main Roots screen. The phone and leader must be mutually recognized. Additional participants are
selected from the intersection of the phone's bindings and the leader's
bound peers. A private-route Lotus can select one optional native inference
worker; otherwise the leader's configured GPU executes the work.

Creating a Lotus and authorizing intelligence are separate operations. A
mutually recognized phone can create a bounded, durable journal and obtain its
address before model setup or Astro compute consent. The initial objective
and subsequent instructions remain queued until the leader has a resolved
native model, an available native slot, and compute permission from the
creator's binding or existing verified pairing. The queue skips ineligible Lotuses. Model preparation,
granting compute, or releasing the native slot wakes eligible work. Never
started instructions survive a restart; interrupted inference is not replayed.
Compute sharing grants remain session-local, as before.

The phone displays the waiting reason (unrecognized pairing, missing
experimental engine or model, busy leader, etc.) and the next setup step. Foreground request failures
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

For GPU execution, the normal leader automatically prepares the installed
experimental provider and accepts the phone's verified saved pairing. For
knowledge-only devices without an existing compute pairing, use explicit
Astro authorization. When selecting a remote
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
