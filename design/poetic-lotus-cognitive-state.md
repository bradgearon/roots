# Poetic Lotus — exact shared cognitive checkpoint qualification

Status: experimental implementation, not a measured two-device result. The
first increment uses the existing pinned llama.cpp b11960 native C++ slot
save/restore API through a dedicated host-owned local process. C# orchestrates
the existing Roots private Axon/TLS path; no Python runtime or new public port.

The Astral Stream research architecture and AstralResearchStore (Six Stars,
feature/resident-desktop-service, e6443795a7cb7861b9213477fc25cd80878542ba)
guide the project lifecycle: immutable objective, explicit selected participants,
ordered stages, atomic checkpoint, journal, cancellation and inspectable failures.
This deliberately small test does not implement automatic replay or live chat
instruction updates. A future persistent Lotus can resume from a validated
checkpoint instead of replaying its work.

## Protocol

1. A and B explicitly choose the same text-only GGUF, exact b11960 engine
   pack and matching inference settings. Fingerprint model bytes, engine and
   native libraries and fixed state configuration. Do not assume model names
   or a common tokenizer suffice. B explicitly arms one bound private Axon for
   one test; this includes trust to restore that peer's native serialized state.
   Native deserialization is not a sandbox and is unsuitable for strangers.
2. A formats the user's shared notes once, prefills the native context, saves
   the actual sequence file and advertises a versioned content-addressed
   manifest over the authenticated private Mesh connection.
3. B requests missing blocks, reconstructs the exact state, verifies the
   entire SHA-256, validates its text-token header and restores it into its
   own native slot. A waits for acknowledgement, then writes the opening.
4. A formats the opening plus the continuation request, prefills that state
   and publishes a second manifest referencing the original state digest.
   B keeps the verified base file and requests only missing content hashes.
   Content-defined chunk boundaries resynchronize after offsets shift. No
   repeated upload of identical blocks; no raw notes or opening text sent as
   separate Mesh messages. The checkpoint contains recoverable token IDs
   and sensitive model state: it is private data, not anonymized embeddings.
5. B restores the reconstructed revision and executes a completion with
   the recovered exact token list, using the restored native cache. Return the
   second half and actual cache_n/prompt_n, timing and generation count.
   A persists both halves and transfer telemetry. A zero-cache result is
   explicitly unqualified, not evidence of successful prefill reuse.
6. Both owned inference processes and temporary files are cleaned up when
   work ends. No public seeding, billing, contribution credit, fallback to a
   different model, automatic retry, or foreign process termination.

Each snapshot is bounded to 384 MiB, 4096 text tokens, and at most 6145 blocks.
Block lengths, frame order, scope/run/revision, parent and hashes are verified.
Initial and updated snapshots are opaque native files, not addressable
neuron activations. The sender reads actual requested blocks, not a synthetic
estimate. Whole-file reconstruction and native restore are still required on
B; only missing binary blocks cross the network. Reuse varies with serializer,
model, checkpoint layout and prefix changes. A large delta or zero reuse is
a legitimate experimental outcome. Retained project records do not contain
the native files. Interrupted temporary files may require local cleanup.

## Research increments, not claimed production integrations

- Quieting: current exact immutable prefix/revision selection, two snapshots,
  bounded state budget. Later integrate query-aware block selection (Quest)
  only after validating output quality against exact full state.
- Lily: content hash recognition and deterministic byte reuse now. Later
  compare learned importance/activation ablations with the existing Cognitive
  Atlas and model-specific Gemma Scope features.
- Axon: existing private certificate-pinned TLS and member proof, new
  explicitly authorized work operation; no public directory publication.
- Astro: one host-owned experiment at a time and the existing shared remote
  admission budget. Owner controls CPU/GPU selection, no silent GPU sharing.
- Honey: measure full vs transferred bytes and actual prefill reuse; evaluate
  the two halves for coherence, required notes and factual continuity manually.
  Do not equate a high cache hit rate with better writing.
- AKV/KVCOMM/CacheBlend: future controlled selective retention and non-prefix
  reuse/correction adapters. A content hash does not establish semantic
  compatibility of a KV block in a different preceding context.
- Cache-to-Cache (C2C): requires a trained compatible projection and quality
  checks for each model pair. No arbitrary cross-model tensor concatenation.
- Recurrent fixed-size memory: a separate model/engine capability, not a
  property of an ordinary transformer snapshot.

Reference implementation contracts:
- https://github.com/ggml-org/llama.cpp/blob/b11960/tools/server/README.md
- https://github.com/ggml-org/llama.cpp/blob/b11960/src/llama-context.cpp
- https://github.com/ggml-org/llama.cpp/blob/b11960/tools/server/server-common.cpp
- https://github.com/mit-han-lab/Quest
- https://github.com/FastMAS/KVCOMM
- https://github.com/LMCache/LMCache
- https://github.com/thu-nics/C2C
- https://github.com/thu-nics/AKV
- https://deepmind.google/models/gemma/gemma-scope/

These research systems are references; none of their trained projection
weights or native attention kernels is bundled or claimed to be implemented
in this increment.

## Run the two-device experiment

On both trusted Windows x64 devices, check out `feature/lotus-cognitive-state`,
rebuild/restart the normal Roots desktop host, enable private Mesh listening,
and bind each device to the other. Use existing private Mesh administration.
On the receiving device, enable Astro remote compute sharing, with reciprocal-only
disabled for this unpaid experiment. The receiving device must have available
RAM/VRAM and fresh hardware observations.

Launch `launch-lotus.cmd --poetic` on each device (or select **Poetic Lotus —
two devices** from the existing Lotus window). Choose the locally installed
trusted llama.cpp b11960 engine and the identical text-only single-file GGUF
on both. CPU/GPU selection and engine/DLL bytes must match. Prepare the model
on the owner. On the worker select the owner and click **Arm as worker**;
check that the displayed state profiles match. Worker consent is one-use
and expires after 15 minutes.

On the owner select the worker, enter the title and background notes, and
click **Run two writers**. Roots starts dedicated native inference processes
on both devices on loopback port 8249. No separately running LM Studio server
is needed; leave sufficient resources free. The owner displays the two halves
and stage-by-stage measurements. Stop/disarm is explicit; no automatic
retry or fallback. The worker authorization is consumed when admitted.

The local run directory is
`%LOCALAPPDATA%\Roots\Lotuses\Poetic\runs\<run-id>` (objective.json,
checkpoint.json, journal.jsonl). These contain private notes/results; do
not publish them unintentionally. Native scratch files are deleted on
normal disposal; remove abandoned private scratch directories after stopping
the host if a hard crash interrupts cleanup.

Model-free checks: `dotnet run --project tests/Roots.LotusChecks -c Release`.
These check exact binary reconstruction, changed-block accounting, invalid
identity/version/size, corrupted frames, and a synthetic slot header. They
do not establish real native restore success or story quality. Qualify those
on two actual compatible devices and record the reported cache and transfer
measurements. If zero native reuse or zero changed-block savings is reported,
the run is explicitly marked Unqualified even if both story halves exist.
