# Poetic Lotus — query-aware context and native shared cognitive checkpoints

**New optional v3 mode:** see [native demand-paged value cache](poetic-lotus-value-pages.md). It separates resident keys from independently addressable, query-faulted V pages. The opaque exact mode described below remains available. Both hosts must run the current branch.

Status: experimental implementation, not a measured two-device result. The
runtime uses the existing pinned llama.cpp b11960 native C++ slot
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
3. B requests missing blocks, reconstructs the exact state (including bounded
   Brotli compressed blocks or same-offset XOR residuals), verifies the
   entire SHA-256, validates its text-token header and restores it into its
   own native slot. A waits for acknowledgement, then writes the opening.
4. A formats the opening plus the continuation request, prefills that state
   and publishes a second manifest referencing the original state digest.
   B keeps the verified base file and requests only missing content hashes.
   Content-defined chunk boundaries resynchronize after offsets shift. No
   repeated upload of identical blocks; changed blocks can additionally use
   exact XOR residual compression against the verified parent. No raw notes or opening text sent as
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

## Active context and native attention experiments

Quieting now compiles shared context on the actual selected local model. Each
nonempty source line is a note. Unmarked notes are required; lines prefixed
with '? ' are optional, eligible for recoverable folding. The model scores
each note from 0 through 9 against the active writing query, with a strict
bounded JSON array result. The default optional-character budget is 70%;
100% is the full-note baseline and bypasses scoring. Invalid scoring retains
all notes. Up to 32 note lines are scored, otherwise the full context is used.
The immutable original text remains in the local objective journal, and
active/folded IDs, scores, and character counts are recorded. Both writers
receive the identical compiled background. After the opening, the local
model rescores folded notes against the continuation task. A score of 7 or
higher reactivates a note; invalid rescoring reactivates all folded notes.
The owner restores the first native slot after the scoring pass, appends
recalled context to the continuation request, and prefills revision 2. The
old prefix is never mutated in place. Thus reactivation actually changes
the numerical KV checkpoint sent through Axon, rather than just attaching
a textual relevance tag to the protocol.

Poetic state wire v2 keeps exact content-addressed reconstruction and adds
per-block raw, Brotli, or Brotli-compressed XOR residual encoding (smallest
encoding wins). PayloadBytes counts transmitted encoded bytes; ReusedBytes
counts blocks already present in the verified prior or current file;
CompressionSavedBytes counts saved bytes within newly transmitted blocks.
The three sum to StateBytes for a normal receiver. FramedBytes also counts
the inventory, request bitmap and frame overhead, not TLS record overhead.
Each decoded block and the complete file are still SHA-256 verified. No
tensor is approximated by the wire encoding. Both hosts must update.

### Native Quest reference mode (optional)

Build a separate pinned llama.cpp b11960 engine from a Windows developer
terminal using build-poetic-quest.cmd (use -Cpu for a CPU-only engine).
Select the printed llama-server.exe and copy the entire identical engine
directory, including DLLs, to the second device. Use the same GGUF and
the same GPU/CPU and Quest page settings on both devices. Do not replace
the existing stock engine. For a control run, set Quest pages to 0.
For a selective run, use 16 pages of 16 tokens per head; use a longer
background or a smaller budget if no actual pruning is reported. A value
of 0 in the patched engine uses the same non-flash attention graph without
pruning. The stock engine continues to work in exact mode.

The native adapter runs in the actual b11960 ggml attention graph for
supported one-token causal decode operations. It scans the live per-head
key vectors in 16-token pages and uses the Quest min/max dot-product bound
with the current query vector. It selects top pages under the head budget,
protects the first and most recent visible pages, preserves the causal
mask and leaves token positions unchanged. It emits a bounded native
pruning event with selected and eligible head-pages. The host fingerprints
the policy, refuses a stock engine in Quest mode, and marks a run with no
observed worker pruning unqualified.

This is a native attention-selection correctness reference, not the
optimized Quest CUDA implementation: the page extrema are recomputed,
the reference mask runs on CPU, Flash Attention is disabled, and dense
KQ and value matmuls remain. It can be slower, especially with GPU offload.
Unsupported attention paths stay dense. Native masking does not selectively
omit serialized KV pages from Axon: the full exact reconstructed state
remains necessary for the stock slot restore contract. Network savings
come from the compiled context, deduplicated blocks and lossless residuals.
The actual model behavior, GPU compatibility and latency need qualification.

## Research increments, not claimed production integrations

- Quieting: model-scored recoverable context, immutable prefixes, two bounded
  snapshots, and opt-in native Quest reference page selection. Compare exact
  and selective runs for story quality; fused sparse GPU execution is future work.
- Lily: content hash recognition, deterministic byte reuse and model relevance scores now. Later
  compare learned importance/activation ablations with the existing Cognitive
  Atlas and model-specific Gemma Scope features.
- Axon: existing private certificate-pinned TLS and member proof, new
  explicitly authorized work operation; no public directory publication.
- Astro: one host-owned experiment at a time and the existing shared remote
  admission budget. Owner controls CPU/GPU selection, no silent GPU sharing.
- Honey: measure full vs transferred bytes, residual compression, context scores,
  native pruning and actual prefill reuse; evaluate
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

Quest's scoring formula is implemented as a native reference, not the original
optimized kernels. The other named research systems remain references; no
trained projection weights or cross-context KV correction kernels are bundled.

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
These check exact binary reconstruction, changed-block and compression accounting,
recoverable context selection, invalid identity/version/size, corrupted frames,
and a synthetic slot header. The additional CI native job runs the C++ page
selection fixtures and compiles the patched pinned CPU llama library. They
do not establish real native restore success or story quality. Qualify those
on two actual compatible devices and record the reported cache and transfer
measurements. If zero native reuse or zero binary transfer savings is reported,
the run is explicitly marked Unqualified even if both story halves exist.
