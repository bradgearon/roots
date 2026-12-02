# Dynamic Star voice discovery

Status: integrated experimental live speech implementation. The desktop speech
sidecar detects anonymous speaker regions, matches them locally, and submits
new voice observations to the existing Forge client. It keeps the existing
fallback voice until a synthetic Star is ready and never awaits Forge on the
capture or playback callback. Real model/device qualification remains open.

## Configure (opt-in, same Windows machine)

Start the updated Six Stars `feature/translation-main` launcher:

    launch.cmd --voice-forge

Then start Roots `feature/desktop-surface-inworld`:

    launch.cmd --voice-forge

Six Stars uses its normal model downloader to obtain the pinned Qwen3-TTS
1.7B VoiceDesign GGUF and owns the authenticated loopback Forge on port 8102.
The design model loads only on demand and normally unloads after the synthetic
reference is generated. The existing 0.6B Base model stays on port 8101.
The launcher creates a stable random token at
%LOCALAPPDATA%\SixStars\forge-token.txt and defaults the registry to
%LOCALAPPDATA%\SixStars\VoiceForge. Roots uses the same token path by default,
reading it at request time. No Python or separate acoustic model is needed.

Roots now uses deterministic .NET analysis of clean 16 kHz PCM for coarse
pitch, pitch variation and vocal dynamics. This is not a native port of
Timbre-Whisper and does not reproduce its learned timbre captions. The
legacy timbreRevision field carries the descriptor algorithm version, not
a learned model checkpoint. Only broad acoustic descriptors reach Six Stars;
the created voice is an original synthetic reference, not a source recording.

Overrides: ROOTS_VOICE_FORGE_ENABLED=1, ROOTS_VOICE_FORGE_TOKEN_FILE,
ROOTS_VOICE_FORGE_PORT; SIX_STARS_START_VOICE_FORGE=true,
SIX_STARS_VOICE_FORGE_TOKEN_FILE, SIX_STARS_VOICE_FORGE_PORT,
SIX_STARS_VOICE_FORGE_REGISTRY. Keep token paths and ports matched.
The existing Roots translation secret remains separate.

## Native audio activity and speaker tracking

The live speech branch is included in this feature branch. The speech worker
now has an optional native 48 kHz PCM16 → anti-aliased 16 kHz lane, continuous
10 ms NeMo speaker probabilities, acoustic energy and eight-band Goertzel
spectral-flux hints, 100 ms speaker-transition hysteresis, overlap/uncertainty
handling, bounded speech regions and CAM++ matching. Cheap activity and DSP run on CPU; Nemotron runs on CUDA by default. A 20 ms RMS gate avoids neural inference on quiet isolated PCM, parks the stream after three seconds of quiet, and retains a short pre-roll for wakeup. The gate detects acoustic activity, not speaker identity or guaranteed speech.
Nemotron supplies the assumed active speaker channel. The native worker
releases live evidence at least every one second of an active region.
A small amplitude-normalized spectral texture per channel provides a
cheap change hint. CAM++ confirms exclusive speech after two seconds
of clean audio, on sustained texture change (with a fresh sample budget),
or a periodic eight-second refresh. An acoustic change alone never
enrolls a speaker or assigns a different synthetic voice. The confirmed
channel-to-track index stays cached between turns; a confirmed return
can move the same track to a recycled channel. The playback policy is
greedy about existing knowledge: a weak embedding refresh keeps the
current track, a clearly stronger competing profile changes it, and a
repeated novel result can enroll a new track. Returning unbound channels
are matched by best cosine similarity across the original anchor and up
to three confirmed examples. A weaker playback assumption does not
update the profile or collect uncertain enrollment audio. All thresholds
are initial tuning values, not measured accuracy guarantees.

The stable identifier is an anonymous GUID, not a hash of a changing
embedding. The local Forge binding is a keyed hash of the application
namespace and track ID, independent of sample changes or dates. The
profile records first/last observation UTC dates, bounded examples and
the returned synthetic Forge voice ID. The ready diagnostic includes the
full generated ID and registration/lookup UTC time. Stored IDs are
metadata, not a substitute for authenticated registry lookup.
Only authorized fictional-character catalogs retain these acoustic
profiles across launches. System-mix discovery keeps the profile index
in memory for the current session. A generated voice-only Star has its
own durable registry identifier; no global voiceprint lookup is added.

Use existing, explicitly pinned x64 builds of the NeMo-Speech.cpp ASR SDK
and sherpa-onnx C API SDK, with the actual model files and SHA-256 digests.
API reference revisions inspected when authoring this integration:
- NeMo-Speech.cpp e790e463b2913cff9f989a3df224c587f14b4c5c
- sherpa-onnx f5c335b4f9e6ea8a2271e593b02e715d32a02244

These revisions are source/API references, not claims of successfully built
or bundled binaries. Do not silently upgrade any existing runtime. Provision
Nemotron-3-Diarization converted to GGUF (eight channels, 10 ms native
output) and CAM++ ONNX from their authorized upstream artifacts. Record the
actual file hashes. The native worker verifies the expected output geometry
and refuses incompatible models. Its separate output directory isolates its
DLLs from existing Surface runtimes.

### Automatic Windows provisioning

With Visual Studio/MSVC, the existing Roots surface build, and SIX_STARS_ROOT
pointing to the Six Stars checkout, run:

    build-speech.cmd --speaker

No environment variables or manual SDK paths are required. Both this build
and the automatic first-use provisioning select CUDA device 0 by default.
Existing CPU-only builds remain separate and are not used as a silent
fallback.

This installs only the new speaker-lane dependencies in versioned directories
under %LOCALAPPDATA%\Roots. No global PATH changes, upgrades, or replacement
of existing models. The script downloads the NeMo-Speech.cpp 0.3.0 x64 CUDA SDK by default (the upstream Windows CUDA 13.0 package)
and sherpa-onnx 2.0.3 x64 MD Release no-TTS library SDK, the official pinned
Nemotron-3-Diarization Q8_0 GGUF, and the bilingual CAM++ ONNX model. All four
downloads have fixed SHA-256 checksums. Cached files with a mismatched hash
are rejected instead of overwritten. The speaker worker resolves these model
paths and hashes automatically at launch. The build does not provision the
separate Six Stars VoiceDesign model; use the normal Six Stars launcher.

The default diarizer uses GPU 0. CAM++ uses one CPU thread only when an embedding is needed. CUDA and CPU worker binaries and their DLLs have separate output directories. The CUDA release digest is resolved from the publisher's exact v0.3.0 release once and cached, never upgraded to latest. To use an existing alternative native SDK, configure all three SDK path variables below and select the matching backend.
Explicit model overrides require both the model path and its SHA-256 hash.

### Manual overrides

These variables are optional when using the automatic setup:

| Variable | Value |
| --- | --- |
| ROOTS_SPEAKER_BUILD | 1 (equivalent to passing --speaker) |
| ROOTS_NEMO_CMAKE_DIR | Existing NeMoSpeech package configuration directory |
| ROOTS_SHERPA_INCLUDE | Existing SDK include root containing sherpa-onnx/c-api/c-api.h |
| ROOTS_SHERPA_LIBRARY | Existing x64 sherpa-onnx C API import library |
| ROOTS_SPEAKER_DLL_DIRS | Semicolon-separated existing native runtime DLL directories, if needed |
| ROOTS_DIAR_MODEL | Absolute local Nemotron-3-Diarization GGUF path |
| ROOTS_DIAR_MODEL_SHA256 | Actual 64-hex digest of that GGUF |
| ROOTS_CAM_MODEL | Absolute local CAM++ ONNX path |
| ROOTS_CAM_MODEL_SHA256 | Actual 64-hex digest of that ONNX file |
| ROOTS_SPEAKER_BACKEND | cuda (default), or cpu |
| ROOTS_DIAR_GPU | 0 (default CUDA device), explicit GPU index, or -1 for CPU |
| ROOTS_SPEAKER_WORKER | Optional absolute path overriding the built worker |

Use the usual speech launch options, after starting Roots and Six Stars
(including the voice Forge server):

    launch-speech.cmd --all-audio --target en --interpret --discover-voices

For a user-authorized fictional-character application where the user wishes
to reuse voices across launches, explicitly use:

    launch-speech.cmd --pid 12345 --target en --interpret --remember-fictional-voices

The system playback mix uses anonymous session-only speaker discovery. Durable fictional-voice enrollment remains restricted to an explicitly selected application, because the mixed stream has no application attribution.

The latter keeps bounded normalized speaker embeddings and anonymous track
IDs in an application- and model-scoped private local catalog. Do not enable
this for real-person identification. The ordinary discovery flag uses a
fresh session namespace; it does not persist source speaker embeddings.
Neither mode persists original recordings or publishes embeddings to the
network. The synthetic Star remains in the Six Stars registry, independent
of the local speaker catalog. Changing model hash isolates the matching
space; deleting the local catalog or changing the Roots token breaks reuse.
Only user-authorized application speech should enter the pipeline.

Ordinary Inworld isolation and Whisper recognition remain independent of
speaker discovery. The optional native lane consumes isolated audio in 250 ms
batches on a bounded eight-second queue, at below-normal process priority. After three seconds of low-energy isolated PCM the neural stream finishes its pending tail and parks with both model weights resident; subsequent quiet batches do not invoke either model. On activity, the worker resets its streaming context, rechecks speaker assignments and uses one prior batch for pre-roll. This does not gate ordinary ASR or translation.
If it falls behind, stale samples are discarded, the native stream and
anonymous channel assignments reset, and processing resumes at the next
retained interval. Only timestamp-correlated, sufficiently covered,
unambiguous speaker evidence may select a ready synthetic voice. Otherwise
the configured preset remains in use. A native speaker failure disables only
the optional lane for that session, not translation.

Once a track has accumulated five seconds of clean speech, Roots submits a
voice observation asynchronously. The local console reports sample collection,
request submission, queued/working, ready, busy/unavailable, and failed states.
The Forge job can take longer than a phrase; never interrupt a phrase to
change its voice. The Roots host's .NET acoustic descriptor and the Six Stars native VoiceDesign service must be enabled for actual creation. Native diarization alone does not create a voice.

Native model-free region checks can be built with the existing Surface CMake
tree and run using CTest. Verify the full Windows build and actual model
inference, cross-language recognition, speaker thresholds, GPU contention,
audio routing, first PCM, and sustained playback before treating the feature
as production-ready.

## Provider contract

Use SurfaceVoiceForgeClient from Wds.Roots.Api.Surface, or send JSON to
POST http://127.0.0.1:8224/api/surface/v1/voice/observe with the
X-SixStars-Token header containing the local Roots translation token.

Fields:
- applicationKey: a stable application namespace, not a process instance ID.
- speakerKey: a trusted, application-local character or speaker-track key.
- pcm: optional base64-encoded, signed little-endian PCM16 mono at 16 kHz,
  5–15 seconds. Do not submit mixed voices, music-only input, protected
  audio, or speech without authorization. Null means lookup only.

The response is an asynchronous status with bindingKey and state.
GET /api/surface/v1/voice/{bindingKey} returns queued, working, ready,
unbound or failed. Poll infrequently off the audio path, or check at the next
dialogue boundary. 429 means backpressure, 503 means disabled/unavailable.
The queue holds four pending jobs, with one active worker. A ready response
contains voiceId, starId, voiceCloneAudioFile, voiceCloneRefText,
voiceDesignPrompt and xVectorOnly, compatible with the existing explicit
reference-audio TTS request fields. The reference audio is the generated
synthetic preview, not the captured speaker's recording.

At a later encounter, first resolve the application/speaker keys without
audio. A persisted Six Stars registration can be reused without acoustic analysis or regenerating a preview. A missing binding can be supplied a sample
on the next clean speech segment. No source recording is written to disk or
sent to Six Stars. Only a keyed local binding and filtered acoustic qualities
are sent. Stop capture/observation when the application is no longer authorized.

## Verification

Run dotnet run --project tests/Roots.SurfaceChecks -c Release. Synthetic acoustic fixtures require no checkpoints. Actual checkpoint
compatibility, generation latency, cross-language accuracy, VRAM contention,
speaker segmentation, and end-to-end live playback must still be qualified.
Do not replace original speech or mute the application as a consequence of
voice discovery alone.

## Later work

Track source
character associations in the private Experience Tree; add optional review,
rename, preview, activation, and explicit creation of interactive characters.
A voice-only registration does not infer personality, backstory, or identity.


## Fast neural voice-presentation reading (provisional dubbing)

Submit an exclusive 0.75–1 second 16 kHz PCM16 window on the native
speaker lane as soon as possible, even before CAM++ confirms a track.
This is a separate neural operation, not gender identity recognition,
not a voiceprint, and not a requirement for transcription. An anonymous
turn is keyed by generation/channel and source sample interval. A reading
can follow a subsequently confirmed CAM++ association, whether the promise
completes before or after confirmation. Backfill only recent exclusive
turns on that same channel/generation, stopping at a different channel,
disputed match, known conflicting identity, or a two-second horizon.
Once associated, reuse the cached reading for that confirmed track across
quiet boundaries and generations. Unbound readings never cross generations.
An uncertain reading can be retried on fresh speech. Initial 0.55 softmax threshold is a
greedy heuristic, not calibrated confidence.

The authenticated local binary WebSocket at
ws://127.0.0.1:8224/api/surface/v1/neural accepts bounded RNV1 request frames
with independent uint64 IDs. A single reader completes asynchronous client
promises. Host admission is four active/queued requests with one GPU
inference at a time. No HTTP polling, no PCM persistence or network
publication, and no blocking capture, ASR, PLaMo or Forge. Class results
are ephemeral; stale results can update only their original retained turn.
On --voice-forge startup, the host begins warming a cached model; the
speech client also connects before opening other native models. Warmup
executes the actual GPU graph once on a synthetic tone. Log elapsed warmup
and per-reading latency with anonymous channel/track labels. The first
request may take up to 45 seconds while cold without discarding a late
useful result. At the render boundary only, wait up to 500 ms for an
already pending, matching reading (never wait on voice creation or delay
ASR/translation). Recheck the generated binding after this short grace.
Failed readings keep the configured preset, with bounded demand-driven
retries. A failed model initialization needs a host restart after the
runtime/model is fixed.

Pinned checkpoint:
prithivMLmods/Common-Voice-Gender-Detection-ONNX at
d26451e1fdf1759ac7d2566d4b25304e72b5614a, onnx/model_fp16.onnx,
Apache-2.0, SHA-256
f619ba9f6f4007b9e0c36a8872a443bcfc8169bd54b1c3bfe1e71deff9880b57.
The optional script Ensure-VoiceReadingModel.ps1 caches and verifies it;
build-speech.cmd --speaker and discovery launches provision it automatically.
The Roots .NET host pins Microsoft.ML.OnnxRuntime.Gpu 1.27.0 (CUDA 13.0,
cuDNN 9). Ensure-VoiceReadingRuntime.ps1 provisions the NVIDIA Windows x64
cuDNN 9.21.1.3 CUDA 13 archive (SHA-256
a511373690548296fb75897a259f58a44f2419c89e848e5c46030ee0bd369bf4,
from the NVIDIA redistrib_9.21.1.json manifest). This is a separate local
runtime under %LOCALAPPDATA%\Roots\voice-reading-runtime, not a global
installation. Preserve the archive license and complete DLL family.
The script runs on --speaker builds and voice-discovery launches; launch.cmd
--voice-forge also provisions it if the classifier model is already cached.
Cached installs are reused. The NVIDIA CUDA 13 x64 toolkit must already
be installed; the host locates its compatible bin\x64 or bin DLL
directory, preferring CUDA_PATH and then versioned installations.
ROOTS_VOICE_READING_CUDA_BIN and ROOTS_VOICE_READING_CUDNN_BIN explicitly
select existing compatible DLL directories without downloading replacements.
Only the Roots host process PATH is changed, at model initialization.
No global PATH edit or driver/toolkit upgrade. Device 0 is the default,
ROOTS_VOICE_READING_GPU selects another CUDA device. Existing NeMo, Inworld,
CAM++, Qwen and PLaMo versions are unchanged. GPU session creation failure
is logged once and does not select a CPU model or block normal translation.

At each phrase boundary, a loaded/generated synthetic voice always wins.
Otherwise use a completed neural reading for the actual interval or the
confirmed track; male-class maps to Astral Stream and female-class maps to
Elusiaa. Astral Stream follows the actual Six Stars desktop implementation:
its default teacher borrows the Benaveil profile/reference, using the
astral-stream actor identity; ROOTS_ASTRAL_VOICE_ID may name a registered
override. Both reference profiles are staged by Build-DesktopSpeech.
If either preset or a reading is unavailable use the configured fallback.
Never change a phrase already being synthesized. The class does not alter
the speaker identity, embeddings, synthetic Forge registration or durable
speaker catalogs. Live model graph compatibility, short-window multilingual
quality, GPU occupancy and first-phrase latency require Windows/CUDA tests.


### Short alternating speakers

Retain a bounded, ephemeral provisional classification lane per exclusive
diarizer channel/generation. Keep up to one second of that channel's clean
PCM across brief interjections; other channels and overlap never enter its
sample. Retain the result across short replies on the same channel even
before CAM++ supplies a profile. Retire unbound channel lanes after an
eight-second source-time absence or a generation/track change. Historical
turn metadata continues to resolve already queued dialogue; a confirmed
track can reuse its own class after a generation reset. A distinct track
assignment starts a fresh lane. If multiple material channels have the
same known class, use that shared provisional preset, not a guessed
generated speaker. Unresolved or conflicting classes still fall back.

Keep the diarizer alive for three seconds of quiet (instead of one) so
normal conversational pauses do not repeatedly clear its per-channel
embedding buffers. A usable returning embedding match (cosine >=0.60 and
margin >=0.05) can accumulate exclusive synthetic-enrollment PCM without
learning the profile; strong learning thresholds stay at 0.72/0.08.
Weak or contradictory matches still cannot collect. These are initial
heuristics that require multilingual short-turn and false-match tests.
