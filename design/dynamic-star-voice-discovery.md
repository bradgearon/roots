# Dynamic Star voice discovery

Status: integrated experimental live speech implementation. The desktop speech
sidecar detects anonymous speaker regions, matches them locally, and submits
new voice observations to the existing Forge client. It keeps the existing
fallback voice until a synthetic Star is ready and never awaits Forge on the
capture or playback callback. Real model/device qualification remains open.

## Configure (opt-in, same Windows machine)

Use separately provisioned local, pinned Hugging Face snapshots of
laion/timbre-whisper and Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign, with their
respective model dependencies. Keep the current PLaMo, whisper/ASR, and TTS
Base model pins unchanged. Do not point the worker at an unpinned model alias.
Timbre-Whisper is CC BY 4.0; see its upstream model card for attribution.

Set these environment variables before starting the Roots host:

| Variable | Value |
| --- | --- |
| ROOTS_VOICE_FORGE_ENABLED | 1 |
| ROOTS_TIMBRE_PYTHON | absolute path to isolated Python interpreter with torch, numpy, transformers |
| ROOTS_TIMBRE_WORKER | absolute path to native/desktop-surface/audio/timbre_worker.py |
| ROOTS_TIMBRE_MODEL_DIR | absolute path to the local Timbre-Whisper snapshots/<commit-sha> directory |
| ROOTS_TIMBRE_REVISION | matching lowercase 40-character commit SHA |
| ROOTS_TIMBRE_DEVICE | cpu (default), or cuda:0 |
| ROOTS_VOICE_FORGE_TOKEN_FILE | absolute path to a private shared token file, 64 lowercase hex characters |
| ROOTS_VOICE_FORGE_PORT | 8102 (default), same as Six Stars |

Start the Six Stars voice Forge branch with the corresponding token file,
registry directory and pinned VoiceDesign snapshot. The existing Roots
translation token authenticates the trusted local observation client; it is
separate from the Forge token. Keep both files private and stable. Rotating the
Roots translation secret changes the binding namespace in this first version.

## Native audio activity and speaker tracking

The live speech branch is included in this feature branch. The speech worker
now has an optional native 48 kHz PCM16 → anti-aliased 16 kHz lane, continuous
10 ms NeMo speaker probabilities, acoustic energy and eight-band Goertzel
spectral-flux hints, 100 ms speaker-transition hysteresis, overlap/uncertainty
handling, bounded speech regions and CAM++ matching. The DSP runs on CPU
without a shader dispatch or GPU readback. NeMo retains streaming context;
the change detector does not gate arbitrary audio or guess speaker identity.
The CAM++ model is used on clean exclusive regions, initially after two
seconds of accumulated speech and on subsequent acoustic-change/refresh
events. The matching thresholds (0.72 match, 0.45 novel, 0.08 margin) are
initial tuning values, not measured accuracy guarantees.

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

This installs only the new speaker-lane dependencies in versioned directories
under %LOCALAPPDATA%\Roots. No global PATH changes, upgrades, or replacement
of existing models. The script downloads the NeMo-Speech.cpp 0.3.0 x64 CPU SDK
and sherpa-onnx 2.0.3 x64 MD Release no-TTS library SDK, the official pinned
Nemotron-3-Diarization Q8_0 GGUF, and the bilingual CAM++ ONNX model. All four
downloads have fixed SHA-256 checksums. Cached files with a mismatched hash
are rejected instead of overwritten. The speaker worker resolves these model
paths and hashes automatically at launch. The build does not provision the
separate Timbre-Whisper and VoiceDesign Forge dependencies.

The default build is CPU-only for the new diarizer and CAM++ lane. To use an
existing alternative native SDK, configure all three SDK path variables below.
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
| ROOTS_DIAR_GPU | -1 (CPU, default), or explicit GPU index |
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
batches on a bounded eight-second queue, at below-normal process priority.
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
change its voice. The separate host acoustic-description/VoiceDesign service
must be configured for actual creation. Native diarization alone does not
create a voice, and the existing Timbre host analyzer still needs a native
replacement. No Python is installed by the native speaker setup.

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
audio. A persisted Six Stars registration can be reused without loading
Timbre or regenerating a preview. A missing binding can be supplied a sample
on the next clean speech segment. No source recording is written to disk or
sent to Six Stars. Only a keyed local binding and filtered acoustic qualities
are sent. Stop capture/observation when the application is no longer authorized.

## Verification

From native/desktop-surface/audio:
    python -m unittest -v test_timbre_worker.py

These tests use a fake analyzer and require no checkpoints. Actual checkpoint
compatibility, generation latency, cross-language accuracy, VRAM contention,
speaker segmentation, and end-to-end live playback must still be qualified.
Do not replace original speech or mute the application as a consequence of
voice discovery alone.

## Later work

Track source
character associations in the private Experience Tree; add optional review,
rename, preview, activation, and explicit creation of interactive characters.
A voice-only registration does not infer personality, backstory, or identity.
