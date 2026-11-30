# Dynamic Star voice discovery

Status: initial voice-only implementation. This does not yet perform diarization,
identify people, or automatically subscribe to the application's audio capture.
The trusted speech provider must submit a clean sample for an already resolved
application/character/track key. Keep the existing voice fallback until a
forged voice is ready; never wait for a Forge result on the audio callback.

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

Connect the provider's speaker-resolved speech event to this client;
select the resulting synthetic voice at an utterance boundary; track source
character associations in the private Experience Tree; add optional review,
rename, preview, activation, and explicit creation of interactive characters.
A voice-only registration does not infer personality, backstory, or identity.
