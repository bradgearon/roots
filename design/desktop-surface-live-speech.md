# Desktop live speech — first runnable integration (experimental)

The opt-in system-playback speech sidecar does not change the existing Surface launcher, host model configuration, Android, or Mesh. The branch targets A1 and the interpretation portion of A2; it does not claim complete native dialogue replacement.

## Actual service boundary

Six Stars already provides WhisperSpeechInputPipeline (PCM input, VAD, completed utterance transcription), LocalWhisperHttpSpeechStreamer, QwenCppHttpStreamingVoiceGenerator (24 kHz mono PCM windows), and transport-neutral ForgeServiceRequest, ForgeActorReference and ForgeOperations.VoiceRender. IForgeService currently implements content generation and review only; there is no existing remote voice.render service. Roots binds the real Forge voice.render request to the existing local streaming generator without calling actor.respond or updating actor memory, emotion or relationships. The optional project references an existing Six Stars checkout at build time; no vendored provider, model upgrades, new ASR engine or hosted fallback. The built app reads its copied voice profile and reference from its output directory, not the source checkout at runtime. The integration was authored against the observed Six Stars API revision. The provider repository is private, so public CI never checks it out or receives private-repository credentials. The full provider build runs locally with the existing checkout.

## Build and launch

1. Start the existing Roots host with launch.cmd. Start your existing Six Stars local Whisper and qwentts.cpp services separately; verify the ports (defaults below). No Roots launcher changes those processes.
2. In a Windows command shell, configure paths to the existing local resources. The build automatically selects a single adjacent checkout containing Wds.SixStars.Api, or accepts an explicit SIX_STARS_ROOT if there are several. That variable is not required when launching a built application. Example values are placeholders, not installed paths.

    set "SIX_STARS_ROOT=U:\the-six-stars"
    set "ROOTS_INWORLD_PYTHON=C:\path\to\existing\python.exe"
    set "ROOTS_INWORLD_CHECKPOINT=C:\path\to\existing\inworld.safetensors"
    set "ROOTS_INWORLD_DEVICE=cuda"

3. Run build-surface.cmd if not already configured and built. Run build-speech.cmd. By default the speech launcher processes system playback without a selected PID or focus requirement. The explicit `--all-audio` flag is equivalent. Start one speech sidecar and play audio from any application.

    launch-speech.cmd --target en --interpret --voice elusiaa
    launch-speech.cmd --all-audio --target en --interpret --voice elusiaa --record

   Startup reports missing local files, configuration names and the optional speaker worker explicitly, without logging captured speech, provider messages or token contents. Mix mode does not record transcripts unless `--record` is supplied and Experience is enabled. Use it only when all audible playback is intended for processing. A legacy `--pid 12345` option still selects one application tree and requires focus within 15 seconds.

   Default ASR is http://127.0.0.1:8000/inference and TTS http://127.0.0.1:8101; override with --asr or --tts for existing local services. Only numeric loopback HTTP is accepted; redirects and proxies disabled. Source is automatic. The existing Roots FastText model and correlated local Surface v2 translation socket are used, no model/llama/CUDA changes. Qwen target language support is the existing Six Stars normalizer subset, not every PLaMo language.

4. For a previously registered local Astral Stream voice use --voice astral --voice-id YOUR_REGISTERED_VOICE_ID. No Astral Stream asset/registration was verified in the checked actor profiles. Elusiaa uses the actual Elusiaa actor profile, configured voice ID and reference audio. A custom registered default voice can be selected with --voice default --voice-id ID. Explicit local --voice-reference and --reference-text override clone registration configuration. No automatic gender/identity classification is claimed; unknown speakers use the chosen preset, not a guessed speaker attribute.

5. Ctrl+C, desktop lock, native capture error, buffer overflow or recording pause (when recording) stops the session. Changing the foreground application does not stop mix capture. In legacy PID mode focus loss still stops capture. --no-record makes interpretation independent of Tree writes; --raw is an explicit debugging mode that feeds downmixed original audio without separation. Playback mix includes background applications and notification sounds; it does not capture the microphone directly. It is not a per-app, tab-isolated or source-attributed stream.

For optional anonymous streaming speaker discovery and synthetic Star voice selection, follow [Dynamic Star voice discovery](dynamic-star-voice-discovery.md). The existing fallback mode is unchanged.

## Pipeline and limits

Native WASAPI virtual process loopback explicitly requests 48 kHz PCM16 stereo. Default mix mode uses `PROCESS_LOOPBACK_MODE_EXCLUDE_TARGET_PROCESS_TREE`, anchored to the managed speech renderer's actual PID and creation time, so its own DirectSound output and child-process playback are excluded before recognition. The OS mixes remaining eligible render streams independently of the default endpoint; simultaneous speech can overlap and is not attributed to an application. A session-local native single-instance guard prevents two Roots speech sidecars capturing each other's output. The anchor is checked for liveness and interactive session; secure desktop remains fenced. Legacy inclusion mode retains the selected application's foreground fence. No microphone, audio recording or window injection. Protected/exclusive audio and additional Windows sessions need qualification; this is not a promise to capture every possible stream. Capture pipe is binary; no PCM in logs. Input is bounded; discontinuities and backlog stop the session rather than inventing coverage. Existing Inworld worker emits a mono estimated speech stem and aligned stereo residual; only the estimate goes into Six Stars VAD/ASR. The raw diagnostic mode is explicit. The existing ASR is phrase-stream ingestion with completed-utterance HTTP inference, not token-level/partial transcript streaming. Capture and speech rendering are separate bounded workers; slow ASR can exhaust capture capacity and stop.

Timestamp segments from capture sample ranges and correlate capture scope and transcript. Mix records use `system-playback` with no claimed application PID; legacy process records retain their selected PID. Store only semantic observations in the private Experience DB with the existing cross-process capture epoch commit gate. Original records are committed at ASR completion before translation queue admission; language evidence and translation are attached to the same grouped ID. Translation backlog is counted without discarding recognized originals. An unexpected source/provider failure can record an explicit coverage-gap marker at the last accepted capture time. No Mesh publication, public index, remote inference or raw media storage. The standalone sidecar does not take over the visual watcher's capture session/status.

Interpretation outputs one continuous DirectSound PCM stream, independent of the source application's output. It reuses SmartSurfaceAudioReader startup/refill and generation rate/jitter logic, with ordered packets, bounded queue, 12-second per-phrase live deadline, and a device-consumption event for fast producers. Playback starts from the smart reader's adaptive reservoir and measured packet timing. Expired phrases are skipped without a separate per-utterance completion predictor. A TTS/output fault disables presentation and discards pending speech while recording/translation continue if requested; interpretation-only runs stop. Original audio stays audible. Translation and synthesis of adjacent phrases overlap. Actual first-audio, real-time throughput and device underruns require live measurement.

## Explicit remaining A2 gate

WASAPI process loopback does not route or suppress sound. The branch intentionally never mutes the source application, and rejects replacement options. The existing routed SmartSurfaceAudioReader mixer can combine aligned Inworld residual with translated speech; a verified browser tab or authorized native endpoint route with independent fail-open restoration is still needed before enabling speech suppression. Do not confuse interpretation with replacement. Separation quality, protected media behavior, automatic speaker evidence/voice selection, target audio routing, browser capture, latency tuning and original-route recovery require hardware testing. No guarantee of perfect isolation, full-language TTS support or lip sync.

## Checks

Desktop speech CI compiles the native helper and runs synthetic PCM/framing/endpoint checks without private dependencies. Build the actual managed provider binding locally using build-speech.cmd, then launch-speech.cmd --self-test. The existing Surface suite tests both the routed original fallback and independent interpretation. Neither CI nor model-free fixtures establish real device, live Whisper/Inworld/Qwen behavior or correct source capture time on target hardware. On Windows, test two playback applications (one background), switch focus during speech, verify Roots DirectSound is absent from recognized input, test lock/stop, and verify recording remains off by default in mix mode.
