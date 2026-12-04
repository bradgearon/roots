# Six Stars application client boundary

The separate .NET 9 project `Wds.Roots.Client` is intentionally independent of
the Roots host, native libraries and model executables. Applications reference
the project during development or consume the versioned NuGet package after
publication. Build/pack with `dotnet pack src/Wds.Roots.Client -c Release`.

The initial operation is local `intelligence.chat` on the authenticated
loopback service. It creates an Axon desire, selects the mapped resident
provider, shares Astro admission with cognitive work, and retains the existing
Six Stars JSON and SSE semantics. No caller-specified URL is accepted and
no model API key or Roots credential is forwarded to the model. The request
and response are not written to the cognitive journal. On provider failure
the request fails rather than silently bypassing the mesh.

This increment does not provide remote interactive chat, remote vision/audio,
native-KV exchange for ordinary chat, provider auto-start, or a general
OpenAI proxy. Existing mapping files use the resident default for the new
chat capability. Only the existing verified Six Stars Gemma provider is
supported. The 4 MiB request bound is a transport safety limit, not a token
limit; max_tokens is passed through unchanged if present.

Remote chat requires an authorized job/stream Axon operation with cancellation,
correlated chunk sequence and final status over the existing authenticated
transport; it must not expose the local control plane or route conversation
content to unrelated nodes. Native chat and other capabilities should be added
as separately typed provider adapters and routed by Astro/Intelligence.

## Resident speech increment

The independent `RootsSpeechClient` reuses the same local identity/credential
resolution and exposes three typed needs: `speech.transcribe`,
`speech.synthesize`, and `speech.voice-clone`. The local speech adapter
validates bounded WAV/JSON inputs, uses fixed loopback provider addresses,
and shares Astro's existing resident operation budget. ASR and TTS have
independent provider gates; each request retains its admission through the
final response byte. TTS uses a single open response stream per synthesis
part without intermediate WAV buffering or per-packet requests. Existing
voice registration/recovery and complete-WAV output are preserved.
Whisper still processes one completed WAV per utterance, not partial
transcripts. Older mapping files default to the new resident speech
backends if no speech mapping exists. No audio, text, or clone samples
are sent to remote peers or retained in the cognitive journal.

The Six Stars resident launcher opts in with `--roots-mesh`. Roots'
desktop speech and telephone workers use the SDK by default; explicitly
configured local provider endpoints remain available for diagnostics.
Dedicated VoiceDesign, vision, telephone intelligence, remote speech
session transfer, and relocating engine ownership remain outside this
increment. The Six Stars launcher still provisions and starts the
resident engines. The client does not run another model or mesh.

Model-free checks:
```cmd
dotnet run --project tests/Roots.ClientChecks -c Release
dotnet run --project tests/Roots.LotusMeshChecks -c Release
```

## Astro brain residency (Windows)

The resident launcher now enrolls in the local Astro brain controller when
started with --roots-mesh. Only the launcher starts/stops its owned
llama-server child. Astro controls residency and has a separate lease for
chat, vision and resident cognitive work. Speech engines remain resident.
The controller keeps no prompt, transcript, screenshot, or GPU context.

Default policy: 120 seconds idle, 1500 MiB minimum free VRAM, 15 seconds
stable recovery, fullscreen priority, local learned GPU-heavy executable
names (stored as hashes), optional Windows reclaimable file-cache prefetch.
Recognized running applications inhibit loading even when minimized.
The first run is detected by fullscreen/actual VRAM pressure and dedicated
GPU-memory counters; known later runs are detected by fast process snapshots.
Neither ETW nor shader I/O tracking is required or implemented here.
NVML provides fast total free-memory observations; existing Astro hardware
sampling is the fallback. WDDM counters are best effort and multiple GPUs
use conservative minimum free VRAM. These are heuristics, not guaranteed
preallocation interception.

Cold admission estimates GGUF/projector sizes plus runtime overhead and
requires additional free VRAM. Observed allocation deltas refine estimates.
Pressure cancels current brain leases, waits up to two seconds to drain,
then stops the owned process. Normal idle eviction never interrupts a lease.
Explicit chat, pending resident cognitive work, opening Six Stars and
microphone activity request warming; background vision and autonomous
initiative checks cannot wake an idle model. If Roots is unavailable the
launcher does not initiate a new GPU allocation. Its already-loaded child
is retained until contact resumes or the launcher shuts down.

The authenticated local control plane is /api/tree/v1/astro/residency
(status, policy, warm, engine). Policy and learned application profiles
are stored in the local Mesh data directory. Disable policy by setting
Enabled=false (keeps the enrolled brain resident). No application can
submit an executable path or command. Ordinary local inference defaults
to the Astro path; explicitly configured diagnostic provider overrides
can bypass residency accounting and should not be used concurrently.
Unload loses process-local KV cache, not persisted Star conversations or
Roots journals. Prefetch is not a serialized GPU context.

Model-free state checks cover idle, demand, game pressure, drain,
hysteresis, insufficient headroom and background non-waking behavior.
Windows GPU, PDH and actual launcher integration need qualification.
