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
