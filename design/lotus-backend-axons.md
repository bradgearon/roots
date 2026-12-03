# Backend Axon intelligence (initial hosted provider)

Android and desktop Cognitive Lotus controls submit durable requests to the
Roots host, through the existing authenticated private Axon or Encounter
Lotus control route when remote. The leader resolves intelligence locally
through its Axon service; neither UI contacts the Six Stars model endpoint.
The first hosted model is Gemma 4 (Six Stars). The catalog also describes the
three existing Android models, but does not advertise them as executable
backend capabilities. Native KV execution remains an explicit experimental
choice, and existing model-less journals retain native execution semantics.

Run the normal Roots host and existing Six Stars service. Defaults are
http://127.0.0.1:8080/v1/chat/completions and six-stars-gemma4. Set
ROOTS_GEMMA_URL or ROOTS_GEMMA_MODEL in the Roots host environment if needed.
The legacy ROOTS_TELEPHONE_MODEL_URL and ROOTS_TELEPHONE_MODEL settings are
recognized on the host. Only loopback endpoints are accepted. No separate
Gemma weights are provisioned by Roots. The provider checks the returned
model identifier, bounds input/output, and serializes requests. An offline
or mismatched backend fails explicitly; there is no native or cloud fallback.
Remote-created cognitive work still requires the separate Astro grant and
runtime admission, and grant revocation cancels hosted work.

The local token-protected Lotus Axon service exposes the model catalog,
hosted generation, and knowledge resolution. The Telephone Lotus speech
worker now uses these service endpoints for inference and knowledge instead
of calling Gemma directly. ASR/TTS and the manual call safety gates remain
unchanged. Remote knowledge lookup still requires the explicit topic/peer
approval in the Telephone Lotus UI.

For a hosted cognitive Lotus, submit an instruction beginning with
`knowledge:` and a topic (1–80 characters). The service resolves the topic
against local knowledge and up to three selected, still-bound private
participant Axons using the existing need/deliver path. No objective or
conversation history is sent to knowledge peers. Evidence IDs, digests,
and text are retained in the Lotus journal and provided to Gemma as untrusted
data. Encounter-only peers cannot yet serve this private knowledge protocol.
This is an explicit scoped lookup, not automatic model-generated remote
search. No public mesh broadcast or automatic permission grant.

Hosted generation currently runs on the selected leader with its local
Six Stars provider. It is not yet an arbitrary remote compute offer or a
cross-device shared KV provider; the native KV path retains those separate
experimental semantics. Existing standalone phone intelligence, browser
translation, ASR and TTS are outside this increment. Device qualification
must exercise actual Gemma, Axon authorization, the Android UI and the
desktop host. Catalog selectability describes implementation support, not
live health.
