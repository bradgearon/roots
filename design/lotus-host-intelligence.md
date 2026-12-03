# Lotus host intelligence

Both clients select an advertised logical provider from the chosen leader's catalog. The desktop uses the existing token-protected local Roots host control plane; a remote desktop leader is reached through the existing private Axon cognitive control operations. Android uses its bound private/Encounter Axon path, not a direct inference endpoint.

New Lotuses select **Gemma · Six Stars service (GPU)** by default. The host invokes the same loopback OpenAI-compatible provider used by Telephone Lotus, with default URL `http://127.0.0.1:8080/v1/chat/completions` and model `six-stars-gemma4`. Host-only environment settings `ROOTS_COGNITIVE_MODEL_URL` and `ROOTS_COGNITIVE_MODEL` override the defaults (or inherit the existing telephone settings). `ROOTS_COGNITIVE_GEMMA_DISABLED=1` disables this provider. Clients never receive endpoint URLs or executable paths. The catalog indicates configuration, not a live model health guarantee; inference checks service availability. Restart the host after changing environment settings.

The native KV provider remains a separate selection, configured in Poetic experiment. Legacy journals without a model ID retain native behavior. Native checkpoint transfer requires compatible profiles and explicit worker permission; the hosted Gemma chat endpoint does not expose native KV pages. No CPU or cloud provider is silently selected. Remote creators still require Astro sharing and a per-Axon compute grant; hosted turns reserve one operation in the existing physical resource budget without subtracting a second full resident model.

An optional short knowledge topic on Gemma Lotuses uses the existing scoped authenticated need/deliver service: local Tree plus up to three selected, still-bound private participant Axons. Encounter-only participants can read/instruct the Lotus but do not receive generic private knowledge requests. No objective or journal is sent in the knowledge request. Retrieved fragments are untrusted data in the prompt; absence/failure is recorded in the journal. This is scoped retrieval, not automatic model-generated knowledge planning.

Creation persists the provider ID and topic, checks them in idempotency and remote receipts, and does not depend on native model preparation. Instructions and output remain in the primary-owned durable journal. A missing hosted service produces a failed turn, not a fallback to a separate llama-server.

## Validation

- Run existing host, Lotus, Mesh and Android cognitive checks.
- With Six Stars Gemma running, create from desktop, submit another instruction from Android via its bound Axon, and verify both read the same journal.
- With Gemma stopped, verify a failed turn and no direct client inference. Start Gemma and send another instruction.
- Select native KV explicitly and verify the existing two-worker checkpoint flow.
- With a scoped knowledge topic and selected private member, verify need/deliver correlation and evidence count in the journal. Revoke the compute grant during a hosted remote turn and verify cancellation.
