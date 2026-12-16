# Model-specific startup profile search

The Devstral profile is a frozen, hardware-specific baseline, not a
universal default. The new paired tuner reuses the existing smoke and
DeepSeek CPU-chain qualification harnesses. No native engine code is
changed and no DeepSeek architecture work is superseded.

    python .\tests\tune-roots-startup-profile.py --kind devstral --engine $engine --model $model --map $tunedMap --stage storage

For DeepSeek-R1-Distill-Qwen-32B Q4_K_M, use its original GGUF and its
own tuned map, not Devstral's map:

    python .\tests\tune-roots-startup-profile.py --kind deepseek --engine $engine --model $deepseek --map $deepseekMap --stage storage

DeepSeek seed: 36 GPU layers, 29 CPU prefix layers, 8192 context,
16 x 64 MiB staging, four copy workers, 12 independent early CPU threads.
Devstral seed: 31 GPU layers, 2048 context, 32 x 64 MiB staging, four
copy workers, 24 reserved slots, four-rank lookahead. Both retain
20/24 ordinary CPU threads and 256/128 batch/ubatch.

Use --plan-only to inspect initial candidates without launching.
Stages: storage (depth/chunk/budget with reserve adjusted to preserve
host capacity), host-copy, early-cpu, reservation (Devstral only), all.
Defaults: three alternating A/B pairs per challenger, > half wins,
at least 1% median relative cost reduction, and three fresh confirmation
runs. --goal early|http|decode|total chooses a single objective; defaults
to private early token for Devstral, ordinary HTTP first token for
DeepSeek. Decode compares reciprocal tokens/second (time per token).
All trials must pass the native harness, exact greedy token IDs and
actual placement/byte/prefix identity. Failed candidates never win.
DeepSeek uses the existing CPU-chain-reuse stage and does not claim
private early delivery or the complete GPU chain.

Each new candidate is compared against the current incumbent; this is
a bounded coordinate search, not a global optimizer. Storage variance,
OS caches, background workloads and a single short prompt limit
generalization. Keep the GPU otherwise idle. Results are written to
search.json and recommended-profile.json, with replay argv and scope
(file paths, sizes, modification times). Scope is a convenience check,
not a cryptographic content identity. Use --seed-profile to continue
another stage with a previous recommendation. Never automatically
replace the tracked qualified profile or launcher defaults; verify
representative requests and hardware before promotion. The final
confirmation verifies exactness, not an independent paired speedup.
