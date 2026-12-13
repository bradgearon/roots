# Qualified Devstral cold-start profile and native engine boundary

Profile: `profiles/devstral-24b-q6k-5080.json`. Pinned llama.cpp b11960,
Windows Vulkan, RTX 5080, Devstral Small 2 24B Q6_K, tuned RootsMap
from the unchanged original GGUF. It is opt-in and not an automatic
default for other models or hardware.

## Reproduce the winning baseline

    python .\tests\devstral-striped-smoke.py --profile devstral-24b-q6k-5080 --engine $engine --model $model --map $tunedMap

The profile supplies all benchmark arguments, including the fast Mistral3
reservation, early prompt and KV path, timing instrumentation and 96-token
limit. Explicit scalar flags may override defaults; changing arguments or
the model/device requires requalification. Run multiple times to establish
variance. The smoke test uses a known greedy prompt; its private early
token event is not normal HTTP delivery.

Measured in ingress-tail report roots-devstral-startup-pair-8e8ythgq,
deferred-tail control, all 3 pairs qualified:
* Best launch to private token 2167.921 ms; best HTTP first token 2394.721 ms.
* Peak mixed storage 11.42774 GB/s; peak decode 8.74892 t/s (different run).
* Median private token 2175.439 ms; median HTTP 2421.532 ms.
* 39 transformer prefix layers (29 GPU), zero activation readback or
  materialization; one model pass, 14,228,353,024 GPU and 5,109,760,000 CPU
  bulk bytes. Exact greedy output qualification, not full byte readback.

32 x 64 MiB staging, 2048 MiB budget, four CPU copy workers, 24 soft
GPU reserved slots with four-rank lookahead, adaptive scheduler and
layer-fine load order. The ring-tail alternative qualified but lost a
median 8.411 ms in paired startup latency, so leave it off in this
baseline. No ordinary host staging, direct host ingress, or locality
window. The previously measured 90 ms synchronous tail upload was
removed. Staging is system RAM followed by Vulkan copies, not verified
physical peer DMA.

## General-purpose resident llama-server

    $env:ROOTS_RESIDENT_API_KEY = '<private key>'
    .\scripts\Start-VulkanResidentModel.ps1 -Profile devstral-24b-q6k-5080 -Engine $engine -Model $model -Map $tunedMap

The launcher uses the same storage and placement settings, preserves
the actual model in one process and restores caller environment when
it exits. It binds loopback with authentication. Unlike the benchmark,
arbitrary HTTP requests have no predeclared prompt, so request-specific
early inference and private delivery are deliberately disabled. The
resident profile's startup performance is not yet qualified. The
existing legacy launcher behavior is unchanged without -Profile.
Do not force 31 layers on a smaller GPU; use the legacy configuration
or retune for actual available VRAM.

## Ownership / upstream boundary

* llama.cpp (src model loader, model/context and architecture adapters):
  tensor identity and placement, known prompt, prefix semantics, KV
  install and live request matching. Preserve stock behavior when
  disabled or ineligible.
* GGML Vulkan backend (wds-vulkan-bar-backend.inc, GPU ABI and patch):
  device allocations, bounded ring ownership, compute visibility,
  queue submission and retirement. Do not leak native addresses or
  Vulkan synchronization objects into model-specific policy.
* Roots memory fabric (native/memory-fabric): RootsMap logical-to-shard
  translation, overlapped reads, staging slots, rank-aware admission,
  publication gates and general budgeted residency. No dependency on
  llama architecture or tokenization.
* Profile/launcher: model/hardware selection, operational budgets and
  qualification evidence. Not a hard-coded upstream llama default.
  The profile currently maps to existing native environment and CLI
  options; no new llama.cpp command-line parser or upstream PR.

## Next phase: cache contents, not just allocations

Keep the cold baseline frozen. Reuse real resident models first, then
extend the independent memory fabric with versioned immutable weight
region leases. Prefer RAM retention of startup-critical CPU prefix
weights, followed by budgeted GPU retention/promotion. Dense weights
are touched every token; model request frequency, startup rank and
reload cost are more useful than intra-model access counts alone.
Validate model/shard version and exact range geometry; wait for readers
and GPU retirements before eviction. Allocation reuse is not weight
reuse. Existing process-local metadata and vocabulary caches do not
survive a process restart. A persistent profile can store identities,
offsets and ranks but never live pointers. Selective weight caching
and cross-process metadata serialization remain future work.
