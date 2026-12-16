# RAX model connectors

All resident requests retain the same roots-rax-host / RaxDecoder API. The
connector selects topology, weight bindings and numerical qualification.
It does not implement another tokenizer, HTTP API, CUDA JIT, or scheduler.

| Connector | Source | Responsibility |
| --- | --- | --- |
| Model dispatcher | ../model-adapter.h, ../../roots-llama/model-topology.h | GGUF metadata -> dense, routed resident, or qualified paged routed |
| Dense / RCT weights | dense-worker-connector.h | projection catalog, immutable RAM backing, next-use VMM page pool, DMA, graph-hook composition |
| Routed experts | routed-expert-connector.h | qualified gate/up tensor naming, dimensions, quantization and top-k contract |
| Fixed resident projection owner | ../dense-model-owner.h | ordinary dense or routed GGML graph and shared RAX projection interface |

Shared runtime implementations:
- ../../roots-llama/live-paged-weights.h: actual dense weight pool and DMA scheduler.
- ../live-moe-workers.h and ../live-moe-mapped.h: routed expert backing and sparse demand/promotion policy.
- ../../computational-tensor/rax-live.h and ../rax-runtime.h: prepared projection, admitted native execution, persistent JIT executable cache.
- ../model-runtime-api.h: same resident API, request owner, placement admission and fallback.
- ../../computational-tensor/rct-worker-runtime.h: archive-backed owner wrapper around the same dense connector.

For supported dense GGUF with gpu@auto+elastic+workers, auto placement first
establishes a fixed CPU/GPU reference. If spilling, it tries model-wide
logical CUDA placement using the same dense pager as RCT. Only independently
token-parity-qualified execution that wins the measured decode trial is kept.
GPU layers are logical execution placement; worker_resident_bytes is physical
paged residency, and worker_budget_bytes is the live elastic cap. A dense
page is not an MoE expert and cannot be skipped merely because it is absent
from VRAM. Other routed models remain on their verified fixed connector until
their expert geometry and execution contract are qualified.

Controls: ROOTS_RAX_DENSE_WORKERS=auto (default), 0 (fixed reference),
or force (diagnostic; still requires token parity). Staged DMA is default;
ROOTS_RAX_DENSE_MAPPED_DIRECT=1 tests mapped-host direct projections.
The fixed resident RAX backend prefers prepared-input reuse and qualified
native pairs; set ROOTS_RAX_FIXED_NATIVE_PAIRS=0 and
ROOTS_RAX_FIXED_PREPARED_REUSE=0 to isolate the original projection path.
A group that fails qualification is retired before trying individual reuse.
The executable JIT cache is separate from activation memoization; new token
activations do not reuse unrelated prior output values.

Auto admission currently includes cold placement and short decode trials on
each startup; it is not a persistent hardware placement profile. Full
Windows/CUDA and held-out model qualification must establish speed and parity.
