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

## Dense residency and sparse temporal execution

Gemma's routed connector publishes valid RAM/VRAM expert addresses before
each token, computes only the eight selected experts out of 128 and
promotes observed demand asynchronously. It does not cycle its entire
expert inventory through VRAM every token.

Dense GGUF has no trained expert router. Automatic placement therefore
queries CUDA geometry, CUDA/WDDM free memory and the exact requested context.
The pinned llama.cpp no-allocation simulator accounts for model, KV, and
graph allocations before a single physical model load. A conservative driver
margin is reserved. A measured emergency fallback is permitted once if
available memory changes after planning. Auto mode keeps a stable GPU suffix
and CPU spill rather than trial-loading an oversized full-model pager.
Explicit ROOTS_RAX_DENSE_WORKERS=force retains the experimental worker
connector; ROOTS_RAX_DENSE_MAPPED_DIRECT=1 selects mapped-host projections
in that experiment. No claim of sparse expert execution is made for dense.

The shared Q6_K sparse temporal candidate uses an eight-byte exact dictionary
entry per row/quant block/ordered partial. It retains two signed integer dots,
two immutable subscales and the original weight scale. The GPU compares
packed Q8 activation codes against the previous input:
- unchanged words reuse the integer contribution;
- representable signed-byte differences update the dot exactly;
- wide differences recompute the affected two-word dot;
- exceptional activation blocks execute the original projection arithmetic.

The canonical activation scales and FMA/reduction order are retained even
when integer codes are unchanged. This is incremental sparse arithmetic,
not dropping nonzero weights or pruning learned neurons. The default cache
budget is 32 MiB, capped at 64 MiB inside the preflight reserve; only selected
audited Q6_K matrices are eligible. ROOTS_RAX_SPARSE_CACHE_MIB=0 disables the
candidate. The runtime admits it only if full-logit equality to the ordinary
native projection path, greedy stock parity, actual reuse, and throughput
qualification hold. It composes with the existing exact whole-activation
memo. No standalone model comparison script is required.

The CUDA executable cache, exact activation memo, and sparse integer dot
dictionary are distinct. Full-model cross-projection weight dictionary
compression and unsupported quant formats remain separate work. The
portable sparse-packed-delta test checks the complete canonical signed-byte
input domain; Windows CUDA kernel qualification still must be run locally.
