# Poetic Lotus: CUDA-first paired K/V paging (v4)

CUDA is the default execution device for new Poetic Lotus providers. CPU
execution is an explicit fallback, not an automatic downgrade. Older
CPU-only V-page preferences are migrated when read; saving an explicit CPU
choice in the new UI preserves it. The prior exact and CPU V-only modes
remain available. Both peers must update to the v4 protocol.

## Native state and importance

The owner runs a pinned b11960 CUDA engine with F16 K/V and nontransposed V
layout (Flash Attention enabled). At slot save, every full-attention layer
exports paired pages of 16 original token positions. Each page consists of
the original row-major K bytes followed by the original row-major V bytes,
including all KV heads. The final page can contain fewer than 16 tokens.
The metadata core contains structural state, token positions, layer/page
descriptors and two FP16 vectors per key page: exact componentwise minima
and maxima. The full numerical keys are no longer part of the transported
core in this mode. For a full page the extrema require 1/8 of its key bytes.

The receiver reconstructs the metadata core with existing lossless Axon
delta transport and verifies the SHA-256 page inventory. It restores the
native slot's logical metadata and last K/V page per layer. Earlier pages
are represented by a physical cell mapping and their compact extrema.
Their actual tensors are requested only when needed.

The CUDA graph adapter calculates query-dependent extrema scores using
live query vectors and the causal mask. A host-side top-page selection
preserves the first eligible imported page, reserves capacity for the
resident last page and includes newly generated tokens. A zero page
budget means full attention. With grouped-query attention, each head
selects its own candidates; the union determines network requests.

The CUDA backend uses compact candidate indices and a resident device
page pointer table. Dot products, stable softmax and value reductions
operate on actual selected page memory and the local new-token cache.
They do not reconstruct dense temporary K/V tensors. The ordinary llama
context still reserves its conventional K/V allocation for local writes;
this implementation does not claim elimination of that reservation.

The process-local CUDA pool is bounded at 256 MiB. It reuses allocations,
evicts the least recently used pages not required by the current launch,
and can rehydrate them from verified local files without network traffic.
Page selection and attention math run on CUDA; page fault orchestration
and selection-list construction are host operations. The first implementation
uses explicit synchronization for faults and buffer lifetime, not a fused
Tensor Core FlashAttention kernel. No latency or throughput claim precedes
hardware qualification.

## Predictive hydration and shared reuse

The predictor tracks recent page selection frequency and current query
scores. It issues lower-priority speculative requests independently of
the demand path. The receiver services demand first, limits prefetch to
64 pages per revision, and never permits a prediction to change current
attention. Recent hit feedback adjusts the speculative cadence. Honey
records uploads, device hits, evictions, allocated page bytes, predictions,
prediction hits, transfer bytes and locally reused bytes.

The local verified page cache can also be reused by later authorized
Lotus runs. Both peers must explicitly opt in to retention and re-arm the
run. Retained entries are scoped by model/engine/state profile and bound
peer identity; hash and length are verified before each reuse. Storage is
bounded at 512 MiB and 16,384 files. Entries are eligible for reuse for
24 hours; expired files are swept when opening the retention store.
Disable retention to stop using it; to remove stored bytes immediately,
stop the Roots host and delete the retained-pages directory under the
local Poetic Lotus directory. This is cross-run host-side byte reuse,
not a concurrent shared CUDA allocation: the current dedicated model
process and single active Poetic lease are intentionally preserved.

## Use on Windows

On both devices update feature/lotus-cognitive-state, then build:

    build-poetic-quest.cmd

This uses the installed NVIDIA CUDA toolkit by default. Copy the same
complete engine directory to the second machine. Rebuild/restart Roots,
then launch launch-lotus.cmd --poetic. Choose the matching patched
llama-server.exe and GGUF. CUDA and paired demand paging are enabled by
default with a 16-page attention budget. CPU fallback is available by
unchecking GPU; the CPU-only engine build uses build-poetic-quest.cmd -Cpu.

Use a plain full-attention Llama, Qwen2 or Qwen3 model with a single CUDA
device and enough VRAM for its full offload, ordinary context allocation,
and page pool. Unsupported architectures, cache layouts, and unavailable
CUDA execution fail closed. Model and policy fingerprints must match.
For a controlled quality comparison use page budget 0 and optional
context budget 100%, then repeat with 4, 8 or 16 pages and a sufficiently
long prompt. Enable retention on both devices only when the scope is
appropriate, and repeat an authorized run to measure cross-run reuse.

## Qualification

The managed checks exercise page inventory, byte corruption, revision
binding, cache expiry and peer/profile isolation. CPU CI builds the same
patched native source and exercises actual restore and continuation.
The CUDA CI job compiles the real patched backend; a hardware-gated smoke
test compares exact CUDA continuation against the owner's baseline and
checks selective page requests and actual device uploads. A hosted CI
runner without a GPU can only establish compilation, not runtime behavior.

To run the native CUDA smoke on a CUDA-enabled Linux/WSL system with
curl, jq and the pinned tiny Llama GGUF:

    bash tests/native/poetic-value-pages-smoke.sh /path/to/llama-server /path/to/stories260K.gguf --gpu

GPU results must establish real numerical equivalence (full attention),
coherent selective output, native page faults, measured bandwidth, and
observed pool behavior. Physical network latency, Windows CUDA 13.x,
Blackwell performance, VRAM savings from removal of the ordinary cache
reservation, and simultaneous multi-agent process/VRAM sharing require
further qualification. No fallback to CPU may be labeled GPU success.
