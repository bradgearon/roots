# Roots Knowledge Fabric, first native increment

A separately buildable C++20 reference runtime on the GPU transfer compression
branch, without modifying the pinned llama engine, RFA parser or DMA providers.
The separate compressed-tensor-executable branch has newer model-quality work
and must be merged/requalified independently before live integration.

## Binary knowledge references (RKI1)

A 40-byte header (magic RKI1, little-endian uint32 record count, 32-byte
tokenizer identity digest) precedes sorted 24-byte records: uint32 nonzero ID,
uint32 token count, uint64 token offset, uint64 signature. External immutable
token storage contains little-endian uint32 token IDs. The loader checks the
expected tokenizer digest, file geometry, limits and ordering. Exact lookup
seeks only the requested extent; a bounded Hamming signature scan offers
candidate IDs. A signature is not a trained semantic embedding. One million
records use 24,000,040 index bytes, not including storage, memory allocation or
a richer ANN index. No model weights are replaced by this scheme.

A future RootsMap wrapper should bind model, index, tokenizer and token-store
content hashes, provenance, visibility and revisions. The current stream
reader assumes a trusted immutable file, and validates structural extents and
token ranges, not authenticity. No GGUF rewriting, importer, network source
or semantic encoder is included yet.

## Query interrupts

The separate trusted control channel supports QUERY LOCAL/MESH/INTERNET/SQL
followed by a decimal descriptor ID. It does not execute instructions found in
retrieved text. The owner grants sources and bounded requests, outstanding
tickets and result tokens. A scheduler claims work, overlaps independent work,
polls and receives typed evidence or failure. Late canceled results are dropped
and in-flight reservations are not freed until provider retirement. Only the
local token resolver is implemented; mesh/internet/SQL require explicit adapter
registration, scoped authorization, parameter binding, timeout/cancel fences
and verified provenance. The broker is single-owner-thread; marshal completion
events to it. A caller must enforce per-ID ACLs, deduplication, deadlines,
provider buffer limits and request-specific privacy; a source grant alone is
not an authorization to retrieve every record. Retrieved tokens are untrusted
evidence and must be placed in a data/tool-result channel, not executable control.

## Compressed inference state and execution planning

The state page manager reuses the existing RCP1 CPU oracle with raw fallback.
It stores exact opaque uint32 words, including arbitrary float bit patterns,
and shares immutable complete pages between branches; partial tails copy on
write. The engine must supply an identity over its exact model and compatible
state format and serialize all required state. This is an in-process reference,
not a live llama KV cache, persistent checkpoint, RAX attention kernel or
measured KV compression ratio. Reported payload excludes page/object allocation,
temporary encoding, reference counts and metadata. Lossless pages may not
compress on high-entropy real KV.

The route planner requires a backend-advertised qualified operation, peak bytes,
error bound and measured/estimated cost. The check calls existing RAC1 packed
dot directly. Unqualified RAX1/RCP1/attention routes are rejected; no direct
attention support is inferred from a codec name. Subsequent integration should
reuse the actual RAX compiled program, RVQ residual kernels and peer-DMA
registration/completion DAG, with independent quality and budget acceptance.

## Targeted qualification

    cmake -S native/knowledge-fabric -B build/knowledge-fabric -DCMAKE_BUILD_TYPE=Release
    cmake --build build/knowledge-fabric --config Release --parallel 4
    ctest --test-dir build/knowledge-fabric -C Release --output-on-failure

Checks: compact directory serialization, range-only token resolution, invalid
IDs/geometry/tokenizer/vocabulary, bounded asynchronous ticket lifecycle,
cancellation and late completion, source denial and mismatch, exact compressed
state restore and COW fork, qualified packed arithmetic parity and unsupported
operation rejection. No model download, CUDA build, external network request or
live model execution is needed for this first check.

## Integration sequence

1. Model package manifest with verified sidecar digests, an offline tokenizer
   importer and the existing RootsMap object ID namespace.
2. Explicit structured query emission in roots-llama, owner-side broker/lotus
   integration, and read-only local/SQL/Axon/web adapters with scoped ACLs.
   Use normal prefill for retrieved evidence at a safe token boundary.
3. Engine-specific state serialization, RCP1 cold-page qualification and
   compressed KV attention against RAC/RAX/RVQ only where parity and latency
   are acceptable. Include sampler, position and recurrent state; branch
   rollback must discard speculative suffix state and incompatible evidence.
4. Integrate registered DMA endpoints and dependency fences; benchmark real
   Spark/DeepSeek state, query stalls, quality, peak resident/scratch bytes and
   decode TPS against unchanged baseline. No claimed speedup before this gate.
