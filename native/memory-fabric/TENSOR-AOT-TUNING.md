# Adaptive tensor qualification: wide auto, AOT, fused DAG and profiles

## Wide tile auto selection
AUTO on SM70+ selects 16-token tiles for M=16..32, 8-token tiles for
M>=8 otherwise, subject to per-launch budget. Older devices keep 4.
The wide-auto heuristic is an initial RTX 5080 measurement-derived
policy, not universal optimality. Set wide_auto=false for A/B baseline;
explicit projection policies override. Grouped projection/residual
kernels stay enabled for small M; for M>=8 wide AUTO uses tiled
projections rather than untiled grouped/residual kernels.

## AOT
Build target roots-tensor-aot (requires CUDA toolkit ptxas and Python).
ROOTS_TENSOR_AOT_ARCH defaults to sm_120; configure another exact
architecture if needed. The C++ emitter uses the same trusted PTX
generators as execution, including ten packed formats, specialized GEMV,
tiled/WMMA, parallel rows, common grouped/residual and fixed pointwise
epilogues. Python invokes ptxas -O3 and publishes individual CUBINs.
Set ROOTS_TENSOR_AOT_DIR to the build's tensor-aot directory before
starting the executable. Runtime compares exact source bytes and SM
before loading a matching ELF image. Unknown dynamic specializations
fall back to PTX; no externally supplied arbitrary code. Treat this
directory as trusted executable code, not a download/cache for peers.
Do not rebuild it concurrently with consumers. aot_loads/ptx_loads/
aot_misses count new modules loaded per submission; warm reuse is not
a new load. The sidecar format is not a signed image catalog.

## Fused CUDA DAG
Set graph=true, fuse_graph=true to permit the existing grouped
projection/SwiGLU/residual kernels in the graph. Contiguous fused
passes union all external dependencies and map every original member
to the fused completion node. Independent scratch reductions still
serialize. Graph cache includes fusion policy, selected kernels and
pairing. graph_waves/graph_max_width describe the original pass DAG;
graph_fused_groups and launches report the actual grouping.
With graph=true,fuse_graph=false, the old independent graph remains.
No claim of physical concurrent execution or performance improvement.

## Persistent subgraph autotuning
roots-gguf-ffn-check fixture.rffn --profile DIRECTORY
loads a qualified data-only choice or measures candidates if absent.
--tune DIRECTORY forces remeasurement. Default without profile compares
ordinary, concurrent and fused AUTO. The runner compares every reference
tensor in each trial, measures median of three post-warmup wall times,
and writes only after every candidate passes. Full-precision tile and
graph policies only. No arbitrary stateful graph replay or reduced
precision promotion. Single writer per directory, one bounded record
per shape/device/revision, local trusted directory. Key includes GPU
UUID, driver/toolkit, AOT mode, compile-time source digest, logical
tensor extents and operation fields. No live GPU pointers in profiles.
Cached choices are revalidated against the current fixture. Generic
callers may use tuning_key, tuning_profiles and profile_options after
performing their own safe independent qualification. This is not
automatic tuning of live llama.cpp inference or KV-cache updates.

## Tests
Rebuild existing tensor targets plus roots-tensor-profile-check and
roots-gguf-ffn-check. Run CTest regex memory-fabric-tensor-. Build AOT
separately and rerun with ROOTS_TENSOR_AOT_DIR set. Check first-call
module counters and warm median wall times; no speedups assumed.

The concurrent compact/paired Q6 grouped decoders are retained; same-Q6
variants are included in AOT generation. Qualification poisons every
writable FFN tensor before each trial, outside timed execution.
