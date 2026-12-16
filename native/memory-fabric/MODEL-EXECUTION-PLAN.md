# Roots unified model execution plan (v1)

The public contract is a trusted local model request, not a model-specific launch
script. The host calls ModelOptimizationApi.PrepareAsync(ModelPlanRequest),
then uses PreparedModelPlan.CreateStartInfo(prompt, tokens). The same operation
is available as scripts/roots-model.py prepare/run and --model-plan CONFIG in
Wds.Roots.Host. The existing package-only ModelOptimizationRequest overload
remains compatible.

## Mechanisms and boundaries

    immutable model source (GGUF / RCT / storage array)
                  |
    inventory -> candidate placement -> range plan
                  |
    storage layout / codec / transfer endpoint
                  |
    verified range publication -> dependency-aware execution
                  |
    qualified runtime receipt -> reusable model.plan.json

Separate the independent axes:

* Storage: original file, striped RootsMap, physically compact packed RootsMap.
  The existing array writer accepts logical range sources, including fabric
  allocations and authorized peer leases. Directory/weight pairs are local
  policy; an existing matching map is preferred. Never infer peer pointers
  from remote input.
* Device: inventory physical GPU UUIDs and capacity; expose exactly one
  selected GPU to the CUDA runtime as CUDA0. Explicit UUID overrides automatic
  greatest-free-memory selection. Current stock layer placement is a capacity
  estimate followed by actual qualification, not a promise of placement.
* Representation: stock GGUF is exact by default. Explicit RCT conversion
  selects observed FFN projection candidates, calibrates RWM1 archives,
  checks held-out teacher-forced top-1/KL/NLL, and retains all other weights.
  This is approximate compression; it cannot claim original-model bit parity.
  Lossless RCP1/RQK1 are separate transport codecs and are not forced on
  densely quantized weights without measured benefit.
* Execution: stock CUDA, native RCT, packed authenticated RCT, and experimental
  dependency-gated CUDA first-prompt RCT. The scheduler sees actual tensor
  consumers, including split inputs and views. Only a verified and acquired
  range can admit a consumer. The ordinary decoder continues on the same KV
  and recurrent-state context; no custom transformer math is substituted.
* Admission: source and engine hashes, model geometry, selected physical GPU,
  driver/engine/planner identity, workload and policy bind a cached plan.
  Candidates must pass actual runtime qualification. A 5% improvement margin
  prevents automatically switching for tiny timing differences. An unsuccessful
  candidate is recorded, not silently selected.

## Short CLI (Windows)

Use the repository's roots.cmd (or add its directory to PATH). The verbs
are adapters to the same model planner, not model-specific launchers.

    roots treemap MODEL.gguf
    roots compile MODEL.gguf --cache CACHE
    roots optimize MODEL.gguf --cache CACHE
    roots run --plan CACHE/.../model.plan.json

Treemap prefers an existing MODEL.gguf.tuned.rootsmap that passes geometry
and deterministic sample checks. If absent, it discovers another matching
map or creates an array with the native writer. Explicit --map overrides
discovery. Explicit --cache-channel DIRECTORY WEIGHT pairs configure new
arrays; compile also uses them for packed placement when the volume roots
match the source array. Existing arrays are not rewritten by treemap.

Compile selects RCT conversion, which attempts compact/packed placement
after conversion and quality admission. The existing mapped RCT route
remains a fallback if packing or streaming fails. Optimize defaults to
preserving the GGUF representation. Neither verb bypasses native admission.
Set ROOTS_MODEL_CACHE to configure a shared default cache location.
Treemap is independent of RCT's quantization and GPU admission limitations.

## Preparation and replay

From the pinned native build, build roots-llama, roots-rct and rct-whole-probe.
The script needs Python 3.10+, Windows CUDA and the local native executables.

    python scripts/roots-model.py self-test
    python scripts/roots-model.py prepare --model MODEL.gguf --cache CACHE --format auto
    python scripts/roots-model.py prepare --model MODEL.gguf --cache CACHE --format rct
    python scripts/roots-model.py run --plan CACHE/.../model.plan.json --prompt "..."

The receipt is a single machine-readable line: roots_model_plan={...}.
Prepare returns an existing valid plan for the same identity, without
reencoding. Replay checks the bound runtime and hardware. Stock replay checks
source metadata and existing profile validation; --verify-source rehashes the
original. The RCT package is independently verified by the native loader and
does not require the original GGUF at replay. Calibration and candidate
artifacts remain local for inspection; disk space must accommodate them.

Conversion v1 is deliberately bounded: single-file eager non-MoE GGUF,
Q6_K/Q8_0/F16/F32/BF16 ordinary two-dimensional FFN projections, current 64 GiB
logical package limit, and either full or partial CUDA residency. Partial
residency selects compressed projections only from the CUDA layer suffix;
ordinary overflow layers remain in system RAM and execute on the CPU.
The selected layer count is persisted. It is an admission estimate, not
a guarantee that all runtime allocations fit. Dynamic per-token DMA paging
is not yet combined with the RCT dispatch hook. The existing Gemma4 pager
uses that same hook and cannot be enabled alongside RCT by setting a flag. Archive selection
defaults to a maximum of 20 matrices; one smaller subset can be qualified if
the first fails quality. A failed conversion publishes no model plan. The source tuned RootsMap
can still be discovered independently through treemap. Other
quant types/architectures require a new encoder/runtime capability before
automatic conversion. The chosen native package can still have stock tensors.

## Hybrid CPU/CUDA compile pipeline

    roots compile MODEL.gguf --encoder cuda --cpu-share 10 --tile-verify gpu --workers 2

The CUDA encoder is opt-in until measured qualification. Each matrix worker
reads/dequantizes at most one next tile while processing the current tile.
Base dictionary assignment and scale fitting are independent across blocks:
the GPU receives a prefix, while a CPU worker processes a disjoint suffix
(default 10%, configurable 0..50). The original CPU algorithm samples up to
16 GPU blocks; a mismatch or CUDA assignment error falls back to the original
whole-tile CPU assignment. Training, residual selection, packing and row
feedback remain CPU operations. Calibration scoring uses the existing native
compressed matrix assembly execution and independent dense CUDA reference.

The encoder reuses a bounded pinned/device DMA arena (40 MiB maximum each per
matrix process for base assignment). Its upload/compute dependency uses the
memory fabric cuda_destination event contract. Numerical GPU tile verification
executes all rows and checks finite outputs, while an independent CPU worker
evaluates up to 16 sampled packed rows. This is not exhaustive numerical
parity. Full structural checks, SHA-256 archive/block integrity, and the
original teacher-forced and free-running model quality gates remain in force.
Only an actual completed audit counts toward coverage. Timing and CPU fallback
counts are printed in the per-matrix logs. CPU workers are joined before
their input or output storage is reused.

This local pipeline is compatible with the Roots memory fabric range contract;
it does not currently dispatch compilation to remote mesh peers or read tiles
directly from a peer lease. The immutable local GGUF snapshot is still the
encoder source. The CPU share is a configurable starting policy, not a measured
optimal ratio. Run rct-whole-probe encoder-check under ROOTS_RCT_ENCODER=cuda
before larger compilations. CPU and CUDA modes retain the same RWM1 wire format.

## CUDA streaming qualification

The direct packed RCT loader may allocate all weights but defer ordinary
payloads. Its authenticated IO worker reads in layer rank order and publishes
groups only after host writes or CUDA transfers have retired. The GGML
scheduler waits before split input copies, and bounds graph windows to
available dependencies. The first prompt runs through the ordinary actual
llama graph and its existing RCT dispatch. All native archive programs are
prepared before the graph starts. Full integrity verification completes
before any generated token is exposed. Later independent requests use
the usual resident decoder.

    python scripts/roots-model.py qualify-stream --engine ROOTS_RCT.exe \
        --package COMPACT_PACKAGE --map PACKED_ROOTSMAP

The ABBA comparison requires exact generated-token hashes, complete native
integrity, and retired CUDA compute before later weight publication in both
streaming processes. No overlap is not a passing streaming candidate.
Allocation-only startup is reported separately from full model-ready time.
This is a real decoder path but is not yet a hardware-qualified route.

## Remaining integration

The existing Vulkan Mistral3 early graph and its 39-layer reuse are separately
qualified; EarlyLlamaGraphApi provides that explicit runtime adapter. Automatic
cross-backend CUDA/Vulkan selection, multi-GPU layer partitioning, arbitrary
network-backed model planning, per-tensor lossless codec selection, online
dynamic rank feedback, and additional RCT encoder types are not yet provided
by v1. The common plan and publication contracts are the extension point.
Never assume a prior model-specific qualification transfers to a different
architecture or quantization.
