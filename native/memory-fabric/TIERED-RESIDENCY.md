# Tiered immutable region residency

This is the first reusable Roots Memory working-set component, independent
of llama.cpp, GGML and any particular accelerator SDK. Existing qualified
cold-loading profiles and native engine patches are unchanged.

* Register an immutable source version and bounded byte regions.
* Retain independent RAM and device copies under separate budgets.
* On a device miss, promote the existing RAM bytes, or fetch the missing
  RAM region from its source first. Do not reload storage on a RAM hit.
* Demand hits refresh LRU order; speculative requests cannot evict demand
  residents. Rank and demand count break eviction ties.
* Discard clean device copies without GPU readback. Trim RAM and device
  tiers independently. Explicit source invalidation removes both tiers.
* A trusted source loader and optional native promoter operate through
  fabric ownership. Native transfers must finish and establish visibility
  before returning; failures must drain before memory can be released.
  The generic default uses fabric::transfer, which may stage through CPU
  memory. provider_copy is not a physical DMA qualification.

The owner queue serializes transfer and scoped use; it prevents eviction
during a consumer callback, but does NOT overlap compute and transfer yet.
Region IDs are process-local catalog keys. Source versions must be
immutable; the caller must invalidate before changing backing files.
ROOTS_STRIPE_1 is a trusted local format with geometry and length checks,
not an authenticated content hash. A persistent cache identity and file
guard are still required for production reuse across model changes.

RootsMap loaders are provided in tiered-rootsmap.h, including the Windows
queued reader. Generic use needs only tiered-residency.h. The device
provider may be Vulkan, CUDA, or another implementation of the fabric
contract. Real non-host-visible Vulkan promotion requires a backend
transfer-queue adapter: the current unmapped Vulkan allocation cannot use
ordinary host writes. Do not use raw GPU pointers or reinterpret addresses.

Build the independent deterministic contract:

    cmake -S native/memory-fabric -B build/memory-fabric
    cmake --build build/memory-fabric --config Release --target roots-tiered-residency-check
    ctest --test-dir build/memory-fabric -C Release -R memory-fabric-tiered-residency --output-on-failure

The test uses a simulated device allocation and an injected partial
transfer failure. It covers hot hits, bounded RAM/device use, speculative
admission, clean eviction, RAM repromotion, failed publication, trim and
version invalidation. It does not benchmark physical VRAM, DMA or llama.

Next: use a dedicated backend transfer queue with independent copy/compute
submission, event-backed read leases and completion-gated eviction; connect
the same policy to GGML's existing immutable retained-weight execution
slots rather than migrating all dense weights per token. Measure RAM-to-GPU
bytes, cache hit rates, exposed wait, actual decode throughput and token
parity. Keep the fully resident model as the control. A small stock llama
callback wrapper and high-performance generic batch loading extension are
separate follow-on integrations.

## Multi-input graph residency and real GGUF execution

`use_many` preflights a unique input set against the selected tier budget,
protects acquired copies during later promotions and invokes a scoped consumer
only after all inputs are visible. Failed acquisition may leave valid cache
copies but never calls the consumer. The owner queue still serializes work.

Run `roots-gguf-ffn-check layer.rffn --tiered` using the independent GGUF
fixture exporter. It reads exact packed input ranges into bounded pinned RAM,
promotes via native CUDA, executes the FFN, repeats against hot device copies,
then trims device memory and executes again from retained RAM. All stages
are checked against the same oracle. Source/promotion counters are cumulative;
execution payload counters exclude ingress and validation transfers. Scratch
and graph executors are scoped per phase, with budget headroom included.
The fixture file must remain immutable throughout. No launch cap is raised.
This is a standalone integration proof, not a live llama.cpp backend hook.
Next connect the RootsMap loader, GGML bridge and existing llama readiness
ledger, with event-backed prefetch and eviction leases.

## Full-sized paired Q6 projection and residency timing

The explicit paired Q6 route now partitions single-token grouped projections
into contiguous output-row slices, each bounded by the existing launch MAC
budget and grid limit. Both packed matrices and both output pointers advance
by the slice's row offset. Multi-token grouping retains its previous policy.
The real FFN fixture runner additionally checks paired ordinary and fused
CUDA graph execution when both gate/up weights are Q6_K and one output row
fits the budget. It checks the actual grouped chunk count and all numerical
outputs. No tuning-profile schema or default strategy is changed.

The tiered report now separates acquisition wall time, native promotion time,
per-phase transferred bytes and total phase wall time. The latter includes
all benchmark trials and validation, not just one inference. The owner queue
remains serialized; these measurements do not demonstrate copy/compute overlap.

## Shared cache switching benchmark

Run `roots-gguf-ffn-check A.rffn --switch B.rffn` with two distinct fixtures
of identical geometry, formats, token count and epsilon (e.g. adjacent
Devstral layers). Each has its own source identity and numerical oracle.
The RAM budget holds both inputs while the device weight budget fits exactly
one; separate scratch headroom does not participate in weight admission.
Sequence: A cold/hot, B cold/hot, A return, B return. No explicit device trim
occurs. Both return phases must promote from retained RAM without reading
source bytes; all intermediate values are independently checked. Executors
and graphs are still scoped per phase. This qualifies source switching,
not full-model sessions, live token generation or copy/compute overlap.

## Heterogeneous fixture switching

The same `--switch` command now accepts independently shaped fixtures,
including different supported quantization formats, token counts and RMS
epsilon. Each fixture owns its tensor program, oracle and source catalog.
The shared RAM budget is the sum of both input sets; the VRAM weight budget
is the larger input set with separate maximum scratch reservation. A smaller
set may coexist with part of the larger set, so return phases check bounded
nonzero promotion, no source reloads and no RAM eviction rather than forcing
full reloads. Equal-size fixtures retain the strict original eviction test.
Executors remain scoped to each phase; this does not establish full-model
session persistence, stable graph pointers or asynchronous promotion.

## Batch-aware admission and persistent executor

Batch admission reserves space for the complete missing set, protecting all
requested hits, not just the already visited members. Prefer speculative
victims, then a smallest sufficient allocation or the largest allocation
when no single victim suffices; recency breaks size ties. This avoids
scattering evictions across tiny regions when large regions must be removed
anyway. It is a greedy byte-fit policy, not an optimal packing algorithm.
Admission may evict clean regions before a source read fails, but no
consumer runs on failure. Single-region demand retains its previous LRU
policy. A deterministic uneven-size test checks that a late requested hit
survives and that only the necessary large region is repromoted.

The GGUF benchmark now retains one CUDA executor across all phases and
fixtures, preserving compiled modules and executor-owned scratch. CUDA
Graph instances are explicitly retired while their external allocations
are still live, before releasing phase scratch or permitting eviction.
Hot phases therefore still rebuild graphs on first use, but should avoid
reloading already compiled modules. This is not persistent KV state,
per-model graph rebinding, or asynchronous transfer/compute overlap.

## Stable GPU slots and graph replay across models

Use `roots-gguf-ffn-check A.rffn --slots B.rffn`. The opt-in experiment
loads both distinct immutable fixtures into pinned RAM in one owner job,
then allocates reusable GPU input and scratch slots sized to the maximum
extent of each corresponding binding. The physical slot budget can exceed
the larger fixture size when maxima occur in different fixtures. The
existing demand cache and --switch behavior are unchanged.

A first/hot, B first/hot, A return, B return share the exact same allocation
addresses. A model switch overwrites the five input slots synchronously;
hot phases do not copy inputs. Every graph candidate must hit its existing
graph on trial zero in hot and return phases, in addition to the ordinary
within-phase replay and independent numerical checks. Graphs are retired
before slot release. The executor is not concurrent with slot writes.

Slot ingress is reported separately via the native transfer engine rather
than as demand-cache device promotions. Source bytes must equal the sum of
both input sets, with no RAM eviction. Total slot promotion is twice that
sum. These are real-weight fixture tests, not complete model sessions.
This fixed-slot policy does not retain arbitrary partial weights across
switches and does not yet overlap transfers and tensor execution.

## Double-buffered real-weight FFN streaming

Run `roots-gguf-ffn-check A.rffn --pipeline B.rffn`. Both fixture sources
remain pinned in RAM in one exclusive owner job. Two banks of reusable
input/scratch allocations are reserved; the copy stream may write only the
inactive bank. CUDA graph execution is synchronous on its own stream, and
copy retirement is checked before the incoming bank becomes active. The
owner job holds all allocations until both streams retire, including on
failure. There is no unlocked general-purpose allocation lease API.

The test warms both graphs on both banks, then runs identical eight-step
forced-copy schedules with serialized and overlapping transfer submission.
The forced-copy control intentionally ignores potential residency hits to
isolate streaming behavior; normal --slots and --switch remain unchanged.
Every execution checks its own oracle and requires graph replay without new
modules. Both paths copy exactly four times the sum of fixture input bytes.
Host setup, warmup and oracle checks are excluded from measured step times.
CUDA event interval intersection estimates concurrent copy and graph
execution on the device timeline, not hardware utilization. The initial
copy is included in both summary wall times. This is a bounded fixture
experiment, not yet a general asynchronous model scheduler.

## Residency-aware lookahead streaming

Run `roots-gguf-ffn-check A.rffn --predictive B.rffn C.rffn`.
Three distinct real-weight fixtures share two stable banks and a retained
RAM catalog. The fixed twelve-request trace tests immediate and alternate
bank hits and unavoidable replacements. One-request lookahead reuses a
published bank when possible; otherwise it copies into the inactive bank.
Copy publication happens only after retirement; current computation and
validation finish before that bank may be overwritten. All six model/bank
graph candidates are warmed. Four controls compare forced versus resident
and serialized versus overlapped submission using the same request trace,
weights and allocations. Logical residency resets at each control. Expected
resident trace: 4 hits, 3/3/2 A/B/C copies; all numerical outputs
and byte counts must pass. The --pipeline two-source mode retains its
original forced-copy controls. Timings exclude warmup, setup and oracle
checks. This is deterministic one-step lookahead, not learned prediction,
full-model decoding, or a general asynchronous lease mechanism.
