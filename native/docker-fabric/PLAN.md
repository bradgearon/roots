# Container execution architecture and staged plan

Goal: run cooperating Docker workloads against Roots-owned RAM, VRAM and
storage with typed operations and explicit residency, without emulating
ordinary CPU instructions on the GPU. Preserve the existing RFA1 wire
format and CUDA/Vulkan separation.

## Phase 0 — direct execution in one container (implemented, qualify)

- Compile symbolic assembly into a validated ordered plan. Reuse the current
  affine compiler, GPU reduction, matrix routes and Fabric release API.
- Own allocations in the container process; initialize, execute, check,
  release. Use normal Docker security defaults, no pager or host daemon.
- Compare native Linux/WSL and Docker using identical programs, GPU, driver,
  object sizes, warmed/cold context, JIT and synchronized kernel timings.
- Acceptance: build and parser checks pass; GPU tests check exact integer
  results, sum, scalar/auto GEMM, forced tensor route, no leaked logical
  allocations. Capture nvidia-smi before/after (driver context overhead
  remains possible). Record end-to-end/container startup separately.

## Phase 1 — common execution IR and SDK

- Stabilize the typed command contract (allocation, fill, affine, sum, GEMM,
  release). Preserve RFA1 for existing clients; add versioned graph encoding
  for multi-object workloads, not arbitrary executable code.
- Define dtype/shape/stride and range descriptors, explicit read/write sets,
  validation and failure semantics. Build C ABI, C++ and managed bindings.
- Add CPU reference backend and compare identical integer and matrix inputs;
  floating-point comparisons use documented tolerance where appropriate.
- Acceptance: malformed programs rejected before allocation, deterministic
  integer results, numerical equivalence within declared FP tolerances.

## Phase 2 — isolated shared Fabric service

- Add filesystem Unix SOCK_SEQPACKET endpoint in a protected mounted directory
  (existing abstract sockets are network-namespace scoped). Keep default
  same-user local service unchanged. Prefer direct resident backend; pager
  optional. Client container needs no GPU or CUDA library.
- Authenticate peers with mapped UID plus independently authorized session
  identity; object handles scoped to the authenticated tenant, quotas for
  bytes/commands/inflight work, disconnect cleanup and explicit shared leases.
  Same UID/session guards alone are insufficient for separate tenants.
- Add bounded fair scheduling and request IDs/completion receipts; no blind
  retry of mutations. Test cross-tenant denial and release with pending work.
- Acceptance: two containers, one GPU context, separate budgets and handles,
  explicit sharing only, correct cleanup and no host payload copying during
  native compute.

## Phase 3 — dependency-aware execution

- Extend typed operations: DOT, REDUCE variants, GATHER, SCATTER, SELECT,
  CONV, COPY and PREFETCH, with explicit ranges and hazard checks.
- Lower independent nodes to groups, dependencies to completion events;
  add asynchronous fences and lifetime leases before freeing in-flight data.
- Fuse only algebraically legal operations; never silently change integer
  overflow or floating-point order promises. Add Vulkan compute and
  cooperative-matrix capability negotiation as a separate backend.
- Acceptance: compare serial vs batched graphs, prove dependency correctness,
  report physical bytes separately from eliminated logical passes.

## Phase 4 — heterogeneous placement and opt-in CPU memory

- Use existing RootsMap, Fabric paging and storage work for immutable
  read-only or explicit ownership-transfer mappings. Test CPU/GPU/NVMe
  residency with bounded caches, backpressure and dirty-range tracking.
- Evaluate opt-in allocator interposition separately. CPU loads/stores need
  CPU-accessible pages or supported unified memory; VRAM does not become
  normal CPU RAM at GPU bandwidth. Do not attempt arbitrary x86 translation.
- Acceptance: sparse/dense workloads, eviction/refault, fault overhead,
  correctness under quiescent handoffs, Docker security/cgroup accounting.

## Measurements and limits

Report allocation, compilation, dispatch, synchronized kernel, explicit
readback, end-to-end latency, host payload bytes, logical and physical
memory metrics, GPU utilization and energy. Separate cold startup from
warm execution. Run same hardware and workload for each baseline. No
claimed performance until measurements; single-container runner is not
yet a shared service, a general-purpose OS or a persistent memory store.

## Addressable execution follow-up

Implemented: precise local byte-span instructions, RX1 owner-side
execution-only leases with peer, expiry, call count, range and registration
checks; portable reference and optional native CUDA reduction test. RX1 is
separate from the existing RM read and RFA1 affine wire contracts. A grant
is immutable by owner contract; there is no implicit pin or snapshot.
Next: bind RX1 to authenticated Axon capability negotiation, keep grant
creation owner-controlled, enforce frame caps and per-peer admission on the
transport, and revoke grants on disconnect. Add a Docker SDK client with
no GPU dependencies; do not expose the raw service directly over TCP.
Use one fresh service per authenticated connection or scope lease IDs to
the service instance; never replay a lease after restart. Add cross-host
latency and resident-byte counters. Do not mark the live mesh route complete
until a real two-peer execution test passes. Only read-only u32 sum is
remotely exposed at this stage; mutation and graph execution require
separate grants, dependency validation and completion-gated ownership.

## Shared owner and graph milestone (v0.3)

Implemented an opt-in persistent CUDA owner and GPU-independent
fabric-submit client using a private filesystem Unix socket. This reuses
the same typed assembly and Fabric addresses, not a new device allocator.
The owner retains its context/cache across jobs, scopes all allocations
to one job, and rejects work beyond admission limits. The same-UID trust
boundary is intentional for the local prototype; independent tenants,
identity-bound grants, persistent objects across jobs, fair concurrency
and live Axon transport remain open. RX1 remains the read-only
owner-side remote execution contract, separate from local RFJ1 jobs.

The compiler now derives address-span read/write dependencies and
conservative barrier waves. Execution remains serial until backend
completion events, lifetime retention, and failure semantics are wired
to the scheduler. Reuse the retained immutable resident batch planner
and completion-gated native CUDA pipeline for eligible immutable
transfer/compute subgraphs; neither provides arbitrary DAG dispatch yet.

CI acceptance: start a RAM owner in one Docker container; submit valid,
assertion-failing and valid programs from separate clients, verify range
results, zero remaining allocated bytes and one persistent owner/job
sequence. Then qualify the identical protocol with the CUDA owner on
hardware, compare cold vs warm JIT/module setup and socket overhead.
Next: add explicit persistent object leases and an SDK transport adapter
for the authenticated Axon route, then schedule independent native work
with completion-gated ownership rather than merely reporting waves.

## Persistent publication milestone (v0.4)

Initial immutable sharing uses a bounded local owner catalog and explicit
publish/acquire/release/destroy instructions. Publication transfers the
existing allocation after all prior assertions succeed, while acquisition
borrows rather than copies the memory. Retained objects consume the same
budget as temporary jobs. Destruction requires a standalone serial job.
Add owner/session-scoped generation-stamped capabilities before exposing
objects to independently authenticated peers. Then connect immutable
leases to RX1/Axon and use completion events to manage exclusive mutation
or copy-on-write versions. Do not treat local symbolic names as mesh
authorization. GPU qualification for v0.4 remains pending.

## Writable version milestone (v0.5)

Implemented generation-aware acquisition, private full-buffer working
copies, terminal commit and explicit/failed-job abort. Same-context CUDA
copies use the provider-native synchronous D2D path; peak update budget
includes both versions. Read-only and writable objects never alias.
Generation freshness does not replace tenant authentication. Existing
local same-UID name-only reads/destroy are preserved for compatibility.
Acceptance: run qualify-versions.sh with RAM and CUDA owners; check the
original remains intact after failed mutation, successful replacement
changes the stamp, stale reads/writes/destroy reject, name reuse cannot
revive an old stamp, and retained and job byte accounting returns to zero.
The next step is identity-bound, expiring read/execute capabilities at
the Axon boundary; then completion-gated concurrent dispatch and
range-granular working versions to reduce full-copy overhead.

## Range-declared segmented versions (v0.6)

Implemented opt-in registered segmented allocations and generation-checked
range leases. Native copy-on-write clones only intersecting segments;
unmodified registrations are retained across terminal commits. Temporary
payload budget is the copied segment capacity, not whole object capacity.
The portable ownership check asserts registration identity and rollback
under tight budget; the Docker qualification verifies native copy metrics
and cross-segment behavior with a complete content check.
The first implementation supports u32 operations and serial ownership.
Whole-object operations may increase dispatch count, so compare
contiguous full-copy, sparse segment copy, and future VMM-backed mapping
on identical workloads. Next: benchmark varying segment sizes, optimize
multi-segment kernel dispatch and GPU scalar aggregation, then integrate
identity-bound execution leases and completion-gated asynchronous
scheduler. Actual v0.6 hardware qualification remains pending.

## Address-table dispatch (v0.7)

Implemented bounded same-context native multi-span affine and integer
reduction with a trusted 16-byte descriptor layout, one launch per
multi-region operation and one final reduction scalar. Cache metadata
is reused only after exact live registration/generation/address
validation. The owner holds all backing through synchronous completion.
RAM and serial CUDA routes provide comparisons; no cross-object graph
parallelism or live Axon routing is claimed. Qualification exercises
256 and 1024 regions, wraparound, cross-segment operations and descriptor
cache invalidation after a commit. Next: compare measured warm/cold
performance, reduce initialization/check overhead, add heterogeneous
operation descriptors and completion-gated asynchronous graph scheduling.

## Heterogeneous instruction dispatch (v0.8)

Implemented opt-in ordered mixed batches with fill, fused u32 affine,
sum and GPU-side mismatch counting, compact logical result slots and
dependency/capacity barriers. Native binding validation and alias
rejection precede every launch; private transaction rollback remains
the failure boundary. Existing homogeneous kernels and contiguous GEMM
are retained. Mixed scratch is bounded and context-resident, descriptors
uploaded each submission; results are not yet persistent registers.
Acceptance: compile, RAM reference, CUDA qualify-mixed.sh and prior
regressions. Next: measure initialization and verification gains, add
typed resident result registers and dependent operands, optimize mixed
descriptor reuse, then completion-gated asynchronous execution and
identity-bound mesh admission.

## Device scalar register milestone (v0.9)

Implemented bounded SSA u64 scalar register slots in a job-owned Fabric
allocation. Reduction writes directly to a register; native register
addition and low-word u32 affine operands consume device values without
intermediate readback. Explicit return/check materialize only the
requested scalar. Compiler validates definitions, dependencies, capacity,
budget and writable ranges. The bank is reclaimed on success and failure.
The CUDA path uses validated same-context address tables and synchronous
retirement; RAM is the reference. Register commands are not inside mixed
scopes yet. Qualify with qualify-registers.sh and previous regressions.
Next: integrate register operands into heterogeneous descriptors,
batch independent reductions into distinct slots, and use event-gated
dependency scheduling. Authenticated Axon routing and asynchronous
multi-job execution remain separate milestones.

## Completion-gated register graphs (v0.10)

Implemented opt-in graph scopes with heterogeneous register-aware stages,
up to 1024 descriptors per stage and 8192 per graph. One pinned
descriptor upload, stream-ordered slot initialization and kernels, and
one terminal CUDA event establish the completion boundary while the
Fabric lock retains all backing. No intermediate scalar readback.
RAM and serial CUDA paths remain reference routes. All assertions and
lifetime operations are outside graph scopes, so commit and rollback
remain ordered after completion. Qualify with qualify-graphs.sh and
prior regressions. Next: cache reusable CUDA Graph API instances with
safe binding updates, improve descriptor scheduling and event-gated
multi-stream concurrency, then connect authenticated execution leases.
No live distributed execution or CUDA Graph API object reuse yet.
