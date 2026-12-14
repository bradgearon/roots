# Roots container assembly — v0.1

A bounded, explicit, GPU-native execution language for container applications.
This is the first executable layer of the container memory plan, not an
x86 emulator, transparent malloc replacement, or Docker engine modification.
The runner directly owns a Roots Fabric and the existing dynamically loaded
CUDA provider, reusing the v1 affine compiler, reduction and WMMA GEMM.
There is no userfaultfd pager, CUDA toolkit, network listener or shared daemon
in this path. No new GPU kernels except use of the driver memset primitive.

## Run

From the repository root in Linux/WSL (Docker with NVIDIA GPU support):

    docker build -f native/docker-fabric/Dockerfile -t roots-fabric:dev .
    docker run --rm --network none --read-only --cap-drop ALL --security-opt no-new-privileges --gpus all roots-fabric:dev
    docker run --rm --network none --read-only --cap-drop ALL --security-opt no-new-privileges --gpus all roots-fabric:dev /programs/tensor.rfa 1024

The first program checks 5000 exact affine operations in one kernel, an
eight-byte reduction, full readback, repeated module use, scalar GEMM and
automatic GEMM. The second requires a real WMMA route. GPU driver/JIT support
and Docker Desktop WSL2 or native Linux NVIDIA Container Toolkit must be
qualified on the target; no privileged container or relaxed seccomp profile
is required by this direct path. Docker build runs parser checks without GPU.

Source-only validation without GPU:

    docker run --rm --network none roots-fabric:dev --validate /programs/smoke.rfa 1024

Run a custom local file (read-only mount):

    docker run --rm --network none --read-only --cap-drop ALL --gpus all -v "$PWD/my.rfa:/programs/custom.rfa:ro" roots-fabric:dev /programs/custom.rfa 1024

## Instruction contract

One command per line, # starts a comment. Names are symbolic, case-sensitive,
1..48 ASCII letters/digits/underscores, starting with a letter or underscore.
Sizes are MiB; fill/check accept unsigned decimal or 0x hex 32-bit words.
Affine tokens use existing decimal RFA1 operands.

    alloc x 64
    fill x 0
    repeat x 5000 mad:3:7
    sum x 69233527144579072
    check x 4126639792
    free x

alloc NAME MIB allocates uninitialized device memory (1..1024 MiB each).
fill NAME U32 initializes all words on device.
exec NAME add:U32 mul:U32 mad:MUL:ADD ... submits one affine program.
repeat NAME COUNT TOKEN expands one affine instruction (1..8192).
gemm A B C M N K auto|scalar|tensor uses separate initialized objects,
row-major packed FP16 A/B and FP32 C; writes only the matrix prefix.
sum NAME EXPECTED_U64 reduces on GPU and compares the eight-byte result.
check NAME EXPECTED_U32 reads back all words in bounded host chunks.
free NAME releases the exact owned allocation and trims empty backing.

Entire source is validated before creating a GPU context: maximum 1 MiB
source, 4096 commands, 65536 expanded affine instructions, 64 simultaneous
objects, explicit frees, byte budget (default 1024 MiB, max 4096), initialized
inputs and valid distinct matrix buffers. No loops other than bounded repeat,
branches, external paths within programs, arbitrary GPU code or native pointers.
A runtime failure stops execution; the process-owned Fabric releases allocations.
No retry after a possibly mutating operation. The budget covers requested
object bytes, not driver overhead, JIT modules or physical residency.
Source validation does not guarantee driver availability or kernel correctness.

Per-command timings include synchronized kernel execution where applicable.
Checks intentionally transfer data and are outside kernel timing; the sum
transfers eight result bytes and initializes an eight-byte accumulator.
No CPU payload materialization for native compute; no claim of transparent
VRAM-backed CPU instructions or measured Docker speedup.

## Staged plan

See [PLAN.md](PLAN.md) for the implementation roadmap and acceptance gates.

## Address-range execution (v0.2)

    alloc slice 1
    fill slice 7
    exec.range slice 4 8 add:5
    sum.range slice 4 8 24
    check.range slice 0 4 7
    check.range slice 4 8 12
    free slice

Offsets and lengths are bytes, aligned to 4, nonempty, bounded by the
registered object. The compiler rejects invalid spans before GPU creation.
The executor uses Fabric native bindings for the precise address span.
Read-only sum returns a scalar; check explicitly downloads the span.

The new owner-side execution-rpc.h (RX1) is a separate lease capability for
read-only sum of immutable regions. The Docker runner currently uses local
bindings; a live Axon bridge and container client for RX1 remain pending.
No untrusted execution listener or remote writes are enabled.

## Shared execution owner (v0.3)

Use a private directory on a Linux filesystem (on WSL, prefer the Linux
home filesystem or /tmp rather than /mnt/c or /mnt/u). Run from repo root:

    docker build -f native/docker-fabric/Dockerfile -t roots-fabric:dev .
    sock=$(mktemp -d)
    uidgid="$(id -u):$(id -g)"
    docker run -d --name roots-fabric-owner --user "$uidgid" \
      --network none --read-only --cap-drop ALL --security-opt no-new-privileges \
      --gpus all -v "$sock:/fabric" roots-fabric:dev \
      --serve /fabric/owner.sock 1024
    docker logs roots-fabric-owner
    test -S "$sock/owner.sock"

When the owner reports ready, run the client container:

    docker run --rm --user "$uidgid" --network none --read-only \
      --cap-drop ALL --security-opt no-new-privileges \
      -v "$sock:/fabric:ro" --entrypoint /usr/local/bin/fabric-submit \
      roots-fabric:dev /fabric/owner.sock /programs/smoke.rfa

Repeat the client command to test context/module reuse. Only the owner
needs GPU access. For GPU-free testing, omit --gpus all on the owner,
append --ram after the budget, and submit /programs/shared-smoke.rfa.
The reference path supports integer fills, affine ranges, sums and checks;
it rejects GEMM before creating any job allocations.

Stop the test owner and remove its socket directory:

    docker rm -f roots-fabric-owner
    rm -rf "$sock"

The RFJ1 transport is filesystem Unix SOCK_SEQPACKET; it sends one
bounded source packet and receives one bounded completion packet, maximum
128 KiB each. The owner compiles and admits the full job before allocation.
Each job has its own symbolic names and owned addresses, no cross-job
handles; failures unwind those allocations, and the owner fails closed
if any backing remains. It reports job ID, graph waves, memory accounting
and kernel metrics. Large detailed logs can be omitted from the response.
The runtime and CUDA context persist while the owner lives, not the job
objects. Jobs are synchronous and serial. Clients do not retry a lost
response. Timeouts apply to socket I/O, not GPU kernel cancellation.
Shared work is bounded by aggregate range bytes and matrix MACs.

This is a trusted, same-effective-UID local service, restricted by the
owner-only socket directory and SO_PEERCRED on both ends. Job ownership
is not independent tenant authentication. Do not share the directory
with untrusted clients, expose the service over TCP, or interpret the
numeric job ID as an authorization token. A same-user client can still
consume permitted compute capacity. No live Axon or multi-host routing
is implemented here. An owner killed by signal can leave a stale socket;
use a fresh directory instead of deleting an unknown live socket.

## Dependency planning

    docker run --rm --network none roots-fabric:dev --graph /programs/shared-smoke.rfa 16

The compiler emits conservative dependency waves from precise byte-span
read/write sets, including matrix inputs/outputs, allocation and release.
Disjoint mutations and read/read accesses may share a wave; overlapping
writes wait for prior readers/writers. Lifecycle operations are kept in
source order to preserve the memory budget. The runner still executes
serially, preserving assertion and failure order. Wave width is an
opportunity for future parallel dispatch, not measured concurrency.

## Persistent objects across jobs (v0.4)

The shared owner can retain a completed allocation under a symbolic name
without copying it. Run the provided programs in separate client containers
against the same owner, with a budget of at least 64 MiB:

    persistent-publish.rfa
    persistent-read.rfa
    persistent-reject.rfa
    persistent-failure.rfa
    persistent-read.rfa
    persistent-destroy.rfa

Producer:

    alloc x 64
    fill x 7
    publish x shared_data

Reader:

    acquire x shared_data
    sum x 117440512
    sum.range x 4 8 14
    release x

Explicit reclamation:

    destroy shared_data

Publication is a final instruction and requires the last initialized owned
object. It transfers the exact existing Fabric allocation to the owner
registry. No other live local names may remain. Duplicate names are rejected.
Acquire borrows an immutable address; release removes the local borrow, not
the backing. Fill, affine mutation, free, publication and matrix output
through borrowed names are rejected by the compiler. Matrix inputs may be
borrowed. Destroy is a standalone job. All requests execute serially;
borrow lifetimes end with their job even on failure. Retained bytes count
against the same budget as temporary allocations. The registry has a
64-object cap. Job summary allocated_bytes counts unretained allocations;
retained_bytes separately reports persistent payload. Per-command
allocated_bytes still reports total Fabric allocation. Persistent data is
volatile and disappears on owner termination.

These commands require the live owner's catalog; standalone --validate
and --graph cannot resolve published names. Source admission checks
names, ranges and the combined memory budget before execution. This remains
a trusted same-UID local service: publication names are not secrets, not
generation-stamped capabilities, and not separate tenant authorization.
No automatic eviction, durability, shared mutation, network exposure, or
live Axon routing. A lost reply may leave publication/destruction committed;
do not blindly retry. The next step is capability-based immutable leases
and completion-gated exclusive mutation/version publication.

Hardware baseline from the RTX 5080 WSL Docker v0.3 test: six successful
smoke jobs, then an intentional failed assertion with zero job bytes and
a successful recovery job on the same owner. Actual WMMA route and
address-range checks passed. v0.4 requires a new image and owner for testing.

## Versioned writable leases (v0.5)

The owner returns a 128-bit opaque generation stamp in the OK header
of a successful publish or commit (generation=32 lowercase hex digits).
Use that exact stamp, not a guessed value, for a writable acquisition:

    acquire.write x shared_data GENERATION
    exec.range x 4 8 add:5
    sum x 117440522
    commit x

The example assumes the 64 MiB object filled with 7 in persistent-publish.rfa.
Replace GENERATION with the stamp from publication. A writable lease is a
private full-size working copy, not an in-place mutation of the published
object. The CUDA provider copies between distinct allocations in the same
context using cuMemcpyDtoD_v2 and synchronizes before use. RAM uses its
native copy. The log reports copy_bytes, provider_copy, staged_bytes and
copy_ms. The original and working allocation both count against the budget.
A 64 MiB version needs at least 128 MiB of available total budget to update.
No CPU payload staging is intended for this same-context path.

Commit must be the final instruction, with the write lease as the only
remaining local object. It consumes the lease (no subsequent release),
replaces the old allocation after synchronous work and checks complete,
and issues a fresh generation. Free the working object instead to abort;
a failed assertion before commit also discards the working object.
One job can commit one publication. All jobs remain serial; no concurrent
writer or durable transaction log. A lost response after commit can be
ambiguous; do not automatically retry. Generation stamps are freshness
checks, not peer authentication or transferable mesh capabilities.

Read and destroy can optionally require a matching generation:

    acquire x shared_data GENERATION
    sum.range x 4 8 24
    release x

    destroy shared_data GENERATION

Existing name-only read and destroy syntax remains available within
the trusted same-UID owner. Version-aware clients should always include
the generation. Destroy/republication generates a new stamp, rejecting
old version-aware requests. Stamps are randomly generated per publication
and commit, including after owner restart; data remains volatile.

Qualification against a fresh v0.5 owner with at least 128 MiB budget:
run from repo root after building the image and starting the owner as
above, using a new socket directory in the Linux home filesystem.

    ROOTS_DOCKER_SUDO=1 bash native/docker-fabric/qualify-versions.sh roots-fabric:v05 "$sock5"

Omit ROOTS_DOCKER_SUDO for an unprivileged Docker CLI. The script submits
independent clients, verifies failed and explicit aborts, commits a
range update, verifies unchanged neighbors, rejects stale reads/writes/
destroy, destroys and republishes the same name, and releases all memory.
Run it only against a dedicated test owner without a shared_data object.
The CI counterpart uses a RAM owner; CUDA hardware qualification is separate.

## Segmented copy-on-write (v0.6)

A new allocation can be explicitly segmented, using independent registered
native allocations rather than a contiguous virtual GPU address:

    alloc.segmented x 64 256
    fill x 7
    publish x segmented_data

Arguments are object MiB and segment KiB (power of two, 64..2048).
Maximum 1024 segments per object. A normal alloc remains contiguous.
Use a generation-aware range lease to copy only the intersecting pieces:

    acquire.write.range x segmented_data GENERATION 4 8
    exec.range x 4 8 add:5
    sum.range x 4 8 24
    commit x

The offset and count are bytes, nonempty and 4-byte aligned. The lease
can read the entire logical object but may write only its declared range.
Acquisition copies all intersecting segments eagerly; unchanged segments
retain their registrations. This is range-declared copy-on-write, not
transparent fault-driven paging. A range crossing a boundary copies both
segments. Free or a pre-commit error releases only the private pieces;
commit swaps the mapping after synchronous retirement and reclaims the old
replaced pieces, preserving the untouched ones. Full acquire.write still
works for both contiguous and segmented objects.

Example: a 64 MiB allocation with 256 KiB segments requires 256 KiB
of extra payload for an 8-byte update within one segment, or 512 KiB
when it crosses a segment boundary. These are payload counts, not driver
physical residency or performance measurements. Both versions count
against the same owner budget. The owner reports copy_bytes,
copied_segments, reused_segments, replaced_bytes and staged_bytes.
Native D2D copying is required; host staging is not an accepted path.

Integer fill, affine execution, reduction and check dispatch across
registered pieces. Reductions combine one scalar per segment on the
owner CPU, with scalar_readback_bytes reporting the actual GPU scalar
readbacks. A whole-object operation may require many launches, so
segmented layout is not universally faster. GEMM still requires
contiguous objects. The execution owner remains serial, volatile and
same-UID trusted; no remote identity grants, asynchronous graph
dispatch, contiguous CUDA VMM remapping, or transparent Docker paging.

Build v0.6 and start a fresh dedicated owner with at least 65 MiB budget.
The qualification script uses independent Docker clients and verifies
rollback, explicit abort, range enforcement, one- and two-segment copy
volume, unchanged neighbors, full-object sum, stale version rejection
and complete reclamation.

    ROOTS_DOCKER_SUDO=1 bash native/docker-fabric/qualify-segments.sh roots-fabric:v06 "$sock6"

Use the existing v0.5 qualify-versions.sh to test the contiguous path
as well (requires at least 128 MiB). The image build also executes a RAM
segment ownership test checking registration identity, tight-budget
failure cleanup and actual content preservation.

Hardware baseline from v0.5 (RTX 5080 WSL Docker): all 14 qualification
jobs behaved as expected; 64 MiB native copy 1.10343 ms, no staged bytes,
commit 0.273202 ms, final retained and temporary allocation bytes zero.
v0.6 performance is not yet measured.

## Native address-table execution (v0.7)

Multi-segment CUDA affine and u32 sum now use a single kernel dispatch
over a descriptor table. A descriptor is 16 bytes (native address, word
count, reserved zero). Up to 1024 validated spans are supported per
submission. Threads stride within a region; blocks are indexed by region
and tile. Sum combines block partials into a single u64 device scalar
before one 8-byte readback. All backing registrations stay under the
Fabric lock until synchronization and readback complete. Writable aliases
are rejected before dispatch. The RAM reference and single-span native
paths remain available, as do the contiguous matrix routes.

The context retains one bounded descriptor table (16 KiB), scalar scratch
(8 bytes), module and last descriptor/registration-generation key. This
is runtime scratch outside the Fabric payload budget. Every call
revalidates live bindings and rebuilds the host key before deciding to
reuse device metadata; changed registrations, generations, native
addresses, offsets, counts or ordering require upload. Stale entries
are never dereferenced without live validation. The table is internal,
not a remotely supplied pointer list or an authentication capability.
Cache-hit and descriptor-upload metrics are distinct from kernel-module
cache hits. No asynchronous graph or multi-context launch is implied.

Build a fresh image and start a dedicated owner with at least 65 MiB
payload budget, then:

    ROOTS_DOCKER_SUDO=1 bash native/docker-fabric/qualify-address-table.sh roots-fabric:v07 "$sock7"

This verifies whole-object affine and sums, exact modulo-u32 wraparound,
64-bit sum, 256/1024 regions, cross-segment ranges, unchanged neighbors,
descriptor cache reuse and invalidation after version commit, and
reclamation. RAM CI covers correctness; CUDA verifies actual launch,
descriptor and readback metrics. Run the previous qualify-segments.sh
as a regression test.

For a controlled serial comparison start a separate fresh owner from the
same image with Docker option -e ROOTS_FABRIC_SERIAL_SEGMENTS=1 before
the image name. Use qualify-segments.sh on both owners, not the
address-table qualification (which explicitly requires batching on CUDA).
Compare elapsed_ms, kernel_ms, launches, scalar_readback_bytes and
descriptor upload; separate first-use JIT from warm repetitions.
The v0.6 hardware baseline was 256 launches and 2048 scalar readback
bytes for a 64 MiB sum, with 16.8865 ms reported kernel time in the
last read. The v0.7 target is one launch, 8 scalar readback bytes and
4096 descriptor bytes on a cold 256-region table, zero on a table hit.
These are structural targets, not a measured speedup. Full checks still
download their payload; fill still dispatches per span.

## Heterogeneous instruction batches (v0.8)

Explicit batch scopes combine independent integer operations, including
fill, affine/repeat, sum and check (and their existing range variants):

    alloc x 1
    alloc y 1
    batch.begin
    fill x 7
    fill y 3
    exec x add:5
    sum y 786432
    sum x 3145728
    check x 12
    batch.submit
    free x
    free y

The compiler keeps source order, splitting a scope before an overlapping
read/write or write/write hazard, or before exceeding 1024 native
descriptors. Independent consecutive operations share a submission.
Lifecycle operations and GEMM must remain outside scopes. No nested or
empty scopes. The existing source initialization and writable-range
checks apply. Graph diagnostics show the actual mixed batch ID separately
from the theoretical dependency wave. No global graph reordering.
The CUDA backend revalidates all native bindings under the Fabric lock
and rejects physical write aliases before dispatch; read/read aliases
are legal. The lock and backing lifetimes extend through synchronous
completion and result readback.

A trusted 32-byte descriptor carries the native pointer, word count,
opcode, coefficients/expected value and result slot. Different descriptors
may perform different operations in a single launch. Fill writes without
loading uninitialized data. Affine arithmetic wraps modulo u32. Sum and
check aggregate unsigned 64-bit totals and mismatch counts on GPU.
Each logical read/check has one slot, shared by its native pieces.
Exactly 8 bytes per result slot are downloaded together; no check
payload readback. A mismatch retires as an error before the next
submission or terminal commit. Private mutations in a failed job are
discarded. The RAM reference and ROOTS_FABRIC_SERIAL_SEGMENTS=1 retain
serial execution, including legacy CPU checks.

Mixed descriptors are rebuilt and uploaded per submission; the module,
32 KiB descriptor storage and 8 KiB result scratch are context-resident.
Result slots are transient, zeroed per submission, not yet general
assembly registers or cross-batch operands. Scratch is outside the
Fabric payload budget. Existing v0.7 homogeneous table cache remains
unchanged. This is synchronous batching, not asynchronous concurrency
or remote authorization.

Build roots-fabric:v08, start a dedicated owner with at least 65 MiB
payload budget, and run:

    ROOTS_DOCKER_SUDO=1 bash native/docker-fabric/qualify-mixed.sh roots-fabric:v08 "$sock8"

The script checks three mixed submissions across four 16 MiB objects,
a 1024-descriptor workload, unsigned overflow, GPU mismatch detection,
rollback and committed sparse updates, all with final zero retained bytes.
It requires the default CUDA batching mode for hardware qualification;
RAM CI checks numerical parity. Also rerun qualify-address-table.sh
and qualify-segments.sh to confirm earlier paths. The build itself
runs mixed-smoke.rfa using RAM.

Hardware baseline from v0.7: all 17 jobs behaved as expected, 1024
regions in one launch, 8-byte scalar readback, best warm 64 MiB sum
0.082684 ms, and zero final retained bytes. v0.8 performance remains
unmeasured.

## GPU-resident scalar registers (v0.9)

Registers are job-private, single-assignment unsigned 64-bit slots.
The compiler resolves names to at most 64 slots and rejects unknown
sources, duplicate definitions and excess registers before execution.
The first reduction reserves a 512-byte Fabric allocation, charged
against the owner's payload budget until job completion or failure.

    alloc x 1
    alloc y 1
    alloc z 1
    fill x 7
    fill y 3
    fill z 2
    reduce.range x 0 8 r0
    reduce.range y 0 8 r1
    reg.add r2 r0 r1
    exec.reg z mul r2
    reduce z r3
    free x
    free y
    free z
    return r3

reduce NAME REG and reduce.range NAME OFFSET LENGTH REG sum unsigned
32-bit elements into a 64-bit register. reg.add DST A B adds modulo
2^64. exec.reg NAME add|mul REG and exec.reg.range NAME OFFSET LENGTH
add|mul REG explicitly use the low 32 bits of the register as a
modulo-u32 affine operand. Existing immutable and writable-range rules
apply. Registers are a separate namespace. return REG emits an 8-byte
scalar without ending the job; reg.check REG EXPECTED reads and asserts
the same scalar. Freeing the input memory does not free the bank.
Register instructions currently sit outside explicit mixed batch scopes.

CUDA reduction uses the existing address table with its result directed
to the validated register slot (zero-initialized before accumulation).
Register addition and register-driven affine operations use native
device kernels, not CPU arithmetic or scalar readback. The register bank
and all participating allocations remain bound through synchronous
completion. RAM implements the same unsigned semantics. The graph reports
register dependencies using a separate internal namespace. No register
persists across jobs or becomes a remotely addressable capability.
Only explicit return/reg.check downloads a register; other commands
such as check and sum retain their existing readback semantics.
Register operations are not yet fused into a single kernel or scheduled
asynchronously. Constant zero initialization and descriptor uploads
still occur.

Qualification (dedicated owner with at least 65 MiB payload budget):

    ROOTS_DOCKER_SUDO=1 bash native/docker-fabric/qualify-registers.sh roots-fabric:v09 "$sock9"

Tests cover a two-segment reduction, register addition, multiplication
and addition into memory, explicit return after freeing inputs,
1024-region reduction, 64-bit values and low-word conversion, stale
register names, failure rollback and successful sparse commit. The
program register-smoke.rfa returns 10485774. Its six dependent register
operations must report zero intermediate scalar readback on CUDA.
Run qualify-mixed.sh as a regression. The register reference smoke is
also part of the Docker build.

v0.8 hardware baseline: all eight jobs behaved as expected, 1024-region
fill took 0.265873 ms elapsed, full 64 MiB GPU check 0.208924 ms elapsed
with eight-byte readback, failed mutation reported exactly two mismatches
and rollback preserved the original. v0.9 GPU measurements are pending.

## Completion-gated stream graphs (v0.10)

Explicit graph scopes admit consecutive fill, affine/repeat, reduction
to register, register addition and register-driven memory operations.
For example, after allocating and initializing x, y and z:

    graph.begin
    reduce.range x 0 8 r0
    reduce.range y 0 8 r1
    reg.add r2 r0 r1
    exec.reg z mul r2
    reduce z r3
    graph.submit
    return r3

The compiler partitions source-ordered commands into stages on overlapping
memory read/write dependencies, SSA register dependencies and the 1024
descriptor limit per stage. A graph is limited to 8192 descriptors in
total. Disjoint commands can share a stage, including independent
reductions to different slots and register-only arithmetic. The compiler
does not globally reorder source commands. Lifetime changes, GEMM,
publication and assertions/returns remain outside the graph. The
existing initialization, budget and immutable range validation apply.
No nested or empty scopes.

CUDA validates every binding and all stage aliases before submission.
A private register bank is created only when needed, with the same
512-byte payload budget accounting as v0.9. The graph's trusted
32-byte descriptors are uploaded together from reusable pinned host
staging to a reusable device table. The runtime queues initialization
of newly defined reduction slots and heterogeneous stage kernels in
one nonblocking CUDA stream. Stage kernels consume the resident
register bank directly; the stream orders producer/consumer stages.
One terminal event is recorded and synchronized before the Fabric
lock and backing lifetimes are released. There is no intermediate
host synchronization or scalar readback within a successful graph.
Explicit return/reg.check and outside-scope assertions retire afterward.
On an enqueue/completion error the stream must drain before cleanup;
if completion cannot be established the process fails closed.

Graph scratch is bounded to 256 KiB device descriptor storage plus
256 KiB pinned host storage, outside the payload budget. The module,
stream, event and scratch are context-resident. Descriptors are rebuilt
and uploaded for each graph; no raw pointer is exposed to clients.
The runtime still executes jobs serially and waits at the graph boundary.
This is a stream-ordered execution graph, not a cached CUgraph/CUgraphExec
instance, multi-stream scheduling, or asynchronous multi-job service.
Existing mixed batches and standalone register operations are unchanged.
RAM and ROOTS_FABRIC_SERIAL_SEGMENTS=1 execute graph instructions serially.

Build roots-fabric:v10 and start a dedicated owner with at least 65 MiB
payload budget. Run:

    ROOTS_DOCKER_SUDO=1 bash native/docker-fabric/qualify-graphs.sh roots-fabric:v10 "$sock10"

The first smoke program executes nine commands over six stages with
25 descriptors, one completion wait and zero intermediate scalar readback.
A second register-only graph uses the first graph's live slots.
The qualification checks 1024-region independent reductions, a graph
with 8192 descriptors on CUDA, register width semantics, sparse commits,
failed assertion rollback and reclamation. RAM CI covers the numerical
reference and compiler capacity checks. For an A/B comparison run a
fresh owner with ROOTS_FABRIC_SERIAL_SEGMENTS=1 and invoke the script with
ROOTS_GRAPH_SERIAL=1 (the maximum-capacity CUDA-specific case is skipped).
Compare owner elapsed_ms and separate first-use setup from warm execution.
enqueue_ms and wait_ms are host wall durations, not isolated GPU kernel time.

v0.9 RTX 5080 baseline: nine jobs passed, a 64 MiB/1024-region reduction
into a register reported 0.072041 ms, all intermediate register readbacks
were zero, and a sparse transaction committed while preserving untouched
segments. v0.10 hardware results remain pending.

## Native executables (RFA-AOT1)

The first host-native compiler validates RFA and computes its dependency plan
at build time, emits a typed C++ plan initializer, and links the existing
standalone execution runtime into an ordinary Windows x64 PE executable or
Linux ELF executable. No external RFA file, Docker, Python, or separately
installed Roots runner is required on the execution machine. Python and CMake
are build tools only. Windows MSVC builds use the static CRT; Linux builds use
the system C++ runtime. CUDA programs dynamically load the installed NVIDIA
driver (System32 nvcuda.dll on Windows) and retain existing PTX JIT, register,
batch and stream-graph execution. No silent RAM fallback.

From the repo root with Visual Studio 2022 C++ tools, CMake and Python:

    python native/docker-fabric/rfc.py native/docker-fabric/graph-smoke.rfa --gpu cuda --budget-mib 4 -o build/roots-graph.exe
    .\build\roots-graph.exe --info
    .\build\roots-graph.exe

For GPU-free qualification, use --gpu ram and a different output filename.
On Linux use the same command with an extensionless output, then execute it.
--info never initializes CUDA. --force explicitly allows replacing an existing
executable after a successful build. The CLI's no-clobber mode requires a
destination filesystem supporting hard links.

Direct CMake build and qualification (GPU-free default):

    cmake -S native/docker-fabric -B build/rfc -DROOTS_BACKEND=ram -DCMAKE_BUILD_TYPE=Release
    cmake --build build/rfc --config Release
    ctest --test-dir build/rfc -C Release --output-on-failure

Windows Visual Studio output: build/rfc/Release/rfc-program.exe.
Linux single-config output: build/rfc/rfc-program.
Set ROOTS_PROGRAM to an absolute source filename and ROOTS_BUDGET_MIB
to the required payload budget, and ROOTS_BACKEND to cuda for GPU execution.
The executable qualification checks source/compiled register result parity,
success/reclamation, rejection of invalid input, and argument rejection.

This is ahead-of-time assembly-plan compilation and native host packaging,
not native CPU instruction lowering or ahead-of-time GPU machine-code
generation. The bounded runtime still dispatches typed commands and fuses
affine instructions. It does not support shared-owner publication or
remote execution in packaged programs; Linux shared-owner behavior remains
in fabric-run. Vulkan packaging, binary CUBIN generation, and Windows CUDA
hardware acceptance remain separate milestones.

## RFC 0.2: optimized plans and native CUDA images

All standalone plans preserve the source command and expanded instruction
counts. -O0 retains the original affine lists (the runtime still fuses
them). -O1 folds each validated list into exact modulo-u32 coefficients
at build time. -O2 also emits symbolic graph operation/descriptor templates
while preserving the already validated stage boundaries. -O3 adds up
to eight distinct constant-affine CUDA entry points to the packaged
affine module when --embed-cubin is enabled. Only the single-span affine
route uses these specialized entry points; mixed and multi-span routes
use their existing parameterized kernels. The actual native addresses,
registration identities, bounds checks, descriptor uploads and resource
lifetimes remain runtime responsibilities. No cross-stage elimination or
native CPU machine-code lowering is implied. -O0..-O3 also selects ptxas's
optimization level when assembling CUBINs.

Windows example from repo root:

    python native/docker-fabric/rfc.py native/docker-fabric/smoke.rfa -O3 --gpu cuda --budget-mib 1024 --embed-cubin --arch sm_120,sm_86 --portable --emit-plan build/fusion-plan.h --emit-ptx build/fusion-ptx -o build/roots-fusion-aot.exe
    .\build\roots-fusion-aot.exe --info
    .\build\roots-fusion-aot.exe

CUBIN creation requires an NVIDIA CUDA Toolkit ptxas that supports every
requested architecture, but running the result needs only a compatible
driver, not the toolkit. Use --ptxas PATH if the toolkit bin directory is
not found in PATH or CUDA_PATH. Each of the seven modules is assembled
for every requested architecture. Exact device architecture selects an
embedded image; by default unsupported or unloadable images may fall
back to the corresponding PTX module before any computation. --no-portable
requires native images at runtime and does not promise removal of all PTX
strings from the host binary. Logs explicitly identify the image route.
No automatic fallback to RAM. --emit-plan writes the C++ plan initializer;
--emit-ptx writes the actual module sources, including specializations if
enabled. No GPU needed for source or CUBIN compilation.

Compare like-for-like fresh process execution (persistent driver disk cache
is not cleared, so this is not a cold disk-cache experiment):

    python native/docker-fabric/rfc.py native/docker-fabric/smoke.rfa -O3 --gpu cuda --budget-mib 1024 -o build/roots-fusion-ptx.exe
    python native/docker-fabric/benchmark-rfc.py --ptx build/roots-fusion-ptx.exe --cubin build/roots-fusion-aot.exe --repeat 5

The benchmark alternates ordering, requires successful assertions, zero
remaining allocations, equal reported scalar results and actual CUBIN
module loads, and reports process/setup/warm-dispatch medians separately.
For subgraph testing build both variants from graph-smoke.rfa with budget 4.

GPU-free regression (also exercises fused commands in all three dispatch
scopes through the reference backend):

    cmake -S native/docker-fabric -B build/rfc-opt -DROOTS_BACKEND=ram -DROOTS_OPT=3 -DROOTS_PROGRAM=U:/roots-vulkan/native/docker-fabric/rfc-affine-smoke.rfa -DROOTS_BUDGET_MIB=4
    cmake --build build/rfc-opt --config Release
    ctest --test-dir build/rfc-opt -C Release --output-on-failure

Adjust the absolute source path to your checkout. The O0/O3 compilation
contract is included in the regular CTest suite. Windows and Linux
hardware CUBIN qualification remains separate from GPU-free CI.

## RFC 0.3: native libraries, resident contexts and graph fusion

A compiled RFA program may now be built as a Windows DLL and matching MSVC
import library, or Linux shared object. The same validated plan and optional
CUBIN images are linked into the library. The versioned C ABI is declared in
rfc-library.h; it uses opaque context handles, explicit caller-owned buffers
and integer statuses, not C++ object layouts or cross-CRT allocation.

    python native/docker-fabric/rfc.py native/docker-fabric/rfc-resident-smoke.rfa -O3 --gpu cuda --budget-mib 4 --embed-cubin --arch sm_120,sm_86 --library -o build/roots-resident.dll

On Windows this also produces roots-resident.lib. The name is chosen at link
time so the import library references the correct DLL. The files are published
separately, not as an atomic pair. On Linux choose a .so output instead.

Library-only source may declare a prefix of named, contiguous persistent
parameters with param NAME MIB. They are allocated and zero-initialized once
per context, count against the full budget for its entire lifetime, and
remain allocated after the corresponding free instruction (which ends the
program's logical access). Explicit upload/download through the ABI lets an
application retain data across invocations. Parameter names cannot be reused;
ordinary alloc/free and the register bank remain per-invocation. One context
also retains the CUDA context, cached modules, graph streams/events and
provider scratch. No automatic sharing between DLLs/contexts. CUDA current
context is restored after driver calls using the context stack.

The library returns scalar values in source return-instruction order.
rfc_context_run validates the output capacity before any mutation; the
last log may be copied into caller-provided storage. Calls on a handle are
serialized; destroy requires the caller to stop concurrent calls first.
A failed execution or driver transfer poisons the handle because its
resident parameters may be partially modified. Destroy and recreate it;
there is no automatic retry or rollback. The ABI does not expose GPU pointers.

At -O3 adjacent constant-affine operations on exactly the same byte span
inside one graph are algebraically composed. A fill followed immediately by
an affine operation on that identical span can become a single fill. No
observer, reduction, register dependency, lifecycle operation or assertion
is crossed. Graph stage numbers and source line attribution are preserved
where possible; empty intermediate stages disappear. The original expanded
instruction count and removed command/stage counts remain available for
inspection. Arbitrary graph-wide kernel fusion, CUDA Graph capture/replay
and native CPU lowering are not implemented.

Hardware qualification on Windows from the repo root:

    cmake -S native/docker-fabric -B build/rfc03-cuda -DROOTS_LIBRARY_ONLY=ON -DROOTS_PROGRAM=rfc-resident-smoke.rfa -DROOTS_BACKEND=cuda -DROOTS_CUBIN_ARCH=sm_120,sm_86 -DROOTS_OPT=3 -DROOTS_TEST_CUDA=ON
    cmake --build build/rfc03-cuda --config Release
    ctest --test-dir build/rfc03-cuda -C Release --output-on-failure
    .\build\rfc03-cuda\Release\rfc-library-check.exe resident

For the GPU-free counterpart, use a fresh build directory, ROOTS_BACKEND=ram
and omit ROOTS_CUBIN_ARCH and ROOTS_TEST_CUDA. The test uploads 5 into the
first word of a 1 MiB zeroed parameter, invokes the same library context
three times, checks the complete reduction and first word after every
invocation, verifies bounds rejection and retained byte accounting, then
destroys the context. Expected first-word sequence: 17, 41, 89. The O3 plan
reduces three pointwise stages to one, followed by a reduction. Use O2 in
a separate build directory to compare the unfused graph route.

C ABI use from C++: include rfc-library.h, link the generated import library,
call rfc_context_create, rfc_parameter_write, rfc_context_run,
rfc_parameter_read, then rfc_context_destroy. In C# the same exports may
be called using P/Invoke (cdecl, IntPtr handles, fixed-width integers).

### RFC 0.3 continued: stable CUDA Graph replay and direct x64 lowering

Library contexts keep the private 512-byte register bank resident when
the original allocation budget permits it. The reported retained_bytes
continues to mean user payload, while the execution log separately reports
persistent_register_bytes. The compiler keeps original peak accounting
conservative; a tight temporary-allocation plan can use the legacy bank.

The CUDA provider has a one-entry cache for stable library graphs. All
payload spans must be resident parameters; register graphs also require
the persistent bank. Every invocation validates ranges and binding
identities, reconstructs the host descriptor table, and compares it with
the cached descriptor bytes, stage geometry, register bank and zero mask.
On a hit no descriptor upload is needed. On a miss the previous graph
executable is destroyed and a new table is uploaded before capture.
CUDA stream capture records the reduction resets and graph kernels,
not transfers from temporary host pointers. One graph launch and one
completion wait replay the captured sequence. Register readback remains
synchronous and the kernel_launches field is the number of logical kernel
nodes; graph_launches is the count of actual graph-launch API calls.
Missing graph driver entry points use normal stream dispatch, while
execution/capture errors fail closed. No replay across changing native
addresses, no multi-entry graph cache, and no general device-wide capture.

To compare the same library in a fresh process, use:
- ROOTS_RFC_DISABLE_PERSISTENT_BANK=1 (legacy bank)
- ROOTS_RFC_DISABLE_REPLAY=1 (no graph replay or descriptor cache)
- ROOTS_RFC_DISABLE_CAPTURE=1 (descriptor cache, normal stream launch)
- ROOTS_RFC_REQUIRE_REPLAY=1 (test fails unless all warm calls replay)

The library checker accepts an iteration count, verifies the full
reduction on every invocation with exact modulo-u32 arithmetic, checks
selected first words, and reports cold, warm median, p95 and minimum
latency, plus cache hit counts:

    .\build\rfc03-cuda\Release\rfc-library-check.exe resident 10000

For the existing CUDA build, reconfigure with fully quoted -D arguments
on PowerShell and rebuild. CTest requires real replay when CUDA hardware
qualification is enabled for the resident program.

At -O3, validated affine identity commands and adjacent exact overwritten
stores are eliminated, without crossing a check, reduction, register
observer, differing graph/batch scope, or lifecycle operation. Source
expanded counts remain intact; dead_commands_removed is reported separately
from graph_commands_removed. This is a conservative local elimination pass,
not full dataflow liveness analysis.

For RAM builds at -O2 and -O3 on supported x86-64 toolchains, rfc-plan now
encodes actual x64 instruction bytes for each constant affine loop (Win64
or System V ABI). MASM or GNU assembler packages those bytes in the normal
read-execute text section; there is no runtime code emission or executable
heap. The executor calls the linked functions on validated uint32 chunks.
The emitted code is scalar, leaf-only and uses no stack or callee-saved
registers. All orchestration, allocation, reduction and non-affine CPU
operations still use the reference runtime. ROOTS_NATIVE_CPU=OFF restores
the generic RAM path. This is the initial direct machine-code backend,
not a general CPU optimizer and not necessarily faster than a vectorizing
C++ compiler yet. Inspect rfc-cpu.asm (Windows) or rfc-cpu.S (Linux) in the
build directory and cpu_lowering=x64_aot in execution logs.

For a GPU-free native CPU acceptance test:

    cmake -S native/docker-fabric -B build/rfc03-cpu "-DROOTS_LIBRARY_ONLY=ON" "-DROOTS_PROGRAM=rfc-resident-smoke.rfa" "-DROOTS_BACKEND=ram" "-DROOTS_OPT=3"
    cmake --build build/rfc03-cpu --config Release
    ctest --test-dir build/rfc03-cpu -C Release --output-on-failure
    .\build\rfc03-cpu\Release\rfc-library-check.exe resident

This exercises the same fused affine function on CPU, with repeated
resident buffer mutation and exact return parity. On supported x64
toolchains the test requires the direct native entry point to execute.

## RFC 0.4: direct RAM, AVX2 and single-pass affine reductions

RAM backing now consists of actual uint32_t storage with exact logical
byte bounds. Ordinary byte reads, writes and overlapping copies remain
supported, including non-word-sized allocations. Typed arithmetic obtains
an aligned, bounded word pointer only while inside the fabric lock and
only from the RAM allocation provider. No pointer escapes the callback.
The direct path covers fill, affine, sum and resident-register arithmetic.
Non-RAM backing and the staging A/B mode retain the bounded chunk path.

The native CPU emitter generates scalar and AVX2 affine entries, AVX2
unsigned u64 sum entries, and specialized affine+sum entries for marked
pairs. It directly emits instruction bytes linked into normal executable
text. AVX2 processes eight u32 words per iteration, widens both vector
halves to u64 before accumulating, and handles residual words without
overreading. CPUID and OS extended-state checks gate AVX2 execution;
scalar/generic fallback remains available. The C++ runtime is still
responsible for allocation, ownership, dispatch and non-specialized
operations. AVX-512 and multi-core scheduling are not part of this change.

At -O3 the compiler marks adjacent exec / reduce_reg commands in the
same graph with identical object, offset, extent and descriptor geometry,
each occupying its own stage. Both commands remain in the compiled plan
and dependency model for safe fallback. RAM can mutate and sum in one
pass; CUDA emits a single graph-stage opcode that performs the affine
operation and accumulates each transformed word before block reduction.
The private register slot is reset as usual and the descriptor cache /
CUDA Graph replay support the fused opcode. No intermediate observer is
crossed, no approximate reduction is introduced, and no global sync is
needed inside the fused kernel. CPU fallback on older systems can execute
the separate scalar native affine and generic reduction. The unfused
paths remain available. CUDA serial dispatch remains unfused.

The qualified resident fixture should now emit one affine_reduce_pairs
marker, four native CPU entries on a supported x64 RAM build (scalar
affine, AVX2 affine, AVX2 fused and AVX2 sum), and one fused GPU stage.
Expected structural reduction on this fixture: 3 to 2 logical payload
accesses per word; two CUDA kernel nodes to one. This is not a claim about
measured DRAM traffic or speedup.

Rebuild the existing CPU and CUDA resident configurations:

    cmake --build build/rfc03-cpu --config Release
    ctest --test-dir build/rfc03-cpu -C Release --output-on-failure
    cmake --build build/rfc03-cuda --config Release
    ctest --test-dir build/rfc03-cuda -C Release --output-on-failure

The native-cpu-code-contract test executes the linked generated functions
at zero, short, vector-sized and non-vector-sized counts, with unaligned
vector addresses, high-bit words and sentinel boundaries. Resident tests
compare fused and unfused results, including staged scalar fallback.
CUDA hardware CTest requires actual fusion at O3 and actual warm graph
replay; it also tests the unfused route. Use absolute ROOTS_PROGRAM paths
if setting up a fresh build.

Run the controlled same-program benchmark (AVX2-capable CPU required):

    python native/docker-fabric/benchmark-rfc04.py --cpu build/rfc03-cpu/Release/rfc-library-check.exe --cuda build/rfc03-cuda/Release/rfc-library-check.exe --iterations 10000

Each mode starts a fresh process and verifies the complete reduction at
every invocation. The generic C++ baseline can benefit from the host
compiler's own optimizations; no specific auto-vectorization is assumed.
Reported times exclude checker-side extra reads/log copying. It reports
cold, warm median, p95, minimum, route hit counts and per-backend speedup.
Sequential modes are not randomized; rerun for cross-run variation.

Individual controls:
- ROOTS_RFC_CPU_MODE=auto (default), scalar, generic or avx2.
  avx2 requires hardware/OS support; actual generated-code use is reported.
- ROOTS_RFC_DISABLE_CPU_DIRECT=1: use bounded scratch buffers.
- ROOTS_RFC_DISABLE_AFFINE_REDUCE=1: execute separate commands.
- ROOTS_RFC_REQUIRE_AVX2=1: checker requires AVX2 every call.
- ROOTS_RFC_REQUIRE_FUSION=1: checker requires fusion every call.
- Existing capture/replay/persistent-bank A/B switches still apply.
- ROOTS_RFC_REQUIRE_UNFUSED=1: checker rejects unexpected fusion.

The benchmark includes scalar staged, scalar direct, generic direct
unfused/fused, AVX2 direct unfused/fused and both CUDA descriptor/replay
strategies with fusion disabled/enabled. CPU/GPU placement remains explicit.
GPU readback coalescing, adaptive routing, multi-entry replay, parallel
CPU scheduling, AVX-512 and the separate Q4_K paired decode project are
future work rather than implied by this compiler change.

## RFC 0.5 (first half): integrated scalar retrieval and prepared resident plans

CUDA library graph execution can now enqueue copies of requested graph-defined
registers to a dedicated 512-byte region in the context-owned pinned graph
buffer. Adjacent requested slots are grouped into one async DtoH operation;
nonadjacent slots use separate copy nodes on the same stream. The transfer
nodes precede the same completion event as the kernels. Capture includes the
copy nodes, and the replay key includes the readback mask. No asynchronous
pointer to caller memory is captured. Duplicate observations reuse the
completed host snapshot. Registers produced by an earlier graph, or observed
only after additional computational commands, use the existing synchronous
route. The public call remains synchronous and all source assertions are
checked before results are published.

The library context also prepares eligible plans at creation. Initially
admitted programs have a prefix of resident parameter declarations, exactly
one graph over those parameters (with affine, fill, reduce, register-affine
and register-add operations), and a terminal suffix of parameter frees,
register checks and returns. A persistent private register bank is required.
Temporary allocations, publications, multiple graphs, other operations and
the CUDA serial compatibility route fall back to the existing interpreter.
There is no retry after a partially executed plan fails.

The prepared route caches resolved logical bindings, CPU operation sequences
and coefficients, graph stages and return/check ordering. CPU execution
holds the fabric lock across the complete sequence, uses existing direct
RAM/SIMD/fusion functions, and commits private register values to the bank.
The CUDA provider caches validated descriptor geometry and stage hazards
after the first invocation. Every subsequent call still resolves allocation
registrations under lock, checks the actual span identity, range, access
mode, CUDA context and immutable stage descriptions, and revalidates on a
mismatch. No host allocation pointer survives the callback. Native binding
scratch and result-vector capacity are reused. Prepared execution emits a
compact diagnostic summary rather than per-command interpreter timing;
it still checks source assertions, output count and allocation accounting.
The public C ABI is unchanged.

New controls (choose before creating a context):
- ROOTS_RFC_DISABLE_PREPARED_PLAN=1: use the interpreter.
- ROOTS_RFC_DISABLE_ASYNC_READBACK=1: retain separate synchronous scalar
  retrieval, including on a prepared graph.
- ROOTS_RFC_REQUIRE_PREPARED=1 / ROOTS_RFC_REQUIRE_INTERPRETED=1: checker
  requires the corresponding route.
- ROOTS_RFC_REQUIRE_ASYNC_READBACK=1 / ROOTS_RFC_REQUIRE_SYNC_READBACK=1:
  checker requires the corresponding retrieval route.
- ROOTS_RFC_REQUIRE_HOST_VALIDATION=1: checker requires every warm CUDA
  invocation to hit the host validation cache.

Rebuild both existing resident configurations and run CTest. At O3 the
CUDA resident test requires prepared execution, actual fused graph replay,
async scalar retrieval and warm host validation hits. Additional tests
exercise the interpreted and synchronous combinations. The CPU resident
test requires a prepared plan, with a separate interpreted parity test.
The separate rfc-prepared-smoke.rfa fixture checks noncontiguous scalar
slots (16 bytes total), duplicate output ordering, changing parameters,
failed assertion output isolation and context poisoning on both backends.

    cmake --build build/rfc03-cpu --config Release
    ctest --test-dir build/rfc03-cpu -C Release --output-on-failure
    cmake --build build/rfc03-cuda --config Release
    ctest --test-dir build/rfc03-cuda -C Release --output-on-failure

    python native/docker-fabric/benchmark-rfc05.py --cpu build/rfc03-cpu/Release/rfc-library-check.exe --cuda build/rfc03-cuda/Release/rfc-library-check.exe --iterations 10000 --repeat 3

The benchmark uses two CPU routes and eight CUDA combinations (prepared/
interpreted, async/sync, descriptor cache/replay), reversing trial order
on alternate repeats. Each process verifies the complete numerical result
on every call and enforces actual route counters. Timing includes compact
logging on prepared routes, so the measured benefit is the combined
host-dispatch and diagnostic-overhead change. The previous RFC 0.4
benchmark explicitly disables both new features to retain its baseline.

To qualify the multi-result CUDA fixture separately on Windows PowerShell:

    cmake -S native/docker-fabric -B build/rfc05-multi-cuda "-DROOTS_LIBRARY_ONLY=ON" "-DROOTS_PROGRAM:FILEPATH=U:/roots-vulkan/native/docker-fabric/rfc-prepared-smoke.rfa" "-DROOTS_BACKEND=cuda" "-DROOTS_CUBIN_ARCH=sm_120" "-DROOTS_OPT=3" "-DROOTS_TEST_CUDA=ON"
    cmake --build build/rfc05-multi-cuda --config Release
    ctest --test-dir build/rfc05-multi-cuda -C Release --output-on-failure

The initial target is a single synchronization boundary for terminal
graph-produced scalar observations, zero warm descriptor uploads and
no repeated source lifecycle interpretation on eligible plans. This is
not general asynchronous invocation, automatic device placement, a
persistent worker pool or batching; those remain separate future work.


## Fabric video tuner

The Linux Docker owner can opt into a same-UID, read-only RFW1 snapshot
protocol by setting ROOTS_FABRIC_WATCH=1. Without this switch the owner
rejects watch requests. It enumerates only named, initialized, published
Fabric allocations. Snapshot reads are coherent at serial job boundaries
and bounded to 8 MiB; multipart packets carry a single generation.
A stable publication instance prevents accidental reuse after destroy and
republish. Recent committed lease ranges and commit counts provide write
hints, not a guarantee that those bytes changed. No arbitrary native
pointer access, other-process VRAM access, or graphics resource import.

Run the viewer outside the container, e.g. in WSL with WSLg:

    sudo apt install python3-opencv python3-numpy ffmpeg
    python3 native/docker-fabric/fabric-video.py "$sock/owner.sock"

The initial bounded scan probes up to 64 chunks (64 KiB each) across up to
16 publications, prioritizing recent commit hints and several offsets.
It resamples up to 16 leading chunks to reward observed byte differences.
It recognizes candidate JPEG, PNG, Annex-B H.264/HEVC, MPEG-TS and MP4
signatures, and scores common linear raw pixel layouts (BGRA, RGBA,
BGR24, RGB24, NV12, YUV420P and grayscale). Raw geometry is a heuristic,
not a reliable format identification. Candidate compressed data must
contain usable decoder headers and frame data. FFmpeg produces a bounded
preview from up to 12 decoded frames per snapshot, not an uninterrupted
bitstream decoder. No audio or complete stream reconstruction is implied.

Left/Right (A/D) tunes to another candidate region/offset; Up/Down (W/S)
changes the interpretation of that chunk; R rescans, Space pauses, Q
or Escape quits. The viewer displays decoded pixels, never a hex dump.
The default is five snapshots per second, skipping unchanged publication
generations. --fps accepts 1..15. --name NAME prioritizes a publication,
--offset BYTE_OFFSET prioritizes a particular chunk of that publication,
--layout WIDTHxHEIGHT:FORMAT overrides the raw pixel geometry, and
--scan-only lists candidate channels without a window.

    python3 native/docker-fabric/fabric-video.py "$sock/owner.sock" \
      --name video_demo --offset 0 --layout 256x256:bgra

The optional snapshot path copies selected pixels to host memory for the
viewer. A 1920x1080 BGRA frame fits the 8 MiB cap; larger frames, padded
rows, tiled or compressed GPU textures and external application resources
need producer metadata or an explicit supported export/import route.
Intermediate uncommitted states are intentionally invisible. Sampling
can miss rapid changes or video located outside the probed offsets.
The viewer never reads unrelated applications or scans physical VRAM.

Qualification with a fresh owner enabled for watch:

    ROOTS_DOCKER_SUDO=1 bash native/docker-fabric/qualify-video-watch.sh \
      roots-fabric:video "$sock"

The headless test verifies same-generation snapshots, cross-segment and
multi-packet reads, stale-generation rejection, committed write hints,
and basic video signatures. A separate synthetic moving test card is
available (it remains published after Ctrl-C):

    ROOTS_DOCKER_SUDO=1 bash native/docker-fabric/video-demo.sh \
      roots-fabric:video "$sock"

Actual external video requires a producer publishing a decoded frame or
a coherent compressed video buffer. GUI and decoder hardware qualification
remain separate from the headless protocol test.


### Native Windows video window

No WSL, Docker, Python, OpenCV or FFmpeg is required for the basic
Windows viewer. Build the owner, submit client and Win32 GDI viewer
with Visual Studio 2022 and CMake:

    cmake -S native/docker-fabric -B build/fabric-video -G "Visual Studio 17 2022" -A x64
    cmake --build build/fabric-video --config Release --target fabric-run fabric-submit fabric-video

In a first PowerShell terminal, start a native owner. The pipe name
is a short identifier, not a filesystem path:

    $env:ROOTS_FABRIC_WATCH = "1"
    .\build\fabric-video\Release\fabric-run.exe --serve video 1024

Add --ram for the CPU reference. In another terminal:

    .\build\fabric-video\Release\fabric-video.exe video

Use Left/Right to tune channels, Up/Down to try alternative layouts,
R to rescan, Space to pause and Q to quit. The optional --scan-only
argument prints candidate descriptions. Scanning and snapshot reads
run on a worker thread; the native window paints decoded pixels using
GDI. Windows Imaging Component decodes JPEG/PNG images. Linear BGRA,
RGBA, RGB/BGR, NV12, I420 and grayscale are rendered directly.
The Windows implementation does not yet decode H.264/H.265 or
container streams. It scans up to 64 probes, ranks candidate layouts
and uses committed write hints to prioritize active publications;
format guesses are not authoritative. Polling skips unchanged versions.

To test without an external producer, run in another PowerShell:

    .\native\docker-fabric\video-demo.ps1 -SubmitExe .\build\fabric-video\Release\fabric-submit.exe

This publishes a synthetic 512x512 BGRA test card and updates its first
stripe. Press R to rescan. The buffer stays published when updates stop.
The tuner only accesses initialized, committed Fabric publications from
the explicitly selected owner. It does not enumerate arbitrary Windows
application memory, physical VRAM or unregistered graphics surfaces.

Windows IPC uses a current-user-only local named pipe with remote
clients rejected and client-side owner SID verification. Bounded
overlapped reads/writes and an acknowledgment before disconnect protect
the serial owner from incomplete replies. This is not a cross-tenant
security boundary. As on Linux, watch is opt-in.


### Preview existing visible desktop motion on Windows

    fabric-video.exe --desktop [--output N]

This explicit mode uses DXGI Desktop Duplication and a D3D11 staging
texture, with automatic motion-region discovery and Left/Right tuning.
It uses actual visible frames, not the synthetic CUDA fixture or
arbitrary application VRAM. No owner or pipe is needed. Press R to
rescan while video plays; move the tuner away from the video to avoid
the self-exclusion mask. Protected content stays masked.


### VLC-backed source tuner (Windows)

Install the official 64-bit VLC 3.x desktop distribution. No SDK or
import library is needed: the tuner dynamically loads libvlc.dll from
the trusted VLC installation directory, checks the 3.x ABI and resolves
its media/player APIs. Other preview modes do not load VLC.

    fabric-video.exe --vlc-check
    fabric-video.exe --stream "R:\videos\sample.mp4"
    fabric-video.exe --stream "http://127.0.0.1:8090/stream" --stream "R:\videos\sample.mp4"

Optional --vlc-dir "C:\Program Files\VideoLAN\VLC" selects the trusted
installation directory. The default is ProgramFiles\VideoLAN\VLC.
File paths use the Windows process's narrow command-line encoding in
this initial implementation; network URLs should be ASCII/percent
encoded. VLC accepts supported HTTP(S), RTSP(S), UDP and RTP URLs.
Only explicitly selected sources are opened; there is no automatic
network discovery or interception of application streams.

LibVLC demultiplexes, decodes and renders the selected media in a
native child HWND. It handles the media's aspect ratio and codec
format; this path does not guess raw layout, perform CUDA readback
or claim hardware acceleration. Audio is disabled for preview.
Only one selected source plays at a time; channel switches stop and
reopen the source, so they may incur buffering. Left/Right tunes
with wraparound; click the parent status strip for keyboard focus
if the video child has it. Previous/Next buttons are also available.
R reconnects, Space requests pause/resume (where supported), Q/Escape
closes. The decoder is stopped before its target HWND is destroyed.
Local media can be previewed directly, or use VLC's documented stream
output to publish a stream you control at an explicit URL.

The desktop capture mode is still separate: it previews visible
motion and excludes the tuner window from capture where supported.
Neither mode acquires private application VRAM or protected media
by bypassing OS/decoder restrictions.


### GPU-only CUDA/OpenGL texture preview

The separate Windows executable does not link D3D11/DXGI, VLC or the
GDI pixel rendering path. Configure the memory-fabric CUDA driver build:

    cmake -S native/memory-fabric -B build/memory-fabric -DROOTS_MEMORY_FABRIC_CUDA_DRIVER=ON
    cmake --build build/memory-fabric --config Release --target fabric-video-gl
    .\build\memory-fabric\Release\fabric-video-gl.exe

Or configure the docker-fabric CMake project with
-DROOTS_VIDEO_CUDA_PREVIEW=ON and build the same target.
This requires a desktop OpenGL context backed by a CUDA-capable NVIDIA
GPU. The executable queries that context with cuGLGetDevices and uses
the matching device, not an arbitrary CUDA ordinal. If it reports no
CUDA device, select the NVIDIA high-performance GPU for the executable
in Windows graphics settings and reopen it.

Three owned, GPU-generated animated sources are used for qualification:
512x512 RGBA (direct), 640x480 BGRA (GPU channel swap), and 1280x720
tightly packed NV12 (GPU BT.601 limited-range conversion to RGBA).
The source ranges are owned and bounds-checked using cuMemGetAddressRange.
Each source has a persistent registered OpenGL RGBA8 texture.
The conversion is optional for RGBA, and conversion scratch is device
memory. CUDA maps the texture, performs cuMemcpy2DAsync from the
device allocation to the mapped CUarray, unmaps it, retires the stream,
and OpenGL presents the texture. No frame pixels are generated on,
uploaded from, or read back to CPU memory by this preview path.
The host only submits commands and handles the window.

Left/Right changes channels with wraparound, Space pauses, Q/Escape
closes. The title shows the selected source VA, dimensions, format and
copy-event throughput. To run a bounded interactive qualification:

    .\build\memory-fabric\Release\fabric-video-gl.exe --frames 90

This automatically presents 30 frames per source and reports the
number of frames, channels presented, texture copy bytes, CUDA event
copy interval and wall time. Event throughput excludes source generation,
pixel conversion and presentation; it is not a physical bus counter.
This is visual/interop qualification, not byte-for-byte display readback.
No existing third-party allocations are acquired; addresses are valid
only for the lifetime of these owned allocations. Arbitrary external
addresses and unknown tiled/padded/protected textures are not supported.
There is no automatic desktop or VLC fallback.


#### Pitched planes and alternating textures (GPU-only preview v2)

The default qualification now deliberately uses nonzero source-plane
offsets, padded pitches and a disjoint NV12 UV plane with its own pitch.
The owned descriptor validates each active row extent against the actual
allocation, rejects overlapping planes and malformed geometry, and
keeps allocation identity and lifetime separate from pixel metadata.
CUDA generation and conversion honor these pitches. RGBA uses a direct
2D GPU-to-array copy; BGRA/NV12 use a GPU-only conversion scratch buffer.
NV12 remains BT.601 limited range, not an inferred color space. The
descriptor describes linear planes, not arbitrary tiled surfaces.

Two persistent registered textures per channel alternate by default;
--single-buffer reuses one for comparison. The stream still retires
before a texture is presented: alternating storage alone is not proof
of concurrent conversion/copy/presentation. No frame pixels cross the
CPU. --tight restores the original tightly packed layout for comparison.
--uncapped removes the application's 16 ms pacing and sleep in the
active loop, but does not disable driver/display vertical sync.

    cmake --build build/memory-fabric --config Release --target fabric-video-gl gpu-video-layout-check
    ctest --test-dir build/memory-fabric -C Release -R gpu-video-layout-contract -V
    .\build\memory-fabric\Release\fabric-video-gl.exe --frames 90
    .\build\memory-fabric\Release\fabric-video-gl.exe --frames 90 --single-buffer
    .\build\memory-fabric\Release\fabric-video-gl.exe --frames 90 --tight --single-buffer
    .\build\memory-fabric\Release\fabric-video-gl.exe --frames 90 --uncapped

Compare per-channel generation, conversion and copy CUDA event times,
host map/unmap call time, synchronization wait, total update and
presentation-call times. The host subintervals are included in
host_update_ms; GPU timings and host timings overlap and must not
be added together. Present time includes draw/SwapBuffers calls, not
actual panel scanout. These measurements distinguish pacing and
synchronization from texture-copy bandwidth.

The portable geometry contract tests invalid plane bounds, alignment,
overlap and odd NV12 dimensions. Windows interoperability, pitched
texture copy and visual correctness require hardware qualification.
No arbitrary external addresses, acquisition of private video
allocations, GPU-side content discovery, or Vulkan backend are added
by this change.


#### Actual shared GPU video frames (RGV1)

The GPU-only OpenGL viewer accepts a cooperative producer's manifest:
fabric-video-gl.exe --shared video.rgv
Repeat --shared for up to eight explicitly selected channels. The
viewer imports the named dedicated opaque Win32 external memory and
two binary semaphores, verifies the CUDA/Vulkan device UUID, validates
plane extents and maps the exported linear buffer. The producer
releases queue ownership and completes its ready semaphore signal
before setting a local Win32 event. The viewer polls that event,
waits on the GPU semaphore, copies/converts the frame into its existing
GL texture, signals the done semaphore and completes the CUDA stream
before acknowledging the producer. A single viewer mutex protects
the handoff. The producer must be trusted and implement this protocol;
do not use manifests from untrusted sources. Objects are local to
the Windows session, with the publisher's default security attributes.
The consumer never writes the input buffer. Left/Right switches
sources, Space pauses, Q exits. Unselected producers wait for their
frame to be consumed; restart a producer after an interrupted handoff.
NV12 assumes BT.601 limited-range metadata.

For qualification with real content, build the optional Vulkan publisher:

    cmake -S native/memory-fabric -B build/memory-fabric -DROOTS_MEMORY_FABRIC_CUDA_DRIVER=ON -DROOTS_MEMORY_FABRIC_VULKAN=ON
    cmake --build build/memory-fabric --config Release --target fabric-video-gl fabric-video-publish shared-video-frame-check
    ctest --test-dir build/memory-fabric -C Release -R shared-video-frame-contract -V

In terminal one, with FFmpeg on PATH, select a real video you may play:

    cmd /c 'ffmpeg -hide_banner -loglevel error -re -i "R:\videos\sample.mp4" -an -vf scale=1280:720 -pix_fmt rgba -f rawvideo - | build\memory-fabric\Release\fabric-video-publish.exe clip 1280 720 clip.rgv'

After the publisher reports the manifest, run in terminal two:

    .\build\memory-fabric\Release\fabric-video-gl.exe --shared clip.rgv

Or supply a raw RGBA file as the publisher's fifth argument rather
than piping stdin. Use different unique names and manifest paths
for multiple producers. The publisher selects the first NVIDIA Vulkan
device supporting the required export extensions. It waits up to 120 s
for each frame acknowledgement. The preview freezes the last frame
on normal publisher exit. The sample publisher uploads decoded CPU
frames to GPU memory; the viewer does no host pixel upload/readback.
A GPU-native producer can instead fill and export its own buffer
under the same protocol, without the sample upload path. The manifest
RGV1 line is: magic, share name, lowercase 32-digit device UUID, format,
width, height, logical buffer bytes, plane0 offset, plane0 pitch,
plane1 offset, plane1 pitch, exported memory allocation bytes, 1
(dedicated). All numbers decimal. The shared mapping has its own
CUDA VA, not the producer's address. This does not discover or read
private application VRAM, nor intercept another application's video.
Native external-memory/semaphore interoperability and publisher
playback still need Windows GPU qualification.


#### Automatic GPU video channel discovery

A publisher now registers its explicitly exported GPU buffer automatically
in %LOCALAPPDATA%\Roots\VideoSources. A registration includes the
validated RGV1 descriptor, producer process ID and creation timestamp.
Registration is atomic and removed when the publisher exits normally.
The viewer ignores malformed records, dead producers and PID reuse.
The process query is limited to identity and liveness; it never reads
the process's address space. The catalog is intended for trusted,
cooperative producers in the current Windows user session.

    cmake --build build/memory-fabric --config Release --target fabric-video-gl fabric-video-publish video-source-registry-check
    ctest --test-dir build/memory-fabric -C Release -R video-source-registry-contract -V

Start the viewer without specifying a manifest:

    .\build\memory-fabric\Release\fabric-video-gl.exe

The viewer can be opened before or after the publishers. The default
mode and explicit --discover refresh the catalog every 750 ms, import
up to eight compatible sources, preserve the selected source across
catalog changes, and remove disconnected sources. Press R to refresh
immediately. Left/Right select the source, Space freezes the preview,
Q/Escape exits. The title displays the actual imported address, format,
resolution, source name and frame-arrival count. LIVE refers to recent
frame arrivals, not image-motion classification. Unselected and paused
sources have their handoff semaphores acknowledged without reading or
copying their pixels, preventing the discovery viewer from stalling
them. The selected source is rendered using the existing GPU-only
texture-copy path. No DirectX or desktop capture is used.

    .\build\memory-fabric\Release\fabric-video-gl.exe --list-sources

The explicit --shared manifest mode remains available. --frames N and
--demo retain the synthetic qualification modes; a bare invocation no
longer produces synthetic frames. Publisher processes built before
this change must be restarted with the updated registration support.
Independent GPU-native producers can use video_registration with an
RGV1 export and the existing ready/done protocol. This discovers
published GPU buffers, not private allocations of unrelated apps.
Chrome/VLC or other independent applications must explicitly export
a supported resource to appear in this catalog. Windows build, live
source switching and registry lifecycle qualification are pending.
