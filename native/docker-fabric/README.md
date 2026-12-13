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
