# Compressed executable fabric: CPU and addressable DMA endpoints

Status: architecture + deterministic route-selection reference. Not a new
DMA driver, SIMD backend, or measured physical path.

## Contract

Use peer-dma/transfer-address.h for endpoint, registration, generation,
logical offset and permissions. Fabric owners retain registration, ranges,
producer completion and consumer leases. Never accept arbitrary physical
addresses, PCI BAR values, IOVA or unauthenticated network keys from a
caller. An endpoint describes supported codec operations, alignment, queue
depth, memory budget, NUMA/topology and measured link/kernel costs.

Keep RCP1 (lossless transport), RVQ/RFF1 (dictionary/residual weights)
and RAC1/RAX1 (variable-width affine arithmetic) distinct. Physical
segments carry codec/version, shape, byte ranges, immutable source
identity, checksum, provenance/error metadata and dependency IDs.
Treat encoder error metadata as trusted provenance, not a verified claim
about an unavailable original model. Future package directory supports
64-bit offsets and lengths, aligned independent segments, partial load
and immutable publication; do not wrap an entire 120 GB model in one
current bounded RAX1 or RFF1 record. Validate lengths and integrity
before publication; reserve physical padding and scratch separately.

## CPU fast path

Keep packed weights in ordinary NUMA-local RAM or mapped read-only file
ranges. Pin only bounded reusable DMA staging pools. CPU consumes RVQ
code IDs with activation/codebook lookup tables built once per projection,
shared across row workers; tile rows across persistent threads, preserve
FP32 activation and accumulate safely. For RAC, extract 1..8-bit lane
codes into registers, use U4/U8 specialized paths, AVX2 widened int16
products and int32 partial sums, int64 affine correction and cross-block
accumulation. For VNNI U8-by-S8 dot, subtract 128 from the second unsigned
operand and add 128*sum(first) per block. Avoid saturating intermediate
instructions and prove accumulator bounds; CPUID/OS state selects scalar,
AVX2 or available dot/AMX variants rather than assuming CPU support.
Use exact dyadic/error checks from RAC; compare CPU SIMD against scalar
on every width, partial tails and transforms. Nonlinear and unsupported
operators use the existing FP32/native kernels explicitly.

## Endpoint routes

* Windows NVMe -> registered pinned RAM -> CUDA or Vulkan device memory:
  use existing overlapped reader, alignment-aware range scheduler and
  persistent staging slots. No CPU memcpy between I/O and upload if the
  same buffer is supported by both providers. Never claim direct storage
  DMA from ordinary ReadFile or host mapping.
* Linux -> registered device buffers: use supported cuFile/GDS, DMA-BUF
  exporter/importer or storage provider only when topology, mapping,
  alignment, visibility and actual physical path qualify. Detect and
  account for compatibility/bounce paths.
* GPU A -> GPU B: query direction-specific peer access, qualify actual
  transfer, otherwise use the registered host ring. Prefer computing at
  the weight owner and transferring a small activation.
* NIC -> pinned RAM or qualified registered GPU memory: use an
  authenticated provider, authorized bounded region and completion queue.
  Ordinary Axon/network streams are not automatically RDMA.
* FPGA/NPU/other devices: adapters advertise supported representations
  and operations; no arbitrary device executes CUDA code. Repack only
  when measured benefit exceeds its cost and precision remains valid.

## Route and execution planning

compressed-route-plan.h models explicitly reserved registered ranges
and directional measured links. Shortest serial route includes setup,
queue delay and physical bytes/bandwidth; staging is explicit, not a
hidden bounce. Direct peer routes require the existing mapping,
topology and physical qualification gate. Unknown or unmeasured paths
are excluded. Execution alternatives include all weight/input/output
movements, kernel cost, codec/precision support and caller-provided
reservation admission. Local read lease costs zero transfer. This is
a conservative serial baseline, not a scheduler or bandwidth simulator.

A subsequent compiler should build an event DAG with READ/TRANSFER,
VERIFY/PUBLISH, EXECUTE and RETIRE nodes. Compare compute at the current
owner versus migrate-then-compute, including the location of consumers.
Prefer resident hits; use existing resident-batch planner, RCT Fabric
leases and two-bank expert pipeline. Reuse stable GPU addresses for
capture/replay. Reserve scratch, staging, output, two-bank residency and
registration resources before admission. Independent copy/compute overlap
is permitted only where measured resource contention allows it. On
failure/cancellation stop publication and drain all in-flight work before
unpinning/reusing any region. Immutable clean weights evict without
writeback; dirty output commits only after the consumer fence.

## Initial tuning and qualification

Sweep 1/4/16/64 MiB transfer ranges, depths 1/2/4/8, pinned limits
64/128/256 MiB; use provider-reported alignment. These are starting
parameters, not hardware measurements. Track useful packed bytes,
padding, physical ingress/H2D/D2H/P2P/network bytes, host copies,
CPU cycles, engine idle, queue wait, hot/cold hits, scratch and total
peak allocation, time-to-first-token and steady decode throughput.
Compare CPU scalar/SIMD, fully resident GPU, staged serial/double-bank,
and genuinely qualified direct routes. Test guard bytes, stale handles,
cancellation, partial failures and budget exhaustion. Compare decoded
quality on held-out real activations and tokens. No model or raw tensor
artifact leaves the machine in qualification.

Capacity and throughput must be evaluated separately: if a token needs
B bytes of uncached packed weights from a link of sustained bandwidth W,
W/B tokens/s is a transfer-only upper bound. All-active dense models
cannot hide an entire uncached working set through a small VRAM window;
MoE expert reuse, RAM execution and per-layer placement reduce exposed
traffic. Do not extrapolate one Spark layer's compression ratio or
quality to a full DeepSeek model.

## References

- CUDA Driver API peer context access:
  https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__PEER__ACCESS.html
- GDS requirements and compatibility modes:
  https://docs.nvidia.com/gpudirect-storage/o-direct-guide/gpudirect-storage-requirements.html
- Linux DMA-BUF synchronization:
  https://docs.kernel.org/driver-api/dma-buf.html
- Windows unbuffered I/O alignment:
  https://learn.microsoft.com/windows/win32/fileio/file-buffering

## Real MoE routes (local worker)

A focused owner-only workflow discovers GGUF MoE metadata in R:/models/llm,
R:/models and a bounded R: traversal, or uses ROOTS_LLAMA_MOE if configured.
It selects the smallest eligible single-file MoE with a conservative
physical RAM limit (60% available minus 2 GiB, capped at 64 GiB).
Stock CPU-only capture uses the pinned llama probe and five fixed prompts.
Actual selected expert IDs are compared across observed named expert
projections before grouped replay; an inconsistent grouping rejects.
Per-layer expert sizes sum the observed GGML packed expert strides.
Shared/non-routed weights, workspace and KV are not included.
The original probe is changed only for route capture, but its source hash
will invalidate the old preferred RFF1 cache on the next preferred build.

The replay compares GPU-demand LRU, cost-selected CPU/GPU placement and
causal prior-token prefetch with 2/4/8 GiB GPU expert-cache scenarios
and 16 GiB RAM. Immutable GPU eviction does not write back. Speculation
does not evict demand residents. Actual source strides and router IDs are
used; bandwidth, effective kernel rates and activation sizes are explicitly
assumed scenario inputs. Serial modeled times are not observed inference
latencies. This does not yet dispatch live compressed expert execution.
No model is downloaded or modified, and temporary route traces remain local.

## CPU arithmetic implementation

roots-affine-cpu is a reusable scalar/AVX2 library. The isolated AVX2
translation unit is dispatched only after CPU/OS AVX state qualification.
U8 and U4 full register tiles use direct SIMD loads/unpacking; other
widths and tails use the shared decoder in 32-byte stack tiles.
Unsigned lanes widen to int16 before exact int32 multiply-add; block
sums and affine correction retain the existing checked int64 semantics.
Rows can be statically partitioned over 1..64 workers. Threads are
created per call in this first implementation, not a persistent pool.
The test sweeps all 81 pairs of widths including constants and tails,
negative transforms and overflow rejection, and measures 1024x4096
matvec scalar, SIMD and four-worker throughput. The route planner
chooses among these measured local CPU alternatives. No GPU timing
or physical DMA is inferred from this CPU fixture. VNNI, AMX, RVQ
vectorization and live MoE placement remain follow-on work.

## Chunked completion-dependent route planning

A movement can now bind logical source/destination offsets within a
registered region. The optional relay mask restricts a path to its
explicitly reserved slot. The pipeline planner splits an immutable source
into bounded chunks and tries up to eight disjoint ring slots per chunk.
It constructs transfer-hop, verify/publish and execution events with
explicit dependencies on the preceding hop, each shared resource and
the previous slot consumer. Ordered execution is retained for output
accumulation. Per-edge resource IDs model shared disk and PCIe contention.
An earlier transfer may overlap a previous chunk's execution, but a
slot never becomes reusable until its consumer retires.

The deterministic test uses a source larger than either GPU or pinned
slot, a partial tail, unqualified direct-route fallback, simulated
qualified peer access and a shared-engine contention control. It
reports estimated makespan and useful/staged/direct bytes only; it
does not allocate or program physical DMA. The caller must prove
different registrations do not alias the same physical memory, reserve
all resources before submission and enforce every dependency with the
actual provider's completion fences. Chunk boundaries must be selected
by the real codec/range compiler to respect tensor records, alignment,
checksums and operation geometry. Arbitrary byte chunks do not by
themselves form executable matrix tiles. Cancellation and provider
retirement are still runtime integration work.
