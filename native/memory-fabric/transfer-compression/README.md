# Roots compressed transfer assembly (RCP1 prototype)

Lossless GPU-resident transfer operations, independent of RCT-DICT1 and
lossy tensor quantization. This is a typed C++ instruction extension for
variable-length storage, not an opcode added to the existing dense tensor
program, RFA1 wire, AOT compiler or live DMA pager yet.

- PACK_U32: DMA fills a bounded device staging allocation. GPU warps analyze
  256 opaque words (1 KiB) per independently decodable page, choosing repeated,
  8-bit delta, 16-bit delta or full-width storage. CUB scans the packed sizes
  on device. Copy one 32-bit size to the CPU, allocate an exact-length device
  payload and pack directly into it. All source bits are preserved.
- UNPACK_U32: materialize a requested page range to a caller-owned device
  destination. This may feed a device operation or a D2H transfer. No host
  payload bounce occurs inside the codec. Compressed data is private to the
  device image; no serialized format/import or compressed export is implemented.
- Raw fallback: if payload + descriptors + offsets would not save space,
  decline without writing the raw source. The caller retains its raw allocation.
  On successful retirement, the caller may release the raw source.
- One batch is at most 1 GiB; callers can tile arbitrarily large objects.
  Trailing words are encoded without reading past the logical extent.

## Build on GRASSHOPPAH (PowerShell, RTX 5080)

    cmake -S native/memory-fabric/transfer-compression -B build/transfer-codec -A x64 -DROOTS_MEMORY_FABRIC_TRANSFER_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
    cmake --build build/transfer-codec --config Release
    ctest --test-dir build/transfer-codec -C Release --output-on-failure
    & build/transfer-codec/Release/roots-transfer-compression-cuda-check.exe

For CPU only omit the CUDA options. Linux omit -A x64 and use
-DCMAKE_BUILD_TYPE=Release. CUDA builds need nvcc and CUB (toolkit);
the existing driver-only tensor path does not gain a dependency on cudart.
The standalone project is also added to memory-fabric's normal CPU tests.

## Contract and limitations

The owner must validate pointer extents, device/stream affinity and exclusive
source lifetime. All instructions synchronize before publishing output; CUDA
errors retire before returning, and a failed retirement aborts. There is no
automatic retry after a potentially partial write. Do not use on concurrent
mutations or untrusted descriptors. The GPU image owns the compressed arrays;
it is not yet managed by the existing Fabric object table or residency budget.

Reported resident bytes count payload plus directory, not driver allocation
granularity or temporary source, scan buffers, and output. Pack timings include
allocation and size synchronization; timings in the test can also include
queued ingress. Unpack timings exclude D2H. Synthetic fixtures are not a
claim of model compression or sustained throughput. Already quantized and
high-entropy weights may not compress; floating point is treated as raw bits.

## Next integration gates

1. Bind opaque images to Fabric handles with atomic publish, exact capacity
   accounting, dependency events and bounded scratch; retain the old allocation
   until retirement. Double-buffer ingress and page-window egress.
2. Add explicit compressed export and a versioned validated on-disk format.
   To reduce PCIe ingress bytes, encode upstream and send compressed pages;
   encoding after H2D reduces VRAM residency, not that transfer's bytes.
3. Add Vulkan equivalents, nvCOMP comparison (LZ4/ANS/Bitcomp) and optional
   hardware capability probes. Do not assume RTX 5080 has a dedicated decoder.
4. Lower typed opcodes to the AOT/JIT scheduler and fuse selected page decode
   with consumers, avoiding a full expanded allocation. Keep computational
   dictionary execution distinct and validate numerical quality independently.
5. Benchmark real Spark GGUF tensors by type, including raw fallback,
   measured peak allocation, ingress/egress GB/s, and end-to-end inference.

## Bounded streaming transfer object

`resident-transfer.cuh` provides a synchronous host-ingress/device-residency/
host-egress adapter with a mixed compressed/raw segment directory. It retains
a single bounded raw ingress allocation at a time and uses a bounded reusable
device decode window during each read. Logical reads may cross chunks, and
failed budget checks leave the committed segment list intact. Budget counts
resident payload and codec directory, not transient scratch, allocator
overhead or host memory. Statistics count successful ingress and actual
readback; rejected append work is not included in committed counters.

`roots-transfer-stream-check` tests mixed raw/packed ranges and budget
rejection, then 64, 256 and 1024 MiB synthetic host-to-device-to-host objects
using 64 MiB ingress chunks and 4 MiB decode windows. Every word is compared.
This is a synchronous staging adapter, not NVMe direct DMA, asynchronous
double buffering, or registration with the live fabric object table.

See [RAC1](RAC1.md) for the separate numerical affine/dyadic compressed execution prototype.
