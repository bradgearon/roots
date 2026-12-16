# Local Windows NVMe-to-Vulkan weight memory experiment (v2)

The first reported physical RTX 5080 run confirmed NVMe disk 4 and
an exportable host-visible, host-coherent, device-local allocation
(memory flags 0x7, reported heap 16753098752 bytes), then failed the
CUDA pointer-type/device guard. It did not attempt the file read.
This result is not a physical DMA qualification.

The default probe now uses Vulkan only, matching the portable llama.cpp
backend. No CUDA toolkit, external memory handles, external semaphores
or DirectStorage are required. It selects a physical discrete or
integrated Vulkan 1.1 GPU, creates an ordinary HOST_VISIBLE |
HOST_COHERENT | DEVICE_LOCAL weight allocation, and attempts
sector-aligned unbuffered ReadFile directly into the mapped address.
It prints the actual read attempt, exact Win32 error if rejected,
and completed bytes if accepted. Only after timing, an independent
Vulkan queue copy and fence plus buffered reference read compare the
entire requested range. No application staging in the timed read.
Integrated GPU device-local memory may be shared system RAM.

Prerequisites: Windows x64, Vulkan SDK, CMake, Visual Studio C++ and
a working Vulkan driver. Reconfigure the existing build directory:

```powershell
cmake -S native/windows-nvme-bar -B build/windows-nvme-bar -A x64
cmake --build build/windows-nvme-bar --config Release
.\build\windows-nvme-bar\Release\roots-nvme-bar-check.exe "U:\models\model.gguf"
```

Optional arguments: Vulkan enumeration index (not CUDA ordinal), byte
offset, byte count. Default picks the first discrete GPU, then an
integrated GPU; offset and count are 4194304 bytes. Max count 16 MiB.
The candidate list and selected GPU are logged. Select the actual
5080 index if multiple GPUs are present. Use an idle GPU and a regular,
uncompressed, non-sparse, unencrypted GGUF on a confirmed local NVMe.

If unbuffered I/O rejects the address, run the same command with
--buffered appended. This explicitly tests buffered ReadFile into
the same type of device allocation, with independent GPU verification.
It never counts buffered bytes as unbuffered. No silent substitution.

For historical CUDA interoperability diagnosis, configure with
-DROOTS_NVME_BAR_CUDA_CHECK=ON and run roots-nvme-bar-cuda-check.exe
with the original CUDA device index arguments. The legacy pointer
guard is retained and now prints the actual attributes.

A successful read and Vulkan GPU copy demonstrate accepted file I/O
into a Vulkan mapping and matching GPU-visible bytes, not physical
SSD-to-VRAM DMA. FILE_FLAG_NO_BUFFERING bypasses the OS file data cache,
but not necessarily kernel staging. WDDM may relocate device-local
memory. Physical DMA mapping/residency must be independently established.
The program always reports native_p2p_qualified=false. No raw disk
commands, kernel driver modifications, physical-address guessing or
changes to model data. This is a bounded slice test, not model inference.

After the slice test, qualify the complete model with the patched
Vulkan llama.cpp engine and tests/directstorage-hardware-check.py
--vulkan-bar. The default threshold requires unbuffered bytes;
--allow-buffered-only tests the broader final mapped destination route.
The full-model loader remains experimental.

References:
https://learn.microsoft.com/windows/win32/fileio/file-buffering
https://docs.vulkan.org/spec/latest/chapters/memory.html
https://docs.vulkan.org/spec/latest/chapters/synchronization.html
https://github.com/NVIDIA/gds-nvidia-fs


## Physical test 2 and diagnostic v3

The RTX 5080 accepted a 4 MiB aligned unbuffered read in 5.080 ms
but its Vulkan verification copy differed at offset 2 (expected e6,
actual 00). Do not use this result to qualify the storage mechanism.

v3 initializes a nonzero varying pattern, verifies normal CPU writes
through a Vulkan queue copy, then performs the read. It counts matching,
zero and retained canary bytes for GPU copy and CPU mapping. It repeats
after an explicit host-store fence and Vulkan mapped-memory flush.
A final CPU copy control runs only on a failed transfer; it cannot
qualify that transfer. Both modes remain separate, and the NVMe file
is never written. The driver-reported VK_NV_external_memory_rdma
extension/feature and memory types are printed for capability research;
they are not a storage-controller DMA mapping.

Use the same command and optionally repeat with --buffered. If
host_write_control_gpu succeeds but the ReadFile checks fail, the
normal Vulkan copy/visibility path works for CPU stores and the file
I/O path is suspect. If CPU mapping matches and GPU verification fails,
investigate driver visibility instead. An explicit flush can publish
ordinary host writes but is not an external PCIe DMA fence.

Full-model experimental storage now requires both WDS_LLAMA_VULKAN_BAR=1
and WDS_LLAMA_VULKAN_BAR_VERIFY=1. The managed host uses conventional
mapped loading until qualified. The hardware acceptance script already
sets both flags. No unverified experimental data is admitted.


## v4: game-style queued reads

Inspired by Microsoft's BulkLoadDemo and DirectStorage developer guidance,
and llama.cpp's pinned staging/upload loop. The shared reader uses ordinary
Win32 FILE_FLAG_OVERLAPPED, per-request events, exact 64-bit offsets and
a bounded completion-driven queue; no DirectStorage dependency.
Default 8 requests of 1 MiB, at most 32 requests and 64 MiB in flight.
Slot memory and destination stay alive until every operation completes;
failures cancel and drain all pending reads. The same reader is used in
the full-model experimental loader, currently within each tensor rather
than across tensors. Per-tensor byte verification and production safety
gate are unchanged.

```powershell
.\build\windows-nvme-bar\Release\roots-nvme-bar-check.exe "<model.gguf>" 0 4194304 67108864 --qd 8 --chunk-kib 1024
```

Use --sync for the original one-request baseline, or --host-staged to
measure the same overlapped I/O into an aligned host buffer followed by
a CPU copy into Vulkan mapped weights. Neither comparison includes model
initialization, and the staged path is not a substitute for benchmarking
llama.cpp's actual normal loader. Default maximum probe size is 128 MiB.
The initial canary/GPU control is timed separately, not included in
transfer_ms. Repeat tests; never trust a failed verification or zero
peak_pending as proof of asynchronous hardware activity.

```powershell
python .\tests\vulkan-nvme-queue-bench.py --engine .\build\windows-nvme-bar\Release\roots-nvme-bar-check.exe --model "<model.gguf>" --mib 64 --repeats 3
```

The benchmark randomizes test order and reports median verified throughput,
peak outstanding reads, and every failed configuration. Same slice/cache
state is uncontrolled. Native peer DMA remains unqualified.

Sources:
https://github.com/microsoft/DirectStorage/tree/main/Samples/BulkLoadDemo
https://github.com/microsoft/DirectStorage/blob/main/Docs/DeveloperGuidance.md
https://learn.microsoft.com/windows/win32/fileio/synchronous-and-asynchronous-i-o


## v5: verification performance and queue regression audit

A physical 64 MiB RTX 5080 test measured 1981.627 MiB/s at QD8 and
2479.582 MiB/s at QD32, both passing the entire first GPU readback.
The old probe then scanned the mapped BAR CPU address byte by byte
twice. Uncached device-local memory is not ordinary cached system RAM;
that extra diagnostic can take much longer than storage itself.
v5 performs full GPU-to-host readback and comparison, skips the CPU BAR
scan by default, and only retries after explicit flush on failure.
--cpu-check optionally reads 64 evenly spaced bytes, not every byte.
Every normal run still requires exact GPU byte equality.
The timer starts after stdout logging and flushing.

For an A/B audit, --compare-queues runs the unchanged e28f3cc8
pre-batching queue, current contiguous queue and current multi-range
queue with identical file handle, allocation, offset, chunk setting and
requested queue depth in one process. Each trial restores and verifies
a canary, times only the read, then verifies the entire GPU result.
The order is shuffled deterministically per repetition and all trials
must pass. The multi-range case simulates distinct adjacent tensor
slices; it does not claim to be the actual llama.cpp model layout.
Reference reads and GPU verification are outside the measurement;
cache and power state are not controlled.

```powershell
.\build\windows-nvme-bar\Release\roots-nvme-bar-check.exe "<model.gguf>" 0 4194304 67108864 --qd 32 --chunk-kib 1024 --compare-queues --tensor-kib 1024 --repeats 5
```

For real model qualification, continue to use the existing full-model
acceptance script with --compare-single-tensor. The model reader retains
mandatory verification and now reports GPU verification and fallback
copy times separately from the storage queue read time.

## v6: bounded large-allocation route sweep

Reuse the existing Vulkan-only scratch probe rather than re-enable raw
mapped file reads in the production loader. Each route uses a real
coherent device-local Vulkan buffer, full canary verification before
transfer and independent GPU queue readback after timing. Verification
is windowed at 16 MiB so a 4 GiB GPU allocation does not need a 4 GiB
reference or readback buffer. Allocation failure is an experimental
result, not a fallback. All source files remain read-only.

    cmake -S native/windows-nvme-bar -B build/windows-nvme-bar -A x64
    cmake --build build/windows-nvme-bar --config Release
    python .\\tests\\vulkan-memory-route-sweep.py --engine .\\build\\windows-nvme-bar\\Release\\roots-nvme-bar-check.exe --model R:\\models\\llm\\gemma-4-E4B-it-Q6_K.gguf --device 0 --include-direct --repeats 3

Routes: mapped-cpu = ordinary buffered file reads into a 16 MiB host
window then CPU memcpy to VRAM; queued-staged = current 64 MiB/QD4/256 MiB
RAM ring with overlapped unbuffered I/O and completed-chunk CPU copy;
direct-experimental = unbuffered overlapped ReadFile into the GPU mapping
(no application staging). The last route is explicitly opt-in and stops
at the first failed attempt unless the caller overrides the guard.
GPU mismatch is never upgraded by a diagnostic flush. Each trial is a
separate process, and invalid/failed/timeout results are retained.

Default sizes 4,16,64,256,1024,4096 MiB; sizes beyond source length at
selected offset are skipped. In particular a ~4.06 decimal GB GGUF
cannot supply a 4 GiB slice. Use a larger regular NVMe GGUF for that test.
The report includes wall and process CPU time, copy time, I/O counts,
staging capacity, verification latency and first failing window. No
physical bus or DRAM traffic counters are available in this probe.
Even a successful direct experiment remains native_p2p_qualified=false.
The shared Windows queue still drains/cancels on error. No changes to
production route selection or existing llama engine defaults.

## Physical route sweep follow-up

The RTX 5080 report verified all 45 trials at 4,16,64,256,1024 MiB,
including all 15 direct mapped attempts, but all seven attempted 4096 MiB
trials failed without transfer counters. The summary alone does not identify
which operation failed. Median queued-staged 1 GiB throughput 4.691 GB/s,
process CPU 140.625 ms; direct experimental 3.770 GB/s and 234.375 ms;
mapped CPU 3.596 GB/s and 296.875 ms. Small cached/CPU reads won through
64 MiB; cache state was uncontrolled. No native peer DMA qualification.

The probe now reports Vulkan maxMemoryAllocationSize and required allocation
size, explicit buffer/create/allocate/bind/map/canary/transfer phases, and
the report embeds the failure reason and last 12 log lines. Test 2048,
3072, 4092 and 4096 MiB to distinguish a size limit from transfer failure.
If the allocation exceeds the reported limit, use multiple smaller arenas
rather than treating a large logical object as one Vulkan allocation.
The shared reader now reserves staging slots by maximum actual request
length rather than configured chunk when the request is smaller; full-size
model transfers retain the existing request configuration and bounded depth.
