# Roots Linux Fabric pager prototype

Build in WSL/Linux: `g++ -std=c++20 -O2 -pthread -Wall -Wextra -Werror pager-demo.cpp -ldl -o pager-demo`

`./pager-demo --mib 256` uses CUDA device memory. `--ram` selects RAM backing; `--reserve` compares fallocate preparation; `--populate` compares MADV_POPULATE_WRITE (kernel/header support required); `--pinned` registers each extent; `--stride-pages 512 --evict` exercises sparse access and eviction. Default preparation is the verified page-touch method. The demo CUDA callback binds its context for each transfer; provider time includes this and optional registration costs.

Integration: include linux-fabric-pager.h alongside memory-fabric.h and construct `roots::memory::linux_fabric_pager pager(size, roots::memory::fabric_page_reader(fabric, address), options);`. The source registration and fabric must outlive the pager; provider must permit worker-thread use and return only after the transfer is complete. GPU-only backing must be immutable while the pager is alive. The pager exposes read-only CPU addresses, and eviction/destruction require all CPU readers to be quiescent. This is a single-reader prototype, not a global allocator, native HMM, writable coherent memory or a mesh provider. Provider errors abort the demo process rather than publishing invalid pages. The demo uses direct CUDA/RAM callbacks, not a live Roots checkout. The source compiled in the build environment; userfaultfd is unavailable there, so run tests in WSL.

## End-to-end Fabric integration

`fabric-demo.cpp` uses the actual adjacent `memory-fabric.h`, registers a RAM or explicit CUDA provider, allocates/uploads via Fabric addresses and services faults through `fabric_page_reader`. The original `pager-demo.cpp` remains a direct-provider baseline. The new demo defaults to `MADV_POPULATE_WRITE` based on WSL measurements; use `--touch` or `--reserve` to override, including on kernels lacking populate support. No per-extent pinning in this test.

```sh
g++ -std=c++20 -O2 -pthread -Wall -Wextra -Werror fabric-demo.cpp -ldl -o fabric-demo
./fabric-demo --mib 256
./fabric-demo --ram --mib 256
./fabric-demo --mib 256 --stride-pages 512 --evict
```

The CUDA provider is demo-local, uses explicit synchronous transfers and its own context, and is not a native HMM or peer DMA path. This new end-to-end integration requires compilation and runtime validation on the target checkout. The original demo remains unchanged.

## Experimental overlapped preparation

Add `--lookahead` to fabric-demo to prepare one predicted next extent on a background task while downloading the current one. Defaults are unchanged. Adaptive mode waits for sequential faults; fixed mode explicitly assumes sequential access. A wrong prediction is joined and discarded before the next nonresident demand; speculative host backing is at most one extent (8 MiB default), and eviction/destruction joins outstanding preparation. Only the demand path transfers payload and installs client mappings. The original single-reader, immutable backing and quiescent eviction restrictions still apply.

Metrics: prepared_hits counts consumed extents; speculative_bytes counts scheduled bytes; discarded_bytes counts mismatches discarded during demand; speculative_work_ms counts completed preparation consumed/discarded during demand; speculative_wait_ms counts time waiting for it (included in prepare_ms). Provider timing includes task launch overhead. Outstanding speculative allocations may be reflected in host_bytes; no extra payload fetch occurs. Run baseline and lookahead with the same preparation and size several times. This experiment has not yet been compiled or run in WSL.

## Experimental explicit writable mappings

`fabric-demo --writeback --evict` enables a writable shared client mapping and validates CPU stores, writeback through the registered Fabric address, eviction, and refault. An independent bounded full-source verification checks all bytes (including untouched pages); it is outside the timed writeback interval. Without --evict, it explicitly flushes instead. Test both RAM and CUDA, dense and sparse. The read-only default and lookahead defaults are unchanged.

API: pass an optional fourth constructor argument `fabric_page_writer(f, address)`, use `writable_data()`, and explicitly call `flush_quiescent()` before destruction or `evict_quiescent()` to flush and reclaim. The caller owns the lifetime and exclusively controls all CPU and backing-provider accesses. No GPU/CPU concurrent writes, external backing changes, automatic dirty tracking, background eviction or implicit destructor writeback. Flush conservatively writes all published resident pages in bounded extents, not speculative preparation. On provider error pages are retained, and the backing may be partially updated; retry before reclaiming. This prototype needs compilation and runtime verification on the WSL checkout.

## Explicit dirty-page tracking (Linux 5.15-compatible)

`--dirty` selects tracked writeback, and `--write-stride N` changes only page indices divisible by N (among pages read using --stride-pages). Example: `./fabric-demo --mib 256 --dirty --write-stride 512 --evict --lookahead`. With 4 KiB pages this reads the full 256 MiB, modifies 128 pages and should upload only 512 KiB. An independent full-source validation, exact dirty-byte accounting, repeat flush (zero bytes), and refault validation are included. Omit --evict to verify repeat flush while pages remain resident. Compare against `--writeback --write-stride 512 --evict` which uploads all resident pages. Also test --ram.

Set options.tracked_writes=true with a writer and use write_bytes(offset, source, size). Raw writable_data() is disabled in this mode, and data() is read-only by contract; never cast away const or mutate by other means. This is explicit tracking, not transparent write-protection fault tracking. Stores materialize pages before marking them dirty; the pager mutex is not held across faultable stores. Writeback coalesces adjacent dirty resident pages and clears flags only after successful flush. Single accessor, explicit commit, quiescent eviction and exclusive backing ownership still apply. Compile and run in WSL; this addition is not runtime verified yet.

## Opt-in application heap

`linux-fabric-heap.h` owns registered backing objects and their pagers. Large allocations prefer the registered device when its configured budget has room; small allocations, CPU hints and budget overflow use ordinary zero-initialized RAM. Unexpected provider errors propagate. The external Fabric must outlive the heap and no other caller may modify its backing allocations. The returned byte pointer stays stable across cooperative reclaim; free discards the entire object, not just host backing. Raw pointer stores use conservative writeback; this is not transparent dirty tracking or a global malloc replacement. The RAM cache budget is enforced only at explicit quiescent reclaim points; it excludes direct RAM, metadata and transient initialization. No background eviction, mesh, GPU execution routing, or concurrent CPU/GPU access. One pager worker per paged allocation. The CUDA test adapter is identical to the demo-local provider; no native HMM or peer DMA claim.

Build: `g++ -std=c++20 -O2 -pthread -Wall -Wextra -Werror heap-demo.cpp -ldl -o heap-demo`

Run `./heap-demo --mib 64`, `./heap-demo --mib 64 --dense`, `./heap-demo --ram --mib 64`, and `./heap-demo --native --mib 64`. The workload allocates two large buffers (only one fits the preferred device budget) and a small CPU allocation, checks zero initialization, writes via ordinary pointers, reclaims the paged host cache (default target zero), checks data at the same pointers, and releases all allocations. --cache-mib N sets the cooperative cache target; --stride-pages N sets spacing; --dense touches every page. Timing includes actual allocation/initialization and separates work, reclaim and refault. Synthetic workload, not a general application speedup benchmark. New files require compilation and runtime validation on target WSL.

## Native execution on a heap backing

`with_backing_quiescent(ptr, callback)` synchronously commits and evicts cached host pages, then invokes a trusted native allocation callback under Fabric's lock. The callback must complete all device work before return, even on exceptions; do not access heap pointers, reenter Fabric/heap, or retain native handles. CPU accesses after the callback refault against the updated backing. This is an explicit ownership handoff, not concurrent CPU/GPU coherence. A callback failure can leave partially modified backing. The API works with registered backing only; ordinary CPU allocations have no native backing callback.

Build: `g++ -std=c++20 -O3 -march=native -pthread -Wall -Wextra -Werror execution-demo.cpp -ldl -o execution-demo`

Run `./execution-demo --mib 64 --rounds 16` or `./execution-demo --mib 256 --rounds 32`. The demo uses a dynamically JIT-compiled CUDA PTX kernel to increment every 32-bit word on the registered GPU allocation, compares a single-thread native RAM loop, verifies every word, and checks CPU writes survive the explicit handoff and subsequent GPU operation. No CUDA toolkit required; a compatible driver and PTX JIT are required. Timings distinguish allocation, kernel module setup, synchronized kernel execution, whole operation, and CPU verification/refault. Logical bandwidth counts one read plus one write per word per round; it is not measured physical memory bandwidth. The first launch may include initialization overhead. This is a synthetic GPU-suitable workload, not a general CPU or OS speedup benchmark. No changes to default placement policy, paging defaults or core DMA. Compilation, PTX JIT and runtime need validation on target WSL.

## Execution router and context-local kernel caching

`linux-execution-router.h` exposes a synchronous increment_u32 operation with automatic, CPU and native policies. Register native callbacks by exact device ID and operation. GPU-resident allocations prefer an available native backend, small fully cached workloads may use CPU, and ordinary RAM uses CPU. The minimum work threshold is configurable (bytes times rounds); no calibrated crossover, automatic migration, Vulkan backend, generic instruction translation, or multi-core CPU scheduling yet. Unsupported forced native operations reject before mutation; errors do not rerun potentially mutating work. Existing exclusive-access rules apply.

`router-demo.cpp` uses a demo-local CUDA provider with one module/function cached per context. The context owns module cleanup. The test checks repeated GPU dispatch without host cache, CPU fallback when the registered device budget is full, a small CPU allocation, unavailable native rejection, full-buffer validation and a CPU-to-GPU handoff. Existing execution-demo remains unchanged. Build and run:

```sh
g++ -std=c++20 -O3 -march=native -pthread -Wall -Wextra -Werror router-demo.cpp -ldl -o router-demo
./router-demo --mib 64 --rounds 16 --batches 5
./router-demo --mib 256 --rounds 32 --batches 3
```

First-batch module setup may involve driver JIT; later batches should report cache hits. Module caching is process/context local, not a daemon or cross-process cache. Compilation and runtime are pending target validation.

## Persistent local Fabric runtime (experimental)

Build `g++ -std=c++20 -O3 -march=native -pthread -Wall -Wextra -Werror fabric-runtime.cpp -ldl -o fabric-runtime`. Start `./fabric-runtime serve dev 1024` in a terminal, then run separate clients: `./fabric-runtime call dev alloc 64`, `./fabric-runtime call dev inc 1 16` twice, `./fabric-runtime call dev verify 1 32`, `./fabric-runtime call dev status`, `./fabric-runtime call dev free 1`, `./fabric-runtime call dev stop`. Use returned IDs (1 is the first allocation in a fresh server). `peek ID WORD_INDEX` and `poke ID WORD_INDEX VALUE` access a CPU virtual mapping; `reclaim` writes back and evicts host cache. `verify ID EXPECTED` performs bounded full backing readback (1 MiB scratch), outside the kernel timing. Module/context survive client exits and individual frees; all data is volatile and disappears when the server stops. Handles are server-local, not transferable process pointers. No automatic retries: a disconnected caller may not know whether its mutation completed.

The runtime uses a Linux abstract Unix-domain SOCK_SEQPACKET socket, same-effective-UID SO_PEERCRED checks on both ends, fixed commands, bounded packets, allocation and round limits, and sequential dispatch. All same-user clients share the same trust boundary and handles; this is not multi-tenant or remote execution. No system service installation, kernel changes, persistence, arbitrary client code execution, or mesh transport. Abstract sockets disappear on process exit. The existing verified CUDA adapter is extracted into a shared demo header; router behavior is unchanged. Build and WSL execution still need validation.

## Fused native execution and tracked heap handoff

The 64 MiB / 256 MiB / 1 GiB execution-demo runs validated direct CUDA
execution without host payload pages, with warm GPU kernel times of
21.56 ms (256 MiB, 32 rounds) and 102.40 ms (1 GiB, 32 rounds).
Those comparisons used a single-thread CPU loop and counted logical
read/write bytes, not physical VRAM bandwidth.

The execution router now supports affine_u32 (repeat x = x * multiplier
+ addend modulo 2^32) and sum_u32 (unsigned 64-bit sum modulo 2^64).
Affine composition by exponentiation collapses repeated affine operations
into one equivalent pass; this is not generic arbitrary-kernel fusion.
The shared runtime-cuda-provider.h caches the PTX module, both functions
and an eight-byte device accumulator per CUDA context. Sum uses a
grid-stride scan, shared-memory block reduction and global 64-bit atomic
add; only the eight-byte result is downloaded (an eight-byte zero is
uploaded before reduction). No materialization of the input is required.
Automatic routing retains the existing residency/work heuristic; it
counts one pass for fused work and sum, not the requested logical rounds.
CPU fallback handles the same operations; native callbacks remain
synchronous and exclusively owned. No measured crossover calibration,
Vulkan compute, instruction translation, or multi-tenant execution yet.

Set heap options.pager.tracked_writes=true to opt into dirty-only
handoff. The paged pointer is a read-only mapping even though the legacy
heap API returns unsigned char*. All modifications use
heap.write_bytes(ptr, offset, data, len); the pager materializes affected
pages and writes through its private shared alias. Untracked heap
behavior is unchanged. The native handoff conservatively evicts all
host pages, but uploads only dirty pages in tracked mode. CPU readers
and native work must be quiescent, and a failed native callback may have
partially modified backing. This is explicit dirty tracking, not
transparent write-fault tracking. CPU fallback uses bounded tracked
writes when necessary.

Test only the new features:
```sh
g++ -std=c++20 -O3 -march=native -pthread -Wall -Wextra -Werror fused-execution-demo.cpp -ldl -o fused-execution-demo
./fused-execution-demo --mib 256 --rounds 32 --batches 4
```

Every batch verifies one native affine launch, expected sum, cache reuse,
eight-byte result and zero host payload. Full verification deliberately
materializes the object once; then two word writes must cause exactly
two system pages of writeback and no resident host payload after handoff.
The test also checks CPU fallback, forced-native rejection, subsequent
GPU mutation and refault, and allocation release. No old bandwidth sweep.
The new PTX JIT, read-only tracked mapping and hardware execution need
validation in WSL. The GPU provider's context-local cache is not a
cross-process service. No changes to default heap placement.

## User service and session-aware SDK

Rebuild the server before using the SDK: the status response now includes a random per-process session identifier. Legacy CLI commands still work. SDK requests carry the session identifier, which the server validates before dispatch; a client or handle from a restarted server cannot silently target a newly reused numeric ID. This is a lifetime guard, not authentication; same-user socket credentials remain the trust boundary. Handles do not automatically release and mutations are not retried.

`fabric-runtime-client.h` is a Linux-only header with no CUDA link dependency. Build and run `g++ -std=c++20 -O2 -Wall -Wextra -Werror runtime-client-demo.cpp -o runtime-client-demo && ./runtime-client-demo dev` after starting the updated service. The demo uses its returned ID and explicitly releases it.

Optional systemd user service (requires a working user systemd manager; WSL may need systemd enabled). Stop the manually started runtime first **only after saving any needed data**: allocations are volatile and stopping/restarting destroys them. Then, from this folder:

```sh
g++ -std=c++20 -O3 -march=native -pthread -Wall -Wextra -Werror fabric-runtime.cpp -ldl -o fabric-runtime
install -D -m 0755 fabric-runtime "$HOME/.local/bin/roots-fabric-runtime"
install -D -m 0644 roots-fabric-runtime.service "$HOME/.config/systemd/user/roots-fabric-runtime.service"
systemctl --user daemon-reload
systemctl --user enable --now roots-fabric-runtime.service
systemctl --user status roots-fabric-runtime.service
journalctl --user -u roots-fabric-runtime.service -n 40 --no-pager
./fabric-runtime call dev status
```

Defaults: endpoint dev, 1024 MiB GPU backing budget; optionally set ROOTS_FABRIC_NAME and ROOTS_FABRIC_BUDGET_MIB in ~/.config/roots/fabric-runtime.env before starting. Type=exec indicates process startup, not GPU readiness: check the ready log and status. The service starts with the user manager and does not force WSL to stay alive. No sudo, system-wide installation, or lingering is enabled. Stop via systemctl --user stop roots-fabric-runtime.service; all allocations are lost. The new service and SDK need target compilation/runtime validation.

## Fabric assembly v1: fused integer programs and matrix execution

The portable instruction contract is in ../memory-fabric/fabric-assembly.h.
A bounded stream of up to 8192 typed ADD, MUL and MAD instructions operates
on every u32 element of one resident object. The compiler folds all
instructions exactly modulo 2^32 into a single affine transform. One
native pass replaces thousands of submissions. This is algebraic fusion,
not thousands of independent GPU instructions or a general VM. The SDK
sends a versioned little-endian binary stream with a 48-byte header and
12 bytes per instruction (60,048 bytes for 5000, 98,352 for 8192). The CLI
also accepts human-readable text tokens. Both use a 128 KiB packet cap.
No arbitrary code or client pointers accepted.

    ./fabric-runtime call dev exec ID add:1 mul:3 mad:5:7

GEMM accepts distinct A/B/C handles; row-major packed FP16 A (M by K) and
B (K by N), and row-major FP32 C (M by N). It overwrites the C matrix
prefix; remaining bytes are unchanged. Dimensions 1..16384, at most
2^32 MACs. No implicit conversion of FP32 inputs or general automatic
tensorization. Auto chooses WMMA when the compute capability and 16-element
tile geometry permit it. An unavailable WMMA JIT falls back to a scalar
GPU kernel before launching; tensor forces WMMA and fails rather than
silently falling back. Scalar is a correctness baseline, not a tuned
GEMM library. Floating-point accumulation order can differ between routes.
There are no retries after kernel submission. One context-local module
per route is reused across calls. No cuBLAS/CUDA toolkit dependency; uses
the existing dynamically loaded CUDA driver. Vulkan compute and Windows
runtime integration are not yet implemented.

    ./fabric-runtime call dev gemm A_ID B_ID C_ID M N K auto
    ./fabric-runtime call dev gemm A_ID B_ID C_ID M N K tensor
    ./fabric-runtime call dev gemm A_ID B_ID C_ID M N K scalar

All three backings are validated and acquired under one Fabric lock;
CPU mappings are flushed/evicted at the ownership boundary. No host
matrix payload staging during kernels. Setup and synchronized execution
times are separate; kernel_ms includes launch/synchronization overhead.
Use tensor_jit_error and route to distinguish fallback from actual WMMA.
A failed native operation can partially modify output; do not publish it.

Build and run on Linux/WSL (separate terminal for server):

    g++ -std=c++20 -O3 -march=native -pthread -Wall -Wextra -Werror fabric-runtime.cpp -ldl -o fabric-runtime
    g++ -std=c++20 -O2 -Wall -Wextra -Werror assembly-runtime-demo.cpp -o assembly-runtime-demo
    ./fabric-runtime serve assembly 1024
    ./assembly-runtime-demo assembly --require-tensor

The demo verifies 5000-instruction fusion against CPU-computed coefficients,
full output readback only outside timings, module reuse, a 512x512x64 GEMM
with exact known results on both routes, untiled fallback, and alias
rejection. Omit --require-tensor on devices without WMMA. The test creates
and releases its own objects; it does not stop or restart existing services.
Use a fresh endpoint rather than restarting a server with live allocations.
The portable contract is also registered in native/memory-fabric CMake/CTest;
CI builds the Linux runtime and SDK without needing a GPU. GPU JIT, runtime
execution and actual performance require target testing.
