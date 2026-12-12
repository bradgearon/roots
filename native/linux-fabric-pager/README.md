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
