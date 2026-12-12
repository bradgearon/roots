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
