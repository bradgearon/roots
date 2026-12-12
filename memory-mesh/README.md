# Roots Memory Mesh starter

From the repository root in a VS2022 developer PowerShell:

```powershell
cmake -S memory-mesh -B build/memory-mesh -G 'Visual Studio 17 2022' -A x64
cmake --build build/memory-mesh --config Release
ctest --test-dir build/memory-mesh -C Release --output-on-failure
& .\build\memory-mesh\Release\roots-memory-settings.exe
& .\build\memory-mesh\Release\roots-memory-bench.exe
```

The UI saves to %LOCALAPPDATA%\RootsMemoryMesh\settings.ini. The scratch arena test uses the entered directory and cap. The standalone benchmark uses its own default policy and a temporary directory; it does not read UI settings. No driver is installed. See docs/PLAN.md for boundaries and subsequent integration. This is a standalone starter on feature/windows-native-gds; The mesh now wraps the existing native/memory-fabric implementation. The initial portable policy test passed on Linux; the new migration targets require compilation and testing.


## Fabric-backed migration

```powershell
cmake -S memory-mesh -B build/memory-mesh -DROOTS_MEMORY_MESH_VULKAN=ON
cmake --build build/memory-mesh --config Release
ctest --test-dir build/memory-mesh -C Release --output-on-failure
& .\build\memory-mesh\Release\roots-memory-migration-bench.exe 64
& .\build\memory-mesh\Release\roots-memory-migration-bench.exe 64 0 U:\roots-memory-test
& .\build\memory-mesh\Release\roots-memory-migration-bench.exe 512 0 U:\roots-memory-test
```

Use -DROOTS_MEMORY_MESH_VULKAN=OFF if no SDK. Argument 2 is Vulkan enumeration index, not DXGI index; use "-" for CPU-only with a chosen directory. Test creates temporary source and mapped scratch files in that directory and removes them normally. Starts with a synthetic fully initialized file; no existing file overwritten. Requires free RAM, disk and optional VRAM. Limits test to 4096 MiB. The ingress uses the existing overlapped Windows reader at 32 MiB/QD8/256 MiB (explicit experimental profile, existing fabric defaults unchanged). Includes allocation, ingress and verification times; migration reports full object transfer plus destination allocation and source release, verification excluded. All bytes are checked by CPU/host-mapped readback; not an independent GPU copy qualification. OS cache state uncontrolled. For existing full independent GPU verification use native/memory-fabric's physical benchmark.

The header roots/mesh.hpp owns a fabric and a stable logical handle table. Use allocate, upload, download, import, migrate, where, device_stats, metrics, trim and release. No raw pointer stability across migration. Whole-object synchronous migration temporarily needs both source and destination capacity; failed copies release destination and preserve source. No automatic evictions, explicit page-fault handler, system pagefile integration or kernel driver. Initial provider budgets count allocated logical bytes, not actual residency. The existing predictive residency controller is separate and not yet wired to mesh migration.

The settings app displays system available RAM, free backing-volume capacity and DXGI current-settings-process local GPU usage/budget. Those GPU values do not represent system-wide residency or another process's allocation. The UI has no live connection to benchmark or application mesh counters yet. GPU and RAM target settings remain advisory for the UI; benchmark budgets are explicit. No elevated privileges required.
