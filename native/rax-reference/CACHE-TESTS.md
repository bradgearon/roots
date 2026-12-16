# Fast RAX cache diagnostics (no model)

Run from the repository root. The target compiles the focused fixtures and calls the actual RAX functions with tiny deterministic inputs. There is no model loading, no generation, no production cache mutation and no Python dependency.

```powershell
cmake -S native/rax-reference -B build/rax-cache-tests -DROOTS_RAX_CUDA=ON
cmake --build build/rax-cache-tests --config Release --target rax-cache-fast --parallel 8
```

Use `-DROOTS_RAX_CUDA=OFF` for CPU-only checks. After building, rerun all tests without compilation:

```powershell
ctest --test-dir build/rax-cache-tests -C Release -L "^rax-cache-fast$" -V -j 4 -O build/rax-cache-tests/rax-cache-report.log
```

Send the report at `build/rax-cache-tests/rax-cache-report.log`. It contains passing and failing component output and timings. To isolate one failing test, use `-R "^rax-persistent-memo$"` (or its name) instead of the label.

| Test | Contract |
| --- | --- |
| operation-memo | Exact input and ordered expert IDs, capacity, retention across alternating long sequences, collision rejection |
| persistent-memo | Immutable queued record, checksum, archive reopen, operation directory reconstruction, capacity import, independent routing profile and KV persistence |
| prompt-memo | KV prefix matching and bounded state |
| ready-groups / adaptive-backfill | Routing heat, prediction and expert promotion |
| residency-policy / elastic-ledger / ready-rcp | Budget, placement, slot ownership and lossless packed sources |
| hierarchical-memo / sparse-packed-delta | Exact partial dot and delta reuse |
| kv-mesh-reference / attention-evaluation | KV pages and attention reference arithmetic |
| ready-extensions-gpu | Real routed Q4_K lookup/store, exact output, collisions, hot-key scan resistance, restored GPU directory, same-RAM GPU pool rebind, invalid-source rejection, lower-tier bypass |
| generic-memo | Real generic projection cache, exact bits, tensor/operation identity, adaptive retention |
| attention-evaluation-gpu | Real device attention evaluation |
| cache-storage | Shared host operation growth/eviction/restart, native executable archive validation and key isolation |

The long sequence uses cheap integer keys at the previously reported 139-slot geometry, not a full prompt. GPU fixtures use tiny synthetic weights and compare against uncached execution. The suite tests component correctness, not 100 tokens/s or actual model graph orchestration. Native executable archive persistence is tested with synthetic image bytes, without compiling/loading a CUDA executable. Full model orchestration and actual executable compilation/module reload are not part of this gate. Native executable generation is disabled during the tiny GPU checks so they do not write the normal cache.

First build time depends on the compiler and CUDA toolchain; subsequent runs execute only the small tests. CPU checks can run in parallel; GPU checks run serially. Temporary archives are cleaned up by their fixtures.

## Runtime linkage diagnostic

A pool resize may recreate the MappedExecutor while keeping WorkerBacking's operation RAM. Each executor binding must rebuild the GPU-local directory from that retained RAM, not only when initially restoring from disk. The routed GPU fixture checks the same directory builder with replacement sidecars and exact CUDA replay. In the actual host log, compare `rax_operation_directory_rebuilt=yes phase=pool_bind indexed_records=...` across pool epochs. A nonempty retained table must not silently acquire an empty directory. This fixture does not construct a full model or qualify actual graph scheduling.
