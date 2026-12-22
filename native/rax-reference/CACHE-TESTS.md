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

## What makes sampled text fast

Every expert read from system RAM costs about 0.3 ms per token. Six sampled
Gemma 26B runs on 2026-12-22 fit `ms/token = 7.9 + 0.33 * experts from RAM`
(R2 0.995). Two layers remove those reads, and both approach the same limit of
roughly 120 tokens/s on that machine:

- The operation memo skips experts entirely, but only while an answer is token
  for token the start of an earlier one. `answer-paths.h` records which token
  followed each exact context. With `--familiar N`, a sampled token that would
  leave every earlier answer is drawn again, in N percent of such cases, among
  the known tokens the model already considers plausible. It never overrides
  the end of an answer. Default 50 for sampling, 0 with a fixed seed.
- The expert pool carries over to new wording. `ready-groups.h` keeps a long
  (4096 token) and a recent (48 token) memory of executed routes. Exact replays
  teach at a quarter weight.

Watch `from RAM N experts/token` and the GPU pool size in the run and MEOW
summaries. Automatic memo tables stop at 4 GiB, because the table is pinned
before Ready; `--operation-memo-mib` still sets an exact larger budget. In a
full table, results that needed an expert from RAM outlive cheap ones.

A changed conversation keeps its KV state up to the first different token
(`reason=shared_prefix`), so steering and web evidence do not re-read it all.

## Runtime linkage diagnostic

A pool resize may recreate the MappedExecutor while keeping WorkerBacking's operation RAM. Each executor binding must rebuild the GPU-local directory from that retained RAM, not only when initially restoring from disk. The routed GPU fixture checks the same directory builder with replacement sidecars and exact CUDA replay. In the actual host log, compare `rax_operation_directory_rebuilt=yes phase=pool_bind indexed_records=...` across pool epochs. A nonempty retained table must not silently acquire an empty directory. This fixture does not construct a full model or qualify actual graph scheduling.

## Actual model data: replay existing operation records

Use this after a real request has produced an operation memo archive. Close
the normal model process first so its archive is flushed. Build the native
host (not the entire application) and use its model-free diagnostic mode:

```powershell
cmake --build build/rax-live --config Release --target roots-rax-host
.\build\rax-live\Release\roots-rax-host.exe --verify-model-cache "R:\models\llm\Laguna-XS-2.1-Q4_K_M.gguf" 999
```

The last argument selects the same GPU suffix as the real run (999 means all
layers). Optionally append the exact `model.rax` path printed by the live
host. Without that path the diagnostic selects the newest populated archive
with matching model byte count, projection catalog size and record geometry.
That selection is a candidate heuristic, not a model content identity check:
every sampled numeric record must match the current real projection bitwise.

This uses recorded activations and expert IDs, and reads just the corresponding
expert byte ranges from the GGUF, at full projection geometry. At most two
records each from first, middle and last catalog projection are examined.
For each: compare archived output against ordinary CUDA, verify original-slot
lookup, regenerate cold, repeat warm, recreate directory, and write/reopen an
isolated temporary archive. It reads the actual routing profile if available.
The optional hierarchical bank is tested if its actual size fits 64 MiB.
No model context, generation, full-model hash, production archive writes or
native executable compilation. Actual KV graph integration and live scheduling
are not exercised by this range replay. Use the fast component gate for the
remaining synthetic edge cases. Report the `rax_actual_*` lines, including
archive path, counts, exact parity, bytes read and timing.

The real-data diagnostic also counts occupied index entries across all projections
without scanning their payloads. It measures ordinary, warm memo and forced cold
admission using 64 repeated submissions, three trials, median CUDA-event and wall
microseconds per projection. Placement modes use exactly the same real expert
bytes in VRAM, roughly 75% VRAM / 25% mapped host, and all mapped host. Cold timing
includes an explicit sidecar reset to force the same recorded key to miss; it is
not a production admission-rate or token-throughput benchmark. All placements
are checked against the original recorded result.

### Individual real-data assertions

Each successful mechanism prints a `rax_cache_stage` line per real record.
The hit bypass test removes all expert addresses and checks that poisoned
quantization scratch is unchanged. Prepared activation reuse is independently
verified, including its actual reuse flag. Capacity migration rehashes a real
record into a different table and verifies actual device lookup. The partial
bank independently checks cold population, repeated integer dots, ordered
route changes, a deliberately perturbed real activation with a single signed
code delta, then verifies that a top-tier hit leaves every bank byte unchanged.
The pressure stage derives same-bucket/same-fingerprint variants from the real
activation, checks numerical parity, warms all ways, rejects a new candidate,
and checks that the retained exact records survive. These are controlled real-
data perturbations, not a capture of the chronological token stream. Native
executable selection and actual live graph/KV dispatch remain outside this test.

The routing test restores the real profile, observes actual archived routes
twice, verifies group hits, request-boundary heat and checkpoint parity,
checks hottest-set refill selection, and reopens a temporary routing archive.
The current profile stores heat/transitions, not group masks. A bounded
read-only KV sample (up to 32 MiB) tests exact-prefix matching, mismatch
rejection, required live tail and opaque state bytes through persistence
and restart. If no suitable KV payload exists, this is reported as
`not_available`, not a pass. This does not restore KV tensors into a model
context or run actual attention; those still require a live graph test.
