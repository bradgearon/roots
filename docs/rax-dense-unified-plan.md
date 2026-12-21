# RAX dense acceleration and unified Roots execution

## Scope and baseline (2026-12-21)

Immediate work: Gemma-4-E4B-it-Q6_K on the existing dense execution path.
Reported baseline, 2048 context, 18 prompt tokens, 574 generated tokens:
12.8 s cold / 3.5 s warm startup; 139.1 / 137.5 tok/s; ~40 ms first
token after Ready; native projections no, dense memo no, stock attention.
3x is an engineering target (417.3 tok/s, 2.40 ms/token), not a benchmark
claim. Preserve the fastest stock route and sampling behavior.

Base: feature/roots-fabric-meow-merge, which contains mesh-next and
MEOW interactive. Laguna XS is routed MoE; its exact record retention,
startup owner reuse, bounded restore, lookup-only admission, and
synchronous qualification fixes are transferable, not proof of dense
performance. Do not replace existing archives or downgrade MEOW.

## Part I — immediate dense support

1. [In progress] Separate numerical memo admission from native replacement
   admission. Stock Q6_K has an independent candidate, geometry preflight,
   full-logit exact replay check and measured throughput gate. Auto mode
   tries an eligible candidate; 0 disables it, 1 requests a fresh stock
   trial. Exact policy allows correct but unprofitable experimental replay
   only after actual hits. A cached native rejection still initializes
   mesh. Keep all existing stock and native fallback paths.
2. [In progress] Persistent stock cache: use the existing indexed archive
   and writer. Store only dirty completed records, never persist synthetic
   qualification; restore only validated occupied records. Stock persistence
   is initially explicitly enabled by ROOTS_RAX_DENSE_PERSIST=1 on Windows,
   and uses the immutable source and full-content/numerical build identity.
   This currently adds a model read; do not replace it with a weak size or
   path key. Next: reuse the routed owner lifecycle and a validated digest
   obtained during the actual load, eliminating the second source scan.
3. [In progress] Reduce allocation and key overhead. Stock uses the compact
   GPU fingerprint directory and a three-word device-local lookup state;
   save reuses the lookup hash. No full empty stock payload memset, no
   duplicate host occupancy array. Dense native partition restore stages
   occupied contiguous runs rather than an entire zero-filled tensor window.
   Physical stock allocation is still preallocated (64 MiB and 32 slots per
   tensor maximum); do not claim sparse physical commitment yet. Request
   checkpoint is bounded to 16 MiB with nonblocking disk queue admission,
   but still copies dirty payload at a retired request boundary. Shutdown
   drains the writer. Move copy/retirement to a safe asynchronous path next.
4. [Next] Replace dense startup profile sweeps with durable execution plans:
   inventory once, placement once, persist per-operation positive/negative
   evidence with stable model/math/device ABI. Use stock immediately where
   no compatible evidence exists; explicit qualification or isolated
   measurements, no synthetic generation for known configurations.
   Keep record integrity and exact equality; do not bypass them to get hits.
5. [Next] Extend native Q6_K coverage and mixed per-operation admission.
   Enumerate actual Gemma operations and their geometry; fuse QKV and
   gate/up where valid, reuse prepared Q8 activations, K-block-stationary
   execution, next-projection L2 prefetch, fused Hadamard/Q8 preparation,
   native GPU sampling, graph replay and partial integer memoization.
   Use stock on misses where faster. Avoid enabling a slower whole-model
   profile just to get access to a cache. Extend lookup coverage beyond
   the initial stock window with measured adaptive retention, not repeated
   full-table reallocations or unlimited pinned RAM.
6. [Next] Gemma attention adapter: local/global and sliding-window geometry,
   shared KV where present, actual head layouts, normalization and RoPE.
   Mesh score/value paths, projection-to-attention fusion, generation-stamped
   KV identity, elastic KV, async publication and batched prefill. Independently
   measure short and long context; stock is valid for uneconomic geometries.
   MEOW and prompt mode must use the same retained owner and memo contract.
7. [Next] Profile novel generation and deterministic replay separately.
   Use Nsight ordered timings: weights read/bypassed, hash, dispatch,
   quantization, attention, host waits, checkpoint and sampler. Investigate
   speculative decoding or partial exact reuse for novel prompts if needed.
   Do not turn output replay into a misleading inference throughput claim.

## Part II — longer-term unified loader, MEMO and MEOWisation

### One loader, four format categories

GGUF | Onyx | RootsMap | Other types.

Tuned RootsMap is not a format. It is RootsMap plus optional tuning data.
Inspect the real Onyx reader before defining its adapter. Format adapters
supply one tensor inventory, source identity, layout and logical byte spans.
Share placement, async NVMe/DMA loading, compile plans and residency.
Dense vs MoE changes scheduling (all layers vs routed experts), not the
availability of numerical services. CUDA/Vulkan/CPU use backend-specific
kernels under the same contracts; do not assume CUDA implementations are
already portable. No new model-format support in Part I.

### Shared numerical owner

- Establish operation ID once from model/weight and arithmetic identity,
  geometry and fixed parameters. Hot lookup uses operation ID and the input
  byte hash; exact input/route equality is mandatory. Do not hash or serialize
  unchanged metadata per operation. Compute input hash during existing
  preparation where arithmetic permits; preserve collision checks.
- Store identical prepared activation once when references are cheaper than
  copies. MEMO, mesh, KV and MEOW may reference compatible immutable
  payloads, not duplicate them. Attention requires actual Q/K/V/mask identity,
  not just token text. Use logical generation-stamped handles, not stale
  physical pointers. Sampling seed, temperature and randomness stay local.
- Reserve virtual address space independently from physical commitment.
  Commit pages only when records are admitted; compact directory, bounded
  GPU hot tier, RAM warmer tier, NVMe indexed cold tier. Hydrate occupied
  records at retired boundaries. Never truncate or silently overwrite cold
  historical records. Preserve existing archive identities and migrate only
  through an explicitly validated compatibility policy.
- Use prior Laguna hit-based retention, age and low-reuse write suppression.
  Continue lookups where profitable; reduce miss stores without disabling
  novel generation. No full archive rewrite on a request, no empty payload
  persistence, no per-token full scans or host round trips.
- Count reserved, committed, active payload, metadata, duplicate and empty
  bytes separately; count actual I/O bytes and dirty records. Retain a
  bounded working set rather than confusing disk history with resident RAM.

### MEOWisation and MEOW mode

MEMO remembers numerical consequences; MEOW registers causal occurrences.
The same MEMO hit can have distinct MEOW occurrences. MEOW stores compact
references and the existing eight-byte integer sensitivity index, not a
second activation, output, KV or operation archive. Preserve current
feature/meow-interactive behavior and Fabric transport. Prompt, API and
interactive MEOW share the same resident model and numerical owner.

Allocate logical region indexes sparsely as regions become active. Preserve
frequency, novelty, activation, uncertainty, relevance, persistence and
priority; lazy integer decay and generation stamps instead of whole-context
initialization/reset. Reuse the native sampler's top-k and margin when
available rather than rescanning the entire vocabulary. Keep ordinary
MEOW human-driven and `--meow-think` optional and bounded; no raw KV
mutation, no hidden extra inference by default. Heart schedules work,
Spring returns consequences, Lily recognizes historical patterns and Lotus
registers causal occurrences. Sensitivity can inform retention, not
authorize false numerical hits. Track ordinary index cost separately from
optional thought-forward cost. Maintain correct causal history and distinct
user steering occurrences even if text repeats.

## Acceptance and verification

Rebuild BOTH roots and roots-rax-host from the same branch. On hardware:
baseline stock with cache disabled; stock exact experiment twice using a
fresh persist directory; default automatic route twice; different prompt;
same prompt with random sampling; MEOW steering during a long response;
short and long context with mesh/elastic KV. Compare full logits for exact
replay, output tokens for greedy, seeded sampling, archive restoration
counts, actual cache hits and useful bytes, cold/warm decode, prefill,
first/second-turn latency, CPU/GPU residency and request-end I/O. Confirm no
empty payload writes or unexpected archive replacement. Run existing
CPU memo/persistent tests and MEOW self-test, then CUDA qualification.
Keep distinct prompt and generation throughput metrics.

Targets: warm startup <=3.5 s (stretch 1-3 s); cold <5 s on this machine;
first token after Ready <=40 ms, retained second turn <=500 ms; repeated
generation 400-420 tok/s stretch, novel 200-300+ tok/s initially; no
per-operation host sync, no empty persisted payload, no full archive
rewrite; ordinary MEOW indexing overhead <1% target. No hardware results
or build claimed for this change.

## First test commands (PowerShell)

```powershell
git fetch origin
git switch --track origin/feature/rax-dense-unified
cmake --build .\build\rax-ordered --config Release --target roots roots-rax-host --parallel

$exe = ".\build\rax-ordered\Release\roots.exe"
$model = "U:\six-stars-solution-2\models\llm\gemma-4-E4B-it-Q6_K.gguf.tuned.rootsmap"
$cache = "U:\RootsCache\gemma4-dense-unified-stock"
$prompt = "what is the most important thing in this world"

# Baseline: force unchanged stock and disable stock memo.
$env:ROOTS_RAX_FIXED_PROFILE = "stock"
$env:ROOTS_RAX_STOCK_MEMO = "0"
& $exe run --model $model --prompt $prompt --context 2048 --tokens 574

# Isolate stock-compatible cache; deliberately allow exact, slower trials.
$env:ROOTS_RAX_STOCK_MEMO = "1"
$env:ROOTS_RAX_DENSE_MEMO_POLICY = "exact"
$env:ROOTS_RAX_DENSE_PERSIST = "1"
& $exe run --model $model --prompt $prompt --context 2048 --tokens 574 --persist-dir $cache
& $exe run --model $model --prompt $prompt --context 2048 --tokens 574 --persist-dir $cache

# Then test automatic admission without the experimental overrides.
Remove-Item Env:ROOTS_RAX_FIXED_PROFILE, Env:ROOTS_RAX_STOCK_MEMO, Env:ROOTS_RAX_DENSE_MEMO_POLICY, Env:ROOTS_RAX_DENSE_PERSIST -ErrorAction SilentlyContinue
& $exe run --model $model --prompt $prompt --context 2048 --tokens 574 --elastic-kv --attention mesh
```

Expected diagnostics, not asserted values: rax_stock_memo_qualification,
stock_memo_reason, rax_stock_memo_persistence, dense_memo_restored_records,
dense_memo_used_bytes, dense_memo_hits, dense_memo_queued_records and
segment_memo_enabled. An exact experiment may be slower than stock.
If qualification reports zero hits or mismatch, inspect stock hook
coverage and actual tensor geometry before increasing the memory budget.
Do not erase the existing Laguna archive. The stock experimental archive
lives in a separate stock-dense namespace.

No Windows/CUDA build, benchmark or MEOW interactive test has been
performed in this change. The immediate implementation is deliberately
bounded; the full unified loader, physical sparse commitment, full
decode memo window, stable no-rescan identity and Vulkan parity remain
planned.
