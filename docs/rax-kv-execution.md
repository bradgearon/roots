# RAX KV execution — recursive attention and integral tiers

## Goal and service boundaries

Treat KV pages as first-class RAX execution operands, not compressed files that must be expanded before use. Preserve the existing model API, projection memo, routing memo and KV owner. Do not add a second independent memory manager or synchronous disk write to decode.

- **RAX Projection** (`rax2::projection`): existing qualified matrix/expert evaluation, prepared input reuse and exact operation memo.
- **RAX Attention Evaluation** (`rax2::attention`): page-local evaluation and recursive reduction of attention state; an allocation-free borrowed-buffer CUDA service. It accepts a query and KV operands, not model weights.
- **RAX KV Residency** (existing KV VMM owner): physical commitment, logical slot ownership and graph-visible lifetime. Logical attention pages are not the CUDA VMM allocation granularity.
- **RAX Attention Index** (future): immutable page identity, key bounds, quality and residency metadata; not a serial payload-copying intermediary.
- **RAX Execution Policy**: decide placement, route, precision and refinement using existing routing information. Device-local work and ordered streams are the data plane.

## Phase 1 — exact recursive attention

For a query and a masked page, let s_i = scale * dot(q,k_i) + mask_i (apply architecture-specific logit transforms before the mask). A page returns (m,D,N), where m=max(s_i), D=sum(exp(s_i-m)), N=sum(exp(s_i-m)*v_i). An empty page is (-infinity,0,0). Merge a,b by m=max(m_a,m_b), D=exp(m_a-m)*D_a+exp(m_b-m)*D_b and the same rescaling for N. Normalize N/D once, after merging. The operation is associative over real arithmetic, not a bitwise floating-point identity. No page may be omitted in this phase except exactly masked entries.

Phase-one implementation scope: portable reference state/merge; native CUDA page-local evaluation and reduction on the supplied stream; admit supported single-query F32 Q / F16 K,V and F16 additive mask, GQA, strided views, optional logit softcap; stock fallback for other layouts, prefill batches, sinks, unsupported bias, devices or precision. Use caller-owned/backend-pool scratch, no host reads or waits inside evaluation. Native GPU graph dispatch uses the existing llama adapter, with a separate attention service, not the projection hook. Experimental selection is fixed for the model host lifetime; stock remains the default until qualification. The model API exposes the selected route and native submission telemetry. Graph captures must be tied to the route; no fallback after a partial launch.

Projection and attention share the existing native execution graph and stream dependencies: Q/K/V projections and cache writes precede attention; the output projection consumes the result. Page ranges describe existing KV buffers; phase one does not move physical pages across devices or introduce attention memo persistence. A future borrowed page table can represent device-local or remote ranges and return only partial states. Remote workers must return the correct query/head/version-specific state and merge on the consumer stream.

Qualification: compare the reference with an independent stable dense attention oracle; test empty/masked pages, finite additive masks, unequal partition sizes, extreme logits, GQA, tails, softcap, multiple value dimensions; compare GPU results with stock and CPU references on supported model shapes. Check logits, generated tokens, live chat reuse, restored KV, long contexts, throughput, GPU dispatch counters, and memory high-water. Keep existing operation/routing memo tests and archive safety. Experimental route must not masquerade as bitwise stock parity. No automatic production enablement without measured qualification.

## Phase 2 — quantized integer execution and bounded selection

Introduce sealed KV page representations with immutable content/version IDs, numerical policy and K/V scales. Mutable tail pages remain writable; rewrites, reset, shift, copy-on-write and restore invalidate affected versions. Reuse the projection runtime's prepared integer operand, residency, admission and asynchronous persistence concepts rather than reusing weight-only memo records under a different operation identity. Operate directly on quantized blocks (INT8 Q/K dots with wide accumulators; qualified INT4/INT2 and V policies as later candidates), with fixed-point exponential approximations only after error and overflow qualification. Wide or FP32 reductions remain an option.

Index per-page key extrema/centroid radius and value norms using post-position keys and explicit mask/position semantics. For omitted score upper bounds b_j, U=sum_j n_j exp(b_j), evaluated denominator D (same scale), omitted mass <= U/(D+U) and local output error <= 2 Vmax U/(D+U). Add quantization error to that budget. Select or refine by measured bounds, not by age. Keep exact full evaluation available; no token-level correctness claim from local error. Index metadata is device-local when possible; DMA and workers transfer page descriptors and partial states, not the whole history. Enable independent page residency/device execution only after validating peer access, transfer and synchronization cost.

## Phase 3 — approximate accumulated integrals

For a qualified feature map phi with exp(q dot k * scale) approximately phi(q)^T phi(k), seal page summaries M=sum phi(k_i) v_i^T, Z=sum phi(k_i). Region summaries are additive; evaluate phi(q)^T M / phi(q)^T Z. Keep exact recoverable leaves, account for masks, positional transforms, denominator stability, feature approximation, and summary memory overhead. Refine or fall back if error cannot be bounded or the workload is not qualified. This is approximate, not an exact replacement for softmax on pretrained models.

## Persistence and admission

Use the existing persistent operation and routing infrastructure. Attention state memo keys must include model/layer/head, complete query and mask identity, page content version, scale/position/bias/softcap and numerical policy; verify full keys rather than trusting fingerprints or addresses. Store immutable summaries separately from query-dependent states; append invalidates only changed pages/ancestors. Bound storage by bytes and measured benefit, asynchronously checkpoint, and never block the token hot path on disk. Keep routing heat compatible only where safe; numerical records remain scoped to compatible execution. Quantized pages, selection, integral summaries and cross-device execution are follow-on work, not phase-one claims.


See [Elastic streaming KV mesh](../native/rax-reference/KV-MESH.md). The opt-in `ROOTS_RAX_ATTENTION=mesh` policy runs supply/dequantization, QK shuffle reduction, and online integration concurrently on successive shared-memory tiles within a single CTA; adaptive independent CTA segments emit compact recursive states. This is the existing attention service, not a duplicate KV owner. Resident F16/F32/Q8_0 operands are borrowed directly. Stock and recursive policies remain available; full same-kernel RAX projection/memo publishers and remote DMA are follow-on work. Mesh numerical identity is isolated from both baseline policies.


## Anaiero KV mesh: distinct authority, shared data plane

The Anaiero distributed-address / rebuildable-engram design motivates a separation of registration, payload recruitment, and post-activity stabilization. These are software analogies; IGFBP2, IGF2BP2 and Arc are not established biological pointer/cache implementations. Preserve distinct authority as in Anaiero's Reader, Retrieval Spirit, and Evaluator roles.

| Service | Reference implementation | Authority |
| --- | --- | --- |
| RAX KV Page / Residency | `kv-page.h` + existing KV VMM | Owner-scoped page generation and borrowed physical regions. Sealing, mapping, retirement and leases remain the owner's responsibility. |
| RAX KV Index (IGFBP2-inspired) | `kv-attention-index.h` | Register bounds and value norms; never copy payloads or select based on learned heat alone. |
| RAX KV Retrieval (IGF2BP2-inspired) | `kv-retrieval.h`, `kv-page.h` | Resolve exact page identities and recruit pages through the owner. |
| RAX KV Activity (Arc-inspired) | `kv-activity.h` | Record measured attention mass, predecessor/activation and retrieval cost; derive decaying sensitization. No numerical decision authority. |
| RAX Attention Evaluation | `attention-evaluation.h/.cuh`, `kv-quantized-page.h` | Evaluate borrowed operands, merge partial states, normalize once. |
| RAX Projection | existing projection adapter/runtime | Preserve existing qualified weight execution and exact memo. |

A page descriptor contains owner, layer, key/value head, logical page and generation, shape, encoding, sealing status and physical locator. Relocation preserves identity; a write, remask-sensitive change, position shift or restore requires identity/provenance validation. Owner-local generation IDs are not durable content keys across restarts. Persistent numeric identities additionally bind full model/content, numerical policy, mask and query. The resolver deliberately does not grant a lifetime lease; that must be supplied by the existing residency owner.

The index bounds are per-dimension extrema of actual post-position keys. For signed coefficients c = scale*q, upper score is sum(max(c*low,c*high)), then monotonic softcap and the current query's additive-mask upper bound. Eligible token counts come from verified masking, not learned activity. Aggregate omitted mass in log space; an unknown or stale bound becomes +infinity. A zero tolerance evaluates all nonmasked pages. The reference selector orders by the bound, with activity as a tie-breaker, and stops only when the local error budget permits. Floating-point/device margins and quantization error must be qualified before enabling omission in production.

The Q8 reference reuses one prepared 32-code query block per page, computes INT32 block dot products, rescales using FP64, and accumulates weighted packed value codes directly. Its FP32-scale 36-byte block is an arithmetic oracle, **not** the GGML Q8_0 wire format. It does not implement integer-only softmax, live KV quantization or GPU packing. The native path should borrow the existing GGML/RAx quantized operands and share their prepared-query scratch, not introduce a second page cache.

Activity trace fields are scoped to a page generation and include operation, activation signature, predecessor, monotonic tick, measured attention mass and retrieval cost. Decaying activity can drive speculative prefetch or promotion; it never licenses omission. Persist qualified activity/relationship records through the existing asynchronous routing/persistence infrastructure after owner integration. Do not serialize raw pointers or blindly restore generation-local activity onto a different page. The reference service has no disk I/O; the persistent connection, GPU index update, packed GPU execution and page table wiring remain follow-up implementation.

### Current qualification

- Phase 1 CPU reference: 63 cases passed, using the committed source blobs. The CUDA evaluator and host API are present but not compiled/tested in this environment.
- Phase 2 reference: 72 index cases and 72 Q8 arithmetic cases passed; also covers generation rejection, physical relocation, activity decay, exact-versus-bounded selection, and a cold relevant page against a hot irrelevant one.
- Q8 checks compare to expanded *quantized* operands, not to original model logits. No production approximate admission or performance claim.
- Default live attention route is still stock. `ROOTS_RAX_ATTENTION=recursive` is an experimental phase-one route; all new mesh components are portable reference services, not yet wired into the native decode hot path.

## Persistent RAX sensitization and adaptive KV memory

The full technical design is [Anaiero RAX KV mesh — persistent activity and sensitization](rax-kv-sensitization.md). RAX persists observed execution activity for later two-stage priming and confirmed recall; IGFBP2 combines conservative QUEST-style page bounds with a separate learned index, IGF2BP2 binds qualified executable payloads, and Arc consolidates, remodels and regulates residency. Learned activity guides prefetch and scheduling, never exact numerical identity or unqualified omission. The companion defines the shared data plane, persistence, scientific references and phased acceptance criteria. It extends the existing services and preserves the exact-recursive → quantized/bounded → approximate-integral numerical sequence.

## Fixed-resident (dense) model lifecycle

The small Gemma/fixed-resident path uses the same KV VMM owner as paged routed models. A fresh owner is created around each actual context allocation, including qualification and dense memo growth recreations. Metadata-only fitting and independent control contexts do not opt in. Existing stock/SWA cache layout and the pinned cache constructor still determine eligible device-local buffers; CPU or unsupported layouts are not advertised as elastic. Each owner starts with its own 256-cell commitment, grows before serial and batched decode, and is retired after its context. Dense readiness and completion report real KV ownership and byte/cell counters. Host serialized prefix snapshots remain disabled with elastic KV; exact projection memo is independent. Native GPU qualification on the intended small Gemma model is required.

## Streaming mesh policy

See [Elastic streaming KV mesh](../native/rax-reference/KV-MESH.md). The opt-in `ROOTS_RAX_ATTENTION=mesh` policy runs supply/dequantization, QK shuffle reduction, and online integration concurrently on successive shared-memory tiles within a single CTA; adaptive independent CTA segments emit compact recursive states. This is the existing attention service, not a duplicate KV owner. Resident F16/F32/Q8_0 operands are borrowed directly. Stock and recursive policies remain available; full same-kernel RAX projection/memo publishers and remote DMA are follow-on work. Mesh numerical identity is isolated from both baseline policies.

## Cross-model live smoke

The fixed-resident and paged connectors use a physical KV owner independent of projection admission. Recreating a fixed-resident context retires its owner and invalidates the retained sequence identity. Native console output reports projection memo admission, actual attention host submissions, mesh submissions where selected, and physical KV use separately.

Run `python scripts/Compare-RaxKvModels.py --model <dense.gguf> --model <moe.gguf> --attention recursive --context 8192 --tokens 256` (or `--attention mesh`). The child-only control disables host prefix snapshots, projection memo and persistent routing to isolate attention. Requires elastic backing, second-turn resident prefix reuse, actual request-time host submissions and greedy token parity against a separate stock process. Optional `--min-relative-tps` gates throughput. Host submission counters are not CUDA graph replay counts; zero request-time counts are inconclusive and fail this smoke. Does not establish full logit parity, persistent attention memo hits, or compatibility with unsupported non-CUDA/recurrent layouts. Existing persistent files are not cleared. Use the separate operation memo replay qualification for projection caching.

## Parallel recursive evaluator (v2)

Recursive GPU attention now uses block/warp max and denominator reductions, a direct single-page result with zero external scratch, and one shared rescaling factor per page during multi-page merge. Multi-page scratch and merge chunks remain bounded by the logical context and CTA size. The CUDA oracle includes all-masked direct pages, maximum head width and multiple merge chunks. This changes floating-point reduction order: the recursive numerical memo identity is versioned independently, and stock remains the default. Actual device compilation, same-input logits, greedy parity and throughput are still qualification gates; no performance improvement is claimed before those pass.

## Dense operation archive (experimental opt-in)

After the independent exact dense memo qualification, `ROOTS_RAX_DENSE_PERSIST=1` opens a separate per-model, per-tensor archive family on Windows. The source is held read-only before weight loading; the identity hashes the complete GGUF and includes the numerical build, dense dispatch version, device/driver, placement, execution policy and profile. `ROOTS_RAX_PERSIST_DIR=0` still disables disk. Restore is bounded by the existing live allocation; mapped record addresses do not change. Records are checkpointed after retired requests using immutable copies and an 8 MiB per-request scan budget plus bounded nonblocking writer admission; dirty records survive queue backpressure and table growth. Shutdown drains remaining dirty records. The persistent variant does not clear all records after unrelated requests; its retained slots currently fill rather than individually evict. Report `dense_memo_persistent`, `dense_memo_records_restored`, `dense_memo_records_saved` in status. This is not yet stock-kernel memo interception, not a default persistence admission, and not qualified for startup time (full model hashing can add I/O) or GPU throughput. The RAM-only and routed operation paths keep their existing admission policies.

## Stock-compatible projection memo (Q6_K pilot)

`ROOTS_RAX_STOCK_MEMO=1` independently qualifies a bounded GPU-local exact operation cache when fixed-resident projection replacement is not admitted. The pinned direct, unfused, single-vector stock Q6_K MMVQ kernel gets an optional uniform device guard: exact input lookup writes the cached output, the original stock arithmetic is skipped on hits, and misses execute that same kernel then save its actual output. Fused, split, multi-vector, expert-ID, CPU and other quant types are untouched. Stock activation quantization is still launched; there is no per-projection CPU readback. The stock memo is deliberately separate from native projection admission and from attention policy. It is accepted only after full-logit and token parity, positive replay hits, cold overhead within 5% and warm throughput at least near stock and better than cold. Explicit zero memo budget disables it. Initial GPU memory is capped at 64 MiB including record/control storage. This prototype is opt-in, not yet compiled/device-qualified, and its own records are session-local; dense native records use the separate persistent archive above. No claim that it achieves the 137 t/s target before measured results.

## Persistent KV metadata service (reference)

`kv-index-archive.h` provides the persistent IGFBP2-style metadata service. A model/numerical/position policy and canonical post-position K/V payload plus positions, head/layer and geometry identify sealed pages independently of memory address or process generation. Restored extrema and value norms are rebound to the current PageId. A direct bounded table checks the full SHA-256 identity, rejects invalid metadata, and submits immutable records through the existing asynchronous Store. The owner retains the returned bounds for changing queries; no page hashing or disk read is required per query. The reference uses decoded binary64 K/V rows, and does not yet publish from llama's live CUDA KV owner. Native page sealing, generation invalidation on writes/shift/restore and packed GPU bounds production are required before using this service in live attention, especially before allowing omission. The standalone restart fixture covers identity, mutation, position/model isolation and query reuse. CPU and GPU KV mesh test target names are distinct.

### Independent service admission matrix

- Stock projection remains authoritative unless the replacement passes its existing qualification. The independent `ROOTS_RAX_STOCK_MEMO=1` pilot may be evaluated even with `ROOTS_RAX_FIXED_PROFILE=stock`; a failed memo gate retains stock and elastic KV. The stock memo has no persistent archive yet.
- Native dense memo persistence is opt-in and only attaches after exact memo qualification; its generated dense numerical identity is separate from routed identity and no longer includes a host rebuild timestamp. Full content hashing and linked numerical library changes remain conservative invalidators.
- `--attention stock|recursive|mesh` selects attention independently of projection/memo admission. The new recursive reduction changes arithmetic order, so do not enable it by default until actual stock parity and throughput qualify it.
- The persistent KV metadata reference is a separate bounded service, not an authority for live omission until native generation tracking and bounds qualification exist.

Build the standalone targets `rax-attention-evaluation-check`, `rax-attention-evaluation-cuda`, `rax-kv-mesh-check`, `rax-kv-streaming-mesh-cuda`, and `rax-kv-index-archive-check`. The CPU and CUDA mesh fixtures compile once each. Run the cross-model live smoke with persistent and projection memos isolated, then qualify actual stock memo replay separately. These commits have not been CUDA-compiled or benchmarked in the remote editing environment.

### Unified dense partition persistence (Windows / streaming mesh)

The two branches had separately implemented per-tensor persistence. Use the streaming mesh `BasicGeneralMemo` implementation (GPU/mapped storage, bounded adaptive growth, scored admission, one validated restore, one asynchronous checkpoint owner). Both `configure_partition_archive` and the legacy `enable_partition_persistence` refer to the same archive and `partition_dir_`; legacy status accessors are aliases. Configure the optional archive before final admission, then discard qualification records and restore once. The compatibility route supports older hosts attaching at the retired startup boundary after admission. No archive files are removed or migrated by this merge repair; the existing model/ABI identity policy is preserved. Replacing the shared View declaration requires the matching generic CUDA memo kernel; all affected native targets must be rebuilt. The source merge is verified for duplicate state and interface compatibility, not yet CUDA-compiled.

### Parallel mesh math candidate

The original mesh partitions every two rows across producer, scorer and accumulator warps, paying a CTA barrier each clock. The alternative `kv_mesh::launch_parallel` shares the work among all warps: up to 128 rows per tile, direct packed K/V reads, one block maximum/mass reduction, one numerator integration and one set of segment rescaling factors. It preserves exact unpruned attention semantics, masked VMM safety, GQA, supported F16/F32/Q8_0 formats and sinks. It changes floating point order; the existing production policy is unchanged. The CUDA mesh oracle runs both candidates over the same fixtures. The parallel candidate is reserved for the math replay probe until measured qualification.

## Vulkan-first isolated mathematical replay

See [Vulkan real-model math replay](../native/rax-vulkan-math/README.md). The independent Vulkan-only target compares original packed model tensors, RMS reductions, and post-position Q/K/V from stock Vulkan execution with RAX subgroup compute shaders. Transfer queues provide device-local uploads with explicit queue synchronization. Cooperative matrix availability is reported separately; it is not a dependency or an implemented fast path. The CUDA experiments remain available as historical controls but are not used by this target. No decoder-wide speed or quality claim follows from isolated math results.
