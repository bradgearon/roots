# Anaiero RAX KV mesh — persistent activity and sensitization

Technical design and implementation plan — 2026-12-16. Companion to
[RAX KV execution](rax-kv-execution.md) and
[Elastic streaming KV mesh](../native/rax-reference/KV-MESH.md).
This is the intended architecture, not a claim of completed native
integration, GPU qualification or measured performance.

## 1. Scientific foundations

The KV cache is the cooperation of IGFBP2, IGF2BP2 and Arc, integrated
with RAX projection, attention evaluation and the existing KV residency
owner. These are biologically inspired software roles, not a claim that
the proteins literally implement a transformer cache or constitute an
established biological pointer/retrieval system.

| Evidence | Engineering design |
| --- | --- |
| Dewa et al. [1] found that an initial experience in mice primes astrocyte ensembles through sustained state changes including increased noradrenaline receptor expression. Later recall combines local engram and long-range noradrenergic signals, inducing IGFBP2 and stabilizing memory. | Cache the initial activity for later sensitization application. Separate priming from independently confirmed recall. IGFBP2 is the adaptive index and coincidence interface. |
| Excessive sensitization can strengthen memory at the expense of specificity [1]. | Bound reinforcement, preserve context discrimination, decay and negative evidence; protect cold relevant pages against hot irrelevant associations. |
| IGF2BP2/IMP2 is enriched in developing axons and binds particular RNAs associated with axon guidance [2]. The IGF2BP family regulates RNA stability and translation [3]. | Selectively bind, protect, transport or locally evaluate the appropriate versioned executable operand. |
| Arc is activity-induced, preferentially captured at inactive synapses via CaMKIIβ and implicated in AMPA receptor removal [4]. It also participates in homeostatic scaling [5]. | Evidence-based inverse tagging, retention, demotion and homeostatic regulation of memory/bandwidth; no alteration of model weights or attention math. |
| Arc forms capsid-like structures that can transfer RNA between cells [6]. | Authenticated immutable packages of operands, reconstruction manifests and activity knowledge for authorized movement. |
| QUEST uses componentwise key extrema and the live query to rank KV pages [7]. | Keep a conservative query-aware mathematical bound and extend it with a separate persistent adaptive predictor. |
| Flash-Decoding evaluates separate KV segments and combines rescaled partial results [8]. | Near-data execution, compact partial states and exact recursive reduction across pages/devices. |

Central requirement: **RAX caches the activity itself for later
sensitization application**, not merely its numerical output. RAX learns
how the model uses memory without retraining the model. The biological
first-stage priming precedes IGFBP2 expression; our IGFBP2 service
encompasses the sensitized index rather than equating the two stages.

## 2. Three cooperating authorities; one KV owner

Retain existing C++ namespaces and header boundaries. Biological names are
logical service names, not requirements for separate processes, memory
managers, kernels or devices.

| Logical service | Existing anchor | Responsibility |
| --- | --- | --- |
| IGFBP2 — KV Index | `native/rax-reference/kv-attention-index.h` | Immutable page identity, key bounds, adaptive eligibility/recognition, associative and temporal lookup, versioned index publication. Metadata only. |
| IGF2BP2 — KV Retrieval | `kv-retrieval.h`, `kv-page.h` | Select admissible executable representation, resolve/bind, recruit, prefetch, hydrate, transfer or dispatch near data, with owner-managed lifetime. |
| Arc — KV Activity and Remodeling | `kv-activity.h` | Record actual activity, confirm usefulness, decay, inverse tag, consolidate, regulate tiers and propose migration/packaging. |
| RAX Sensitization (proposed logical API `rax2::kv::sensitization`) | Extend activity and existing routing/persistence contracts | Durable activity observations, eligibility, recall confirmations, learned associations and restored index snapshots. |
| RAX Attention Evaluation | `attention-evaluation.h/.cuh`, `kv-mesh.cuh`, `kv-quantized-page.h`, `roots-rax-attention-hook.h` | Borrow operands; calculate scores and partial states; merge and report contribution. |
| RAX Projection and existing KV residency | Existing exact projection/routing memo and `roots-kv-vmm.h` | Supply Q/K/V, qualified memo results and physical allocations; commit, seal, version, lease and retire pages. |

```text
 RAX projection / current query / KV owner
          | actual activity / page metadata / dependencies
          v
 IGFBP2: bounds + sensitized index ---> IGF2BP2: bind / recruit / dispatch
          ^                                     |
          | immutable snapshots                 v borrowed operands / ready events
 RAX activity + sensitization archive <-- Arc <-- attention + recursive merge
          ^                              |             |
          +--- async consolidation ------+             +--> output projection
                                         +--> owner: retention/migration proposals
```

Fast plane: device-local lookup, address binding, qualified exact memo
lookup and the existing supply/discern/integrate warp pipeline. The
supply warp reads or dequantizes admitted operands; discern warps compute
QK using shuffle reductions; integrate accumulates online softmax in
registers. RAX/quantization publishers may overlap independent work
when graph dependencies allow. No additional per-tile kernel, disk
access, device-wide barrier, full score matrix or synchronous host
index lookup. The indexer can learn on a slower device or host thread,
but its hot lookup uses an already-published device-local snapshot.

Intermediate plane: bounded GPU descriptor tables, queues and ready
events, double-buffered snapshots, optional concurrent retrieval/DMA.
Use warp shuffle within a warp, block barriers within a CTA, and proper
release/acquire visibility or events across streams/devices. No global
spin wait on an unscheduled producer CTA. Persistent/cooperative kernels
require independent occupancy/progress qualification; graph capture and
replay must respect dependency and pointer lifetime. A demand fault
must resolve its required payload or valid fallback; a missing prediction
or telemetry record must never block numerical execution.

Slow plane: Arc and RAX consolidation, archive writes, placement and
learning run independently after completion. Readers retain owner leases
and older snapshots until their stream events retire. If an activity
queue fills, coalesce/drop speculative observations with counters, not
attention operands. Never make the index-learning thread a critical-path
broker or introduce a second memory owner.

## 3. Persistent two-stage sensitization

Three distinct record classes:

- Numerical memory: qualified exact execution memo, prepared operands,
  page contents and query-specific attention states.
- Activity memory: actual invocation and dependency/order observations,
  attention contribution, demand/prefetch outcomes and measured cost.
  Persist observations as well as their compact aggregates.
- Sensitization memory: eligibility traces, confirmed recall statistics,
  coactivation and temporal successors. Approximate matching is allowed
  here only for prediction, placement and scheduling.

Lifecycle: unseen -> observed/primed -> related recall candidate ->
confirmed -> consolidated -> decayed/demoted. On first execution, record
activity and create eligibility even if the numerical operation was
not memo-admitted. On a later related query match the trace using a
bounded activation signature, page/operation class or dependency context.
Require both local measured activity and independent usefulness feedback
(e.g. verified exact hit, consumed prefetch, avoided transfer or wait).
An issued prediction, unconsumed prefetch or repeated observation of one
request is not confirmation. Count distinct event/request identities and
deduplicate replay on restoration. Distinguish measured zero mass,
masked, cancelled, not evaluated and unknown; approximate selection
must not teach that an unobserved page is irrelevant.

Illustrative bounded update (tunable, not a biological law):

```text
 decay(dt,h) = 2^(-dt/h)
 eligibility' = clamp(decay_e * eligibility + eta_e * observed_signal,0,1)
 confirmed_signal = related_activation * independent_usefulness
 confidence' = clamp(decay_c * confidence + eta_c * confirmed_signal
                     - eta_n * negative_evidence,0,1)
```

Track contribution, recall confidence, retrieval cost and uncertainty
separately. Use distinct short/long half-lives, decay inactive associations,
clamp outliers and limit the predictor's influence. Arc consolidates
repeated observations into sufficient statistics while retaining
positive/negative evidence and relevant recent raw events. Periodic
full-evaluation probes or held-out workloads detect self-reinforcing
selection bias. The generation-local exponential decay in the existing
`kv-activity.h` is a starting point, not yet this full protocol.

## 4. IGFBP2 — persistent QUEST-style and associative index

Sealed index entries include model-scoped semantic page identity, layer,
KV head, logical range, generation, encoding/precision, actual key
min/max or other qualified conservative bound, maximum value norm,
residency locator/version, retrieval cost and sensitization references.
Build bounds while writing/sealing K/V on the producing device. Keep
mutable tails conservative until their metadata is published. Use the
post-position representation; bound metadata rounding outward and
account for mask, scaling, softcap, bias, sinks, sliding windows, GQA
and architecture-specific transforms. Unknown/stale bound is +infinity;
exclude exactly masked tokens only when the mask proves it.

For page P and coefficients c_j = scale*q_j, QUEST-style upper bound:

```text
 B_P(q) = sum_j max(c_j*Kmin[P,j], c_j*Kmax[P,j])
 b_P(q) = monotone_model_transform(B_P) + max_eligible_mask_bias + margin
 logU_P = log(n_eligible) + b_P
```

Use only monotone transformations for this bound; otherwise refine.
Exact policy evaluates every visible row. Bounded policy combines
omitted upper mass with the evaluated recursive state in log space:
logD = m + log(D), logU = logsumexp(logU_P for omitted pages).
Omitted mass <= sigmoid(logU-logD). Local vector error from omission
<= 2*Vmax*omitted_mass, with Vmax covering all evaluated and omitted
values in the selected norm, including the admitted sink convention.
Add certified quantization/reduction margins and refine if the bound
or denominator is unknown. Zero tolerance evaluates all visible pages.
This local bound does not guarantee token parity or model-wide quality.

Sensitization is a separate signal, not a modification to the bound.
Example speculative scheduling rank:
normalize(B_P or logU_P) + alpha*S_P(q,t), with bounded, tuned alpha.
S combines activation match, eligibility, confirmed recall, temporal
successors, coactivation, observed attention mass, retrieval cost and
confidence. Prefer estimated saved stall minus preparation, transfer,
pollution and scheduling cost. Preserve reference demand bound order
with activity as a tie-break until alternate ordering is qualified;
any alternate bounded demand order maintains the complete unevaluated
mass certificate. No fixed Top-K or learned-only omission in exact mode.

Associate page/operation patterns through actual observed execution:

```text
 C_ij(t+1) = lambda(dt)*C_ij(t) + a_i(t)*a_j(t)
 T_i->j = decayed successor count / observed predecessor opportunities
```

Distinguish same-query coactivation, temporal order and verified
producer-consumer dependency; correlation is not proof of causation.
Maintain sparse directed edges, adaptive coverage by measured utility
and byte budget, bounded lookup work and confidence/decay, not a dense
O(pages^2) matrix or an arbitrary fixed per-tensor retention ceiling.
A learned cross-session class may prefetch a candidate sequence but
never grants exact operand or memo reuse without semantic validation.

## 5. IGF2BP2 — selective binding and near-data execution

Bind the most suitable *admitted executable representation*, not
necessarily an expanded copy of the original tensor:

- Borrow resident F16/F32 or other policy-compatible payload by address.
- Bind a qualified packed operand with prepared integer query; avoid
  expanding all K/V. Exact and lossy policies have distinct identities.
- Reuse qualified exact RAX operation/projection output or query-specific
  attention state. Reconstruct only with all required inputs and
  verified execution identity.
- Restore a lossless page or admitted representation from RAM/NVMe.
- Transfer an operand via qualified peer/staged DMA or dispatch the query
  to the authorized device holding it and return a partial state.

Cost model: queue wait + transfer + preparation + compute +
synchronization, constrained by correctness, memory, authorization
and measured benefit. Demand capacity is reserved; speculation
is cancellable, bounded and lower priority. Use supported direct/peer
access with registered mappings, topology/driver qualification and
completion/visibility fences; fall back to bounded host staging.
Never export raw pointers across address spaces or execute arbitrary
remote instructions. The existing owner grants a generation-specific
lease; retrieval resolves, binds and publishes completion, not ownership.

For disjoint eligible page p, s_i = transformed scaled QK + mask:

```text
 m_p = max_i(s_i)
 D_p = sum_i(exp(s_i-m_p))
 N_p = sum_i(exp(s_i-m_p)*v_i)
 M   = max_p(m_p)
 D   = sum_p(exp(m_p-M)*D_p)
 N   = sum_p(exp(m_p-M)*N_p)
 A   = N/D
```

Empty pages have (-infinity,0,0) and merge as identities. Normalize once;
all-masked/sink semantics follow the admitted model. Evaluate every
visible row in exact mode, subject to floating-point reduction order.
Validate same query/head/mask/policy, identity and disjoint partition
coverage; reject duplicates, invalid states or late retired responses.
Finite sinks are counted exactly once. Partial state is query-specific,
not reusable for merely similar activations.

Measured page attention mass after merge:
exp(m_p-M)*D_p/D when D>0. Arc records it with exact or conditional
(approximate selection) provenance, without building a full attention
matrix. Observe asynchronously without mandatory per-page host reads.

For n tokens with dimensions dk,dv, sending one FP32 query plus one
FP32 partial state costs approximately 4*(dk+dv+2) bytes versus
2*n*(dk+dv) for F16 K/V, per participating head before amortization,
sharing and protocol overhead. Benchmark compute/queue/event/transport
cost before admitting remote dispatch; this is not a speedup claim.

## 6. Arc — remodeling, consolidation and packaging

Inverse tagging demotes repeatedly low-value resident entries relative
to observed useful activity, not merely infrequent lookups. Homeostatic
policy controls VRAM/RAM/NVMe occupancy, bandwidth, trace volume and
speculative pressure according to measured net benefit. Use hysteresis
and cooldown to avoid thrashing. Demotion changes residency, representation
or storage, never the model weights or exact attention weights. Required
exact context must remain losslessly recoverable; never delete it just
because the page has little historical attention.

Capsid-inspired packages contain typed, independently validated sections:
immutable operands, exact or qualified RAX bindings, key bounds,
optional summaries, activity/association records, reconstruction
manifest, content hashes, identity/version, lengths and authorization.
An activity-only package need not disclose numerical payload. Package
and movement use existing [private Axon memory RPC](../design/memory-fabric-rpc.md)
and authenticated owner/lease protocols. No automatic sharing of private
contexts or traces; loss of speculative metadata is safe, loss of
required exact operands is not.

## 7. Activity schema, persistence and restore

Extend existing `ActivityTrace` and `Sensitization` without breaking
generation-local reference contracts. Proposed durable activity schema:

```cpp
// Illustrative contract, not an implemented ABI.
struct RaxActivityTrace {
    ScopedModelPolicyId scope;
    DurablePageId page;
    OperationId operation;
    ActivationSignature activation; // predictive only
    LayerHeadPosition location;
    TraceId event, predecessor;
    RequestEpoch epoch;
    uint64_t monotonic_tick;
    float attention_mass;           // with exact/conditional/unknown provenance
    float retrieval_cost_us;
    uint64_t bytes_moved;
    ObservationFlags flags;         // demand/prefetch/consumed/hit/miss/cancel
};
```

Include schema/build/adapter/numerical identity, sequence role, executable
binding/dependency when available, portable checkpoint age/time, confidence
and measured stall. Runtime generation IDs and physical locators are not
durable content keys; validate model-scoped durable identity and remap
to current owner/version on restore. No raw device addresses or activation
samples by default.

Use compact typed binary records through existing routing/persistence
infrastructure with separate namespaces for exact numerical records,
activity and learned relationships. The existing
[RAX cognition trace](../native/rax-reference/COGNITION-TRACE.md) informs
schema/identity but diagnostic JSONL/synchronization is not the production
capture path. Aggregate device-side where economical and drain after
completion; asynchronously checkpoint immutable copies using bounded
nonblocking writer admission. Maintain dirty records under backpressure,
deduplicate events, detect corruption and recover committed prefixes.
No synchronous disk writes, unbounded RAM growth, whole-archive scans
per turn or per-page device-to-host waits.

Design default: persistent local activity and qualified sensitization
across process/session restart, subject to existing persistence controls,
clear/disable, privacy boundaries and quota. This does not turn opt-in
numerical memo policies into default admission. Raw tensor samples and
peer sharing remain explicitly authorized. Restore a compact manifest/
index early, lazy-hydrate records and decay on elapsed time; readiness
must not wait for an entire archive. Keep operation memo, routing memo,
KV prefix restore, attention-state memo and activity/sensitization
restoration independent, with separate counters and invalidation.
Adaptive cache coverage grows within byte/work budgets; persistence does
not mean retaining an unlimited resident working set.

Numerical exact keys bind model/adapter/engine/numerics, full query
identity, context/positions, scale, mask/bias/softcap/sink, layer/head
and actual page content/version. Fingerprints accelerate verified
equality, not substitute for it. Reset, rewind, write, shift, restore
and policy/model changes invalidate affected identities and states;
physical relocation alone preserves immutable content. Learned pattern
restore also requires compatible model/layout/schema and user/security
scope, but never authorizes a numerically different exact hit.

## 8. Integration and acceptance plan

Preserve the agreed numerical sequence: (1) exact recursive attention,
(2) quantized integer execution and bounded page selection, (3)
approximate accumulated integrals. Introduce activity learning in exact
mode first, without numerical effects.

| Increment | Deliverable / gate |
| --- | --- |
| 1A: exact evaluation | Finish actual CUDA compile/run qualification for recursive/mesh versus stock and independent oracle: logits, tokens, masks, GQA, tail, softcap, sinks, split/merge. Stock fallback retained. |
| 1B: activity persistence | Wire page sealing/retirement and actual attention/RAX feedback to Arc, bounded asynchronous journal and restart restore. Demonstrate recorded/restored events, unchanged outputs and existing memo replay. |
| 1C: sensitized index | Implement priming/confirmed recall and sparse temporal associations; immutable device-local snapshots; IGF2BP2 demand-first prefetch. Test repeated, novel related and unrelated prompts; disable learning without affecting exact outputs. |
| 2A: integer execution | Qualify actual packed GGML operand layouts, prepared Q, integer dot/wide accumulator and value accumulation; error vs original reference and overflow bounds. Existing mesh Q8_0 dequantization is not integer-only attention. |
| 2B: bounded selection and tiers | Conservative bounds/refinement, quantization/error budgets, exact escape; compare QUEST-style bound-only against sensitized scheduling. Near-data execution and DMA only after independent topology and break-even gates. |
| 3: accumulated integral representations | Qualified feature map phi, additive M=sum phi(k)*v^T and Z=sum phi(k); evaluate phi(q)^T M / phi(q)^T Z. Hierarchical summaries with exact recoverable leaves, bounded refinement and denominator/kernel/position/mask qualification. Arc remodels, IGFBP2 indexes eligibility/error, IGF2BP2 binds/refines. Explicit approximation only. |

Test dense and MoE models on actual supported CUDA, CPU and Vulkan paths;
graph replay, context shifts, stale generations, allocator growth,
concurrent requests, restart/corruption, backpressure and tenant scope.
Preserve the model API, stock fallback, current exact operation/routing
memo tests and live prefix reuse. Portable reference tests alone do not
qualify the native hot path. Existing documented experimental routes
and opt-in policies remain unchanged by this design.

Measure cold/warm startup, first-token/second-turn latency, sustained t/s,
p50/p95/p99 demand wait, index time/bytes, trace overhead, actual device
dispatch and replay-aware counters, prefetch hit precision/recall and
consumed/wasted bytes, candidate-to-confirmed rates, false reinforcement,
archive save/restore, exact memo hit rates, peak VRAM/RAM, staged/direct
traffic and bounded local error/logit/task quality. Compare stock,
recursive, mesh, mesh+trace, bound-only prefetch, sensitized prefetch,
Arc remodeling, quantized/bounded and distributed (where qualified).
Distinguish exact result reuse from learned prediction reuse. Disable
or adapt speculation if it costs more than it saves. No performance
promise before measurements on intended hardware.

## References

1. Dewa et al. *The astrocytic ensemble acts as a multiday trace to stabilize memory*. Nature 648, 146–156 (2025). [Article](https://www.nature.com/articles/s41586-025-09619-2); [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12675280/).
2. *IMP2 axonal localization, RNA interactome, and function in the development of axon trajectories*. Development (2016). [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC5004904/).
3. Huang et al. *Recognition of RNA N6-methyladenosine by IGF2BP proteins enhances mRNA stability and translation*. Nature Cell Biology (2018). [Article](https://www.nature.com/articles/s41556-018-0045-z).
4. Okuno et al. *Inverse synaptic tagging of inactive synapses via dynamic interaction of Arc/Arg3.1 with CaMKIIβ*. Cell (2012). [PubMed](https://pubmed.ncbi.nlm.nih.gov/22579289/).
5. Shepherd et al. *Arc/Arg3.1 mediates homeostatic synaptic scaling of AMPA receptors*. Neuron (2006). [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC1764219/).
6. Pastuzyn et al. *The Neuronal Gene Arc Encodes a Repurposed Retrotransposon Gag Protein that Mediates Intercellular RNA Transfer*. Cell (2018). [PubMed](https://pubmed.ncbi.nlm.nih.gov/29328916/).
7. Tang et al. *QUEST: Query-Aware Sparsity for Efficient Long-Context LLM Inference*. ICML/PMLR 235 (2024). [Paper](https://proceedings.mlr.press/v235/tang24l.html).
8. *Flash-Decoding for long-context inference* (2023). [Technical description](https://crfm.stanford.edu/2023/10/12/flashdecoding.html).

Related: [Poetic Lotus paired K/V paging](../design/poetic-lotus-cuda-pages.md).
