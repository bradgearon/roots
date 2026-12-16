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

## Streaming mesh policy

See [Elastic streaming KV mesh](../native/rax-reference/KV-MESH.md). The opt-in `ROOTS_RAX_ATTENTION=mesh` policy runs supply/dequantization, QK shuffle reduction, and online integration concurrently on successive shared-memory tiles within a single CTA; adaptive independent CTA segments emit compact recursive states. This is the existing attention service, not a duplicate KV owner. Resident F16/F32/Q8_0 operands are borrowed directly. Stock and recursive policies remain available; full same-kernel RAX projection/memo publishers and remote DMA are follow-on work. Mesh numerical identity is isolated from both baseline policies.
