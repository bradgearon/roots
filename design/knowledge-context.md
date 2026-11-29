# Knowledge execution: adaptive context and Astral Stream reuse

Status: design extension; no runtime implementation. Companion to [Knowledge execution](knowledge-execution.md).

## 1. Astral Stream compatibility

Prior Astral Stream v5/v5.1 research work (November 14, 2026) described a persisted project, planner generating up to six tasks, selected Star interviews, integrator, live research journal, scorecards, start/stop/resume, foreground speech priority, WebSocket progress, and bounded group/Stream–Star conversation windows. Recovered logs describe AV1 PLAN/TASK/SAY/PAIR records and later NOTE/CLAIM/CALC/BOND/NEXT/EXPORT integration, with source manifests and provenance. These are historical design/log findings, not verified source code. The exact bradgearon/six-stars repository was not available through the connector; bradgearon/the-six-stars and bradgearon/six-stars-science were accessible, but the executable Astral Stream patch/branch was not located. Do not claim code reuse until its source is recovered. The [research workspace](https://github.com/bradgearon/six-stars-science/tree/main/docs/stars-research) and [question records](https://github.com/bradgearon/six-stars-science/blob/main/docs/living-computer/06_Six_Stars/research_questions.txt) are useful reference fixtures; preserve their source/version and permissions.

Map PLAN/TASK to typed stage descriptors; interviews to specialist execution; NOTE/CLAIM/CALC/BOND to candidate artifacts with source IDs, calculations, claim status and relationships; NEXT to an optional bounded new research need; EXPORT to report artifacts. Adapt AV1 at the edge rather than reimplementing an engine, journal, scheduler, or transport per persona. Preserve distinction between generated hypotheses and verified scientific observations. Reuse useful parsers and templates only after source review and tests. Foreground translation/speech and user-initiated work keep independent resource reservations.

## 2. Fast micro-cognitive loop controller

Reuse the existing [FunctionGemma operator](functiongemma-operator.md) approach and exact verified model identity; the Android prototype has a 2048-token context and 160-token output budget, serialized generation, Q8_0 model. Desktop adapter qualification remains necessary. Keep one tiny CPU-resident control slot if resources permit; do not require large models to decide routine progression. Never give it full research history or arbitrary tool definitions.

Inputs: compact state card (current objective/ref, stage, unresolved IDs, latest structured observation, permitted next action IDs, remaining budget, engine readiness and evidence coverage); output: one validated function call or abstain. Proposed minimal operations, presented as stage-scoped schemas:
- advance(stageId)
- retrieve(queryId, sourceScopeId)
- expand_context(recordId)
- fold(branchId)
- investigate(questionId, capabilityId)
- validate(artifactId, checkId)
- finish(outcomeId)
- abstain(reasonCode)

The runtime computes eligibility, validates identifiers and scope, enforces budget, handles promises, cancellation and lease state deterministically. If there is exactly one legal transition, take it without an inference call. FunctionGemma proposes transitions only where there is a real choice. If the proposal is invalid, unavailable, repetitious or uncertain, use deterministic safe fallback or escalate to coordinator; never auto-grant permissions. Only validated completed artifacts feed new stages. No recursive unconstrained agent loop. Start with fixed workflows, then compare dynamic routing with static scheduling. Task-specific fine-tuning is a later measured improvement, using labeled synthetic and reviewed decisions, held-out workflow families and abstention tests. Do not conflate small model tool syntax with correct decisions.

## 3. Context is a projection, not a transcript

Add a ContextCompiler owned by Roots; request stage and authorized snapshot go in, model-specific context manifest + serialized prompt go out. Durable artifacts keep complete source records. Logical levels:
- L0 pinned: task, exact objective, constraints, permitted operations, expected output schema, essential user corrections; never compressed away.
- L1 working: current unresolved question, live structured state, recent results needed for this stage.
- L2 graph/branch: findings, supporting/refuting evidence, dependencies, assumptions, failures, decisions, task summaries, source IDs.
- L3 original: versioned source passages, original files/observations, tool output, full journal and stage artifacts, recovered on demand.

ContextNode: nodeId, type, source/ref/digest, scope, revision, token estimates by tokenizer, entities, content/summary ref, evidence status, time, retention policy. Typed edges include depends-on, supports, contradicts, derived-from, answers, same-entity, supersedes, prerequisite. Keep edge confidence and author; similarity is not proof. A fold is a reversible change in active context: retain immutable source IDs, essential claims, uncertainty, contradictions, missing evidence and dependency pointers. Do not discard original evidence merely because it is folded. Revocation/delete removes access to originals and derived projections as applicable.

ContextRequest: requestId, stageId, role, objectiveRef, query/entity refs, required record IDs, authorized Tree/evidence revision, exact engine profile, context limit, output/reasoning reserve, allowed source scopes, prior manifest ID. ContextManifest: selected record IDs and exact revisions, chosen detail level, ranking components, omitted/truncated IDs and reasons, token counts, template/hash, serialized prompt digest and context budget. No private raw context in lifecycle logs. Model adapter can request bounded expansion by ID only under same authority.

Selection:
1. Pin hard constraints, objective and required artifacts.
2. Build task-stage query; retrieve eligible scoped Roots records via lexical BM25/FTS where available and embeddings where qualified; add relevant declared Axon evidence and authorized repository/literature sources.
3. Combine relevance, evidence quality, dependency coverage, novelty, contradiction/alternative coverage, recency where relevant, and existing Wave allocation as a prior. Separate prior from authority and truth; deduplicate by source/content, not wording alone.
4. Follow typed graph edges to include necessary premises, definitions, unit/context constraints, source anchors and adverse evidence. Rerank only bounded candidates with a qualified small encoder or late-interaction adapter. Select dependency-closed groups subject to token budget, not just the top K fragments; give required counterevidence protected capacity.
5. Build the prompt in stable order: versioned role/instructions, objective/constraints, selected evidence with stable IDs, stage question/output schema. Use model tokenizer and real chat template to count; reserve generation/reasoning/special-token overhead. If pinned required content doesn't fit, split the task or report CONTEXT_INSUFFICIENT; never silently truncate it. Record context decisions and allow inspection/replay.

Example context profile budgets (initial tuning targets, not measured requirements): FunctionGemma 2048 total tokens, compact state + short tool schema; Quark 4096–8192 when supported, one question with necessary original evidence and equations; Qwen coordinator 8192–16384 where compatible, selected claim/evidence graph and decisions; Laguna coding stage 8192–16384+ if qualified, relevant symbol definitions, callers, contracts, selected test output and current diff, not entire repo. Budget adaptively based on actual token use and task demands; do not assume every profile supports these limits.

## 4. Research methods to borrow

- ReCAP, September 30 2026, https://arxiv.org/abs/2609.40118 : persistent context graph with cached historical importance/dependency links and current-query relevance. Paper reports major compaction/restoration latency savings and roughly half the historical context in tested tasks. Start with explicit typed dependencies + query relevance and existing Wave prior; attention-derived importance is an optional measured adapter, not causal truth. Existing Element Flow logs group-energy aggregates, not per-token attention or dependency links, so cannot be substituted for ReCAP.
- Context Folding (ICML 2026), https://proceedings.mlr.press/v306/sun26x.html : bounded subtask branch and return summary; paper reports up to 10x smaller active context in its trained agent. Roots can implement explicit branches/fold/expand using stored artifacts without model retraining first; benchmark actual quality.
- Folio, November 12 2026, https://arxiv.org/abs/2611.16627 : recoverable multi-resolution context folding, short turn note, full event manifest, captured sources linked through handles. Especially close to Roots' durable history. Persist notes and manifests as part of normal stage completion, fold programmatically without re-reading all history, recover original pages by ID. Preprint results are not Roots benchmarks.
- Model-driven context API (NVIDIA ooa study, November 25 2026), https://arxiv.org/abs/2611.34147 : model chooses when/what to compact, with optional cache editing. Add bounded context API first; consider actual KV editing only after separately pinned runtime supports it. Preprint and model-specific benefits.
- LLMLingua-2 / LongLLMLingua, https://www.microsoft.com/en-us/research/project/llmlingua/ : optional extractive compression for noisy prose. Preserve source offsets, numbers, units, equations, negations, code, exact instructions and claims/contradictions; no lossy compression for protected material. Benchmark against normal retrieval and folding before adding another runtime.
- llama.cpp server prefix caching, https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md : reuse exact common prefixes on the same compatible engine/context; distinguish model residency from KV residency. Verify against actual pinned b11960, no automatic upgrades. KV is model/runtime/tokenizer/template/position/backend/config scoped; cannot transfer between Qwen and Quark or users. Treat cache as disposable, invalidate on revocation and relevant identity changes; no cross-scope reuse of private context. No promise arbitrary reorder or middle edits can reuse cache correctly. Consider advanced prompt choreography only after baseline, https://aclanthology.org/2026.tacl-1.13/ .

## 5. First science run and diagnostics

A safe initial fixture is a digital passive membrane RC calculation. Planner creates subquestions (define equation, derive time constant, compare analytic response against simulation). Evidence provider returns a source-bound excerpt and simulator artifact. Context compiler gives Quark only the equation, units, assumptions, relevant source IDs and subquestion; Qwen critic receives claim, source and computation independently, not every prior response. FunctionGemma sees a short stage state and chooses validate, retrieve missing information, investigate a contradiction, advance or finish. Completed subtask folds to structured claim/calculation with links; final synthesis can recover the original inputs.

Show current stage, selected engine, actual context tokens, pinned vs retrieved vs folded counts, context graph/manifest, source coverage, cache hits, load and prefill latency, output tokens, queue time, decision confidence/invalid call rates, iteration/stop reason, and candidate Tree result. Compare full-history baseline, top-k retrieval, graph + folding, and FunctionGemma adaptive vs deterministic controller using fixed model settings and independent science checks. Measure claim/evidence accuracy, contradiction and constraint retention, unit/number exactness, recovery correctness, context tokens, time and memory. Include adversarial retrieved instructions, deleted/revoked evidence, oversized pinned context, crash/restart, and deterministic fallback tests. No automatic scientific truth promotion, physical actuation or public publication.

Implementation order: ContextManifest and fixture context compiler; structured stage artifacts and deterministic folds; FunctionGemma control adapter with bounded operations; graph retrieval/dependency closure and expansion; same-model prefix caching; optional reranker, compressor and attention-derived scores after benchmarks. No new runtime pins or downloads in this design commit.
