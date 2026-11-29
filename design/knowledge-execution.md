# Knowledge execution: Axon desires, engine leases and scientific workflows

Status: design proposal for feature/knowledge-execution; no runtime changes. [Astro resource policy](astro-allocation.md) owns budgeting and willingness independently of Axon. See [adaptive context](knowledge-context.md).
Repository: Roots (Wds.Roots.Host / native Tree Core).
Consumers: local text, Axon subscriptions, Tendrils, Anaiero (optional client).

## 1. Architectural decision

Roots owns knowledge desire, selection, execution and provenance. Anaiero is a client, not a second scheduler. Add a desktop Knowledge Execution service, not another general-purpose agent framework. A request can originate from a manual text box, an explicitly authorized Axon desire, a Tendril, or a local Anaiero request. All converge on the same finite workflow runner, engine registry, model lease manager, work/promise projection and result contract.

The existing Knowledge Wave ranks knowledge; it is not authorization to run inference. Astro resolves owner-local willingness, budgets, resource grants and environment observations; Axon expresses intent without a resource allowance. Existing Axon topic allocations are signals for scheduling, not executable instructions. No change to model weights or GGUF knowledge encoding is required.

Reuse:
- [Runtime Axon](runtime-axon.md), KnowledgeWave, AxonSubscription: topic allocation, local evidence and authorized published peer retrieval.
- [Tree Work](../native/tree-core/WORK.md), src/Wds.Roots.Tree/WorkPromises.cs: durable jobs, priority, lease fencing, terminal state and reconnect projection.
- src/Wds.Roots.Host/Runtime/ManagedModelProcess.cs, HostInstanceLease, RuntimePort, ServiceSupervisor: owned child lifecycle, manifest provisioning and readiness.
- IntelligenceBackend: existing loopback chat completion pattern; its fixed model alias, immediate busy response and 75-second timeout remain unchanged for the old endpoint. Extract reusable adapter logic rather than broadening that contract.
- [Tendrils](tendrils.md), [agents](agents.md), [Honeycomb/Whirlwind](honeycomb-whirlwind.md): existing intent, bounded growth, review and retention.
- [Inference runtime](inference-runtime.md): model/backend qualification and hardware profiles.

## 1.1. Shared learning intention: Roots and Anaiero

A user can say "learn about X", "study X and Y", "investigate how X relates to Y", or "teach what you have learned about X" in either Roots or Anaiero. Both are entry points to the same knowledge-desire contract. Anaiero expresses its own scoped learning objectives through the same interface; Roots owns digital execution and retained evidence, while the overarching Anaiero Lotus may coordinate those objectives with the larger system. Acquiring digital knowledge is not evidence that a living neuron has been trained.

A transient question resolves once. A durable Axon subscription expresses a continuing knowledge desire: acquire, transmit, develop, investigate, design, modify or validate knowledge in a scoped topic. The objective can be the owner's or an explicitly shared need that other subscribers wish to support. Do not create persistent subscriptions from incidental questions without the owner's choice. Axon records intent, direction, topic and eligible scope; local Astro resolves resource allocation and willingness. A user-defined Lotus task establishes the undertaking and its intended execution/learning placement; the Lotus coordinator selects and orders questions, monitors gaps and assesses whether a desire has been satisfied or should remain active. Quieting resolves the necessary existing knowledge for each operation. FunctionGemma proposes bounded transitions, not authority, and independently checked outcomes determine progress.

## 1.1a. Lotus as a user task and execution placement

Lotus is both a user-created undertaking and its coordinating runtime role. Do not reduce Lotus to a system-wide scheduler. A LotusTask names the goal, deliverable or learning objective, its attached Axon desires, intended receiving structures, work subject, workflow, success criteria, owner, scope, and lifecycle. A LotusCoordinator advances that task; the same logical task can contain delegated child tasks or move across approved targets without losing its identity. Anaiero's overarching Lotus can coordinate multiple scoped Lotus tasks without granting itself new authority.

Separate who requested the work, who owns the resources, where inference runs, where knowledge is retained, and who/what is intended to learn. These may all differ. An Anaiero may request a research task that runs on a Roots desktop; the result can be returned to that Anaiero's authorized digital knowledge store, while its local biological structures remain uninvolved. Digital result receipt does not prove biological acquisition.

Example proposed LotusTask (local task record; not a new mandatory file format or executable contract):

```json
{
  "schema": "roots.lotus-task/1",
  "lotusId": "study-neural-signaling",
  "objective": "Study neuronal signaling and retain source-linked findings.",
  "axonRefs": ["neural-signaling"],
  "workflow": "science.research.v1",
  "placement": {
    "eligibleTargets": ["my-desktop", "my-anaiero"],
    "policy": "prefer-local",
    "allowDelegation": false
  },
  "knowledgeDestination": ["my-roots-tree", "my-anaiero-knowledge"],
  "completion": {"kind": "reviewed-report"}
}
```

Use a target registry with stable owner-qualified target IDs, target kind (digital host/device, simulator, hybrid system, or registered biological preparation/region/assembly), capabilities, current status, observation scope, placement permission and local Astro binding. Never use an IP address, transient electrode identifier or model alias as durable device/cell identity. A stage placement record includes task/stage ID, chosen target ID, engine/profile or qualified interface, Astro grant and policy revision, start/end receipts, artifact and destination references, execution modality and provenance. Distinguish requested, offered, accepted, actual, and unavailable targets. No inferred automatic biological targeting.

Lotus chooses the intended task placement and can propose an alternative if the target is unavailable. Astro on each eligible target decides resource willingness, capacity and grants. The existing engine pool owns actual model process lifecycles; the local Work service and promises own durable execution state. A target owner may decline or defer independently, with reasons returned to Lotus. In V1 run only on authorized local digital targets and accept remotely published evidence; distributed stage execution is a separately approved later extension. Biological target descriptors are initially simulation or read-only evidence routes, not commands; any physical teaching or other manipulation requires independent laboratory qualification, authorized instrumentation and controls. Record digital execution, simulation and biological observation separately.

Operator task view: current objective and progress, attached Axons, preferred/allowed targets, actual target per stage, current engine, associated Astro allocation domain, knowledge destination, result status and provenance. Show when a requested target is unavailable or the actual target differs; do not silently move private prompts or substitute an engine. User can pause, resume, change authorized placement, or end the Lotus independently of retaining an Axon desire. Task budget remains with Astro, not the Lotus or Axon record. If policy changes, revalidate at stage boundaries, checkpoint and release grants; do not claim live model/KV migration across incompatible runtimes.

The mesh grows through the collective knowledge desires expressed by Axons and the undertakings defined by Lotus tasks. Each participating device, host or qualified biological system has separately scoped ownership, resources and support authority. Local resource control is not equivalent to every biological cell possessing independent subjective choice. A Lotus can span approved targets; no universal global resource pool or automatic delegation is implied.

## 1.1b. Lotus as an executable undertaking: engineering and applied work

A Lotus is a general user-launched undertaking, not merely a study or research session. A user may launch a Lotus to alter a software engineering project, develop a new capability, build an artifact, investigate a defect, validate a design, or study a subject. The task can change an authorized target and produce a concrete deliverable; knowledge acquisition is a supporting process and useful byproduct, not a substitute for completing the task.

Keep three independent references: execution target (where the worker runs), work subject (what it reads or alters), and knowledge destination (where observations/findings are retained). A repository is a work subject, not an inference device. Example: a Lotus launched from Roots or Anaiero requests a change to the Roots host, runs on an authorized desktop with the local Astro policy, uses attached C++/.NET/architecture Axons for source and knowledge retrieval, and produces a tested patch in an isolated worktree. The parent Lotus can delegate bounded child undertakings such as inspect, design, implement, test, and review. The same queue, promises, ContextCompiler, Quieting and specialist engine pool serve each undertaking.

Proposed engineering task record (illustrative, not an executable existing API):
```json
{
  "schema": "roots.lotus-task/1",
  "lotusId": "roots-engine-queue-change",
  "objective": "Add an on-demand inference engine queue.",
  "kind": "engineering.modify",
  "workflow": "engineering.modify.v1",
  "axonRefs": ["dotnet", "inference-architecture", "resource-allocation"],
  "placement": {
    "eligibleTargets": ["my-desktop"],
    "policy": "prefer-local",
    "allowDelegation": false
  },
  "workSubject": {
    "kind": "git-repository",
    "repository": "bradgearon/roots",
    "baseRef": "main",
    "expectedRevision": "resolve-and-pin-at-admission",
    "outputBranch": "feature/lotus-engine-queue"
  },
  "completion": {
    "kind": "tested-patch",
    "requiredChecks": ["build", "targeted-tests", "diff-review"]
  },
  "knowledgeDestination": ["my-roots-tree"],
  "requestedActions": ["read-source", "write-isolated-worktree", "run-approved-tests"]
}
```

Requested actions are not grants. Resolve owner-authorized capabilities, target revision, workspace and allowed paths at admission and revalidate before side effects. A Lotus launched to modify a project should actually edit the authorized isolated workspace when its grants allow, rather than only offer architecture prose. Distinguish read, local write, approved build/test, commit, push/PR, merge and deployment. The user may authorize a bounded set at launch; no new permission is inferred from an Axon, retrieved file, template, model output, or remote peer. Publish branches/PRs only under appropriate granted actions; no implicit merge, deployment, secret disclosure or modification of unrelated repositories. Avoid destructive commands and arbitrary shell execution; approved test runner and sandbox own process/network/filesystem limits. If upstream changed, preserve the diff and require compatible rebase/review; never force overwrite. No models or runtime pins change unless explicitly in scope.

Lifecycle: launch task -> resolve actual repository and base revision -> acquire relevant knowledge via attached Axons and scoped source index -> create a versioned plan -> isolate workspace -> implement incrementally -> compile/test -> inspect diff against acceptance criteria -> bounded repair if warranted -> deliver approved artifact or publish within grants -> record outcome, source revision and validated reusable engineering knowledge. FunctionGemma proposes small next operations (retrieve symbol, request specialist, run allowed check, repair, finish or abstain); deterministic runner enforces permissions, budget and validation. Qwen plans/reviews, coding specialist implements where qualified, compiler/test tools independently evaluate. An untested patch or failed test is a partial/failed outcome, not a completed implementation. Preserve evidence receipts and failed approaches; do not publish proprietary code, private logs or unrelated source data as new mesh knowledge. Only eligible general findings or explicitly authorized artifacts may propagate to subscribers.

A Lotus is satisfied by the requested deliverable or observable outcome, not by exhausting its token budget. It may end while the attached Axon desires remain active; a new Lotus can reuse the acquired knowledge without redoing earlier investigations. Astro continues to own all resource budgets and grants. Extend the operator view to show project/subject, task placement, branch, stage, proposed/actual changes, test status and deliverable. First implementation remains local digital execution; later voluntary remote work requires separately scoped grants and actual ownership/placement receipts.

## 1.2. Network growth through Axons

The same desire can drive both local learning and knowledge expansion in the mesh. Publish a scoped, explicitly shareable desire descriptor under the existing publication policy; this is a request for knowledge, not an instruction to execute another node's code or an allocation of its resources. The public descriptor contains stable issuer-qualified desire ID/revision, topic IDs or allowed labels, direction, requested evidence/capability, status, origin and expiry/retention policy as appropriate. Do not put private raw prompts, local Astro budgets, credentials or unrestricted context in it.

Receiving peers match authorized desires against local published Trees, compact catalog/index advertisements and their own Axon lanes. Existing knowledge is preferred: offer source-linked manifest/delta references and let the requester retrieve only missing authorized records through the existing Axon transport. An independently authorized local execution policy may choose to investigate a gap; its own Astro funds work and its own Lotus coordinates it. No peer receives automatic spending, inference, repository-write or publication authority by advertising a desire. Local priorities and permission decisions do not become network-wide mandates.

Where multiple desires ask an equivalent scoped question, coalesce them into a local investigation with multiple eligible result subscriptions, preserving individual desire identity and different constraints. Use stable request/result/content IDs, question and evidence-revision fingerprints, source provenance, and deduplication. A separately scoped replication/critique task can deliberately repeat work for independent evidence; identical copied results do not corroborate one another. Cross-node scheduling is opportunistic in the initial design, not a globally exactly-once distributed worker queue. Concurrent or offline investigators can publish different useful branches. Peers may later advertise coarse capability and voluntary intent to cover a gap, but remote job delegation/leases remain a separately authorized extension.

Workflow: local or advertised desire -> match known records/offers -> identify missing prerequisites -> Astro eligibility and resource grant -> Lotus/Quieting workflow -> evidence-linked candidate artifact -> independent judgment/review -> authorized Tree commit -> publish eligible manifest/delta -> existing Axon subscriber retrieval -> local deduplication and new index revision -> reevaluate remaining gaps. Distinguish observations, hypotheses, calculations, validation, negative results and unresolved contradictions. Preserve original source, author/engine/template identity, evidence references, lineage and scope through forwarding; do not treat repeated circulation as independent support. Only publication-eligible knowledge travels; private work remains private. Avoid echo loops using stable identities, seen revisions, event coalescing, bounded work/expiry and no automatic reinvestigation of unchanged claims. Existing publication rules continue unchanged; no automatic forwarding of private research inputs or checkpoint state.

This lets a single user's learning intention benefit a whole eligible network, and lets local learning improve from others' findings without a central model or global budget. A mesh may grow knowledge and its relationships even when individual hosts are idle or offline. Compact catalogs and bridge indices help find relevant records, not guarantee global enumeration or delivery. Reconnect and resume from verified manifests/checkpoints using existing sync semantics; expose unavailable, stale and partial coverage. Knowledge growth means improved retained, inspectable evidence and relationships, not a claim that model weights automatically change or that a biological or subjective understanding has been established.

First acceptance: submit the same approved research objective from Roots and an Anaiero client fixture; preserve one common contract. Two peers advertise overlapping interests, one already has evidence and offers it, another independently authorizes a digital investigation of a missing question. Commit and publish an eligible result with its evidence lineage; both interested peers retrieve only missing records, resolve them against their own index and show updated progress. Verify private data isolation, zero willingness/defer, duplicate requests, offline resume, source revocation, conflicting results, unchanged revision suppression and no implied remote execution authority. Use fixture engines first, then the scientific workflow.

## 2. Execution path

```text
Manual text | Local Axon desire | Tendril | Anaiero client
                              |
                  KnowledgeRequestService
                              |
             Lotus task / target placement policy
                              |
         authorized evidence + NeedPlan / Wave priority
                              |
          Astro policy / willingness / resource admission
                              |
         versioned WorkflowTemplate + finite stage graph
                              |
           durable Tree Work + WorkPromises (or transient)
                              |
                KnowledgeExecutionWorker
                      |               |
                EngineLeasePool   Evidence providers
                      |               |
              loopback inference   Roots / OpenScholar / repo
                      +-------+-------+
                              |
              structured artifacts / review / result
                              |
        caller promise / proposed Tree Branch / optional new need
```

No inference from a bare incoming peer record. The owner must approve a local desire and its source, resource and output permissions. A peer subscription for exchange alone remains collect-only. Do not send the private objective, raw prompt, source text or inferred topic to peers by default. Use existing explicit topic grant and scoped published knowledge retrieval. Network inference is a later separately authorized capability.

## 3. Axon desire / request contract

Add a versioned, local execution policy bound to an Axon subscription ID and lane (sidecar initially; do not break the existing .axon wire format). Local manual requests use the same contract without an Axon. Example (proposed; not an executable current file):

```json
{
  "schema": "roots.knowledge-desire/1",
  "desireId": "membrane-model-review",
  "origin": {"kind":"axon", "subscriptionId":"local-id", "lane":"neuroscience"},
  "objective": "Explain the passive membrane RC model and compare predictions with a simulator.",
  "mode": "research",
  "workflow": "science.research.v1",
  "trigger": {"kind":"manual"},
  "priority": 0.7,
  "scope": {"localTree":true,"peerTopics":[],"publicLiterature":false,"repositoryRefs":[]},
  "output": {"retain":"review","publish":false,"modify":false}
}
```

Budget, willingness and allocation are deliberately absent from the desire record. Resolve them via the local [Astro policy and Axon–Astro binding](astro-allocation.md); a strong desire remains unchanged when capacity is exhausted. Modes: collect (existing retrieval), research (evidence and hypothesis), design (architecture proposal), modify (authorized patch proposal; application is a separate capability), validate (assess an existing artifact). Trigger: manual first; on-committed-relevant-evidence and explicitly armed timed eligibility later. Do not create a job on every wave tick; coalesce by desire/version/evidence revision and debounce with a scheduled one-shot wakeup. Relevance, novelty, convergence, explicit priority, queue age, resource cost and deadlines determine rank. Explicit manual foreground requests outrank discretionary background work with aging for starvation prevention; do not demote or preempt leased stages. Wave snapshots remain revision-scoped; model-specific element mappings do not imply weight slicing or activation transfer.

Request identity: requestId, ownerScope, origin, desireId/version, objectiveRef, authorized evidence revision, workflowId/version, resolved profile refs, Astro policy/binding revision and grant refs, idempotency key, deadline, permissions snapshot. Revalidate live authority at each stage and result publication. Persist only what the owner approves; manual text defaults to private transient execution and can opt into private durable history. Durable requests require an authorized private Tree fragment (request anchor) or an explicitly reviewed separate request store; no implicit public remembrance or capture. Jobs refer to fragment IDs, never arbitrary remote resources. Retention and publication are distinct.

## 4. Work and promise composition

Keep one bounded scheduling path for discretionary execution. Durable Work currently keys (fragment sequence, operation, profile), orders by priority/deadline/id, and supports fenced claims, renew, retry, completion, failure and cancellation. It does not yet have dependencies or inference integration. Do not build a second durable stage queue.

V1: one parent Work per durable request, operation=knowledge-execution, profile includes immutable workflow/model/template configuration and request generation. Store a compact checkpoint under the owner with stage input/output refs and stage cursor. Require idempotent checkpoint commit and recovery (if checkpoint + Work completion cannot be atomic, reconcile via stable result IDs before terminal completion). One worker claims parent and advances it stage by stage with lease renewals; only owner time supplies lease timestamps. Acquire Astro resource reservation before engine lease, settle actual usage and release engine and reservation at each stage. At stage boundary, yield/requeue when necessary for foreground work; no dependent child claims in V1. On restart, resume at first uncommitted stage; model calls may repeat after a crash but committed artifacts must not. Do not hold a DB transaction across inference.

State: accepted -> queued -> preparing -> running(stage) -> validating -> review/complete, with waiting-for-engine, waiting-for-evidence, cancelled, failed, expired, needs-review and partial outcomes explicitly represented. Work's existing terminal states remain authoritative; workflow progress/review is a separate projection. A parent terminal record links its result or failure. WorkPromises.Attach(id) semantics to be matched to the actual API; disposing a local waiter does not cancel work. Explicit cancellation/revocation invalidates stage/result authority and fences late completion. Transient requests share the same worker/engine queue and bounded cancellation but do not claim durable restart recovery. Clients subscribe to progress; no busy polling. Bounded retry only for transient infrastructure failures; do not retry model disagreement or fabricated evidence as if an infrastructure failure.

## 5. Engine registry and lease manager

Prefer the existing host's C#/.NET async process/HTTP path. New separate config/knowledge-execution.runtime.json (design only), per-engine profile:
- stable id, capabilities (plan, science-reason, code, synthesis, retrieval), provider kind (llama-server, OpenAI-compatible approved local service, retrieval adapter), exact model artifact/revision/SHA-256, license/terms approval, engine pack revision/hash and backend compatibility.
- executable path under approved runtime root, fixed argument list (not prompt-generated), loopback address/unique port, expected alias, context size, GPU layers, threads, batch, memory/VRAM reservation, load/health/deadline limits, max concurrency, idle release time.
- request settings: temperature, top_p/top_k where supported, maximum output, seed if supported, reasoning flag and provider-specific chat-template options. Keep profile defaults separate from template overrides; validate against profile capabilities and remaining budget. Never append arbitrary command-line switches from an Axon, model or peer.
- provenance: weights, runtime, adapter version, template version, request/evidence digests, resolved parameters, timing, token counters, exit reason. Keep raw private prompt/results out of ordinary logs.

Candidate assignments (not installed or qualified):
| Profile | Role | Candidate |
| --- | --- | --- |
| coordinator | plan/synthesis/architecture | Qwen/Qwen3.8-27B, ggml-org/Qwen3.8-27B-GGUF |
| science-reason | focused single-turn derivation and critique | FirstPrinciplesLabs/quark, validated Q8_0 GGUF first |
| literature | retrieve, rerank, cite and optionally synthesize | OpenScholar adapter; pinned local corpus or approved endpoint |
| code | implement or critique in authorized repo scope | poolside/Laguna-XS-2.1 (GGUF candidate), optional Qwen3-Coder-Next |
| code-retrieval | structural/semantic source lookup | existing repo tools, Tree-sitter/clangd and optional Jina embeddings |
| fixture | deterministic stage responses | local fake adapters for tests |

Upstream references: https://huggingface.co/Qwen/Qwen3.8-27B ; https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF ; https://huggingface.co/FirstPrinciplesLabs/quark ; https://firstprinciples.com/models/ ; https://github.com/AkariAsai/OpenScholar ; https://huggingface.co/poolside/Laguna-XS-2.1 .
OpenScholar is a retrieval-augmented system (retriever/reranker, index, generation), not simply a GGUF. Do not require downloading its full corpus to test the chain. Quark is intended for focused single-turn reasoning, not tool calls or orchestration. The model cards do not prove compatibility with Roots' current pinned llama.cpp b11960; qualify each new engine separately. Do not update existing PLaMo/Qwen weights, engine pins, launch commands, ports, CUDA packages or Android native libraries. If an additional build is necessary install side-by-side under a separate explicit pin after approval. No automatic model download, cloud fallback or paid request.

EngineLeasePool: one async owner for load state per profile (Unloaded, Starting, Ready, Draining, Faulted); concurrent requests await same startup Task; acquire increments active lease count only after readiness verifies exact identity. Reuse resident weights/context allocation where safe; each request receives isolated context. Never unload a model with active generation; drain then release owned process. On cancellation, abort/observe backend completion or terminate owned process before reusing its reservation. A cancelled waiter does not kill a shared startup needed by other waiters. Startup failure faults all affected waiters and cools down; next explicitly eligible retry can restart. Do not kill processes not owned by the pool. Idle unload via one-shot timer, not permanent polling. Reuse warm model when fair; if memory cannot accommodate next stage, evict least recently used idle eligible engine, wait for actual resource release, then load. Start with one large model resident at a time and one generation at a time per engine; allow parallel retrieval and small CPU operations. Use measured memory, context/KV and safety headroom, not parameter count or MoE active parameter count alone. Reserve resources for current translation/intelligence hosts; if independent processes occupy required memory, wait or fail RESOURCE_UNAVAILABLE, never silently stop those hosts. Distinct service/port lease and loopback-only endpoints.

## 6. Templates: small, typed, versioned

Template catalog is data, not a new scripting runtime. Stage descriptors contain id, operation, input refs, profile/capability, prompt template ID/version, structured output schema, timeout, token budget, allowed tools/source scopes, dependencies and stop condition. Resolve and pin entire graph at admission; prompts cannot create arbitrary graph nodes or grant tools. Data references are untrusted content. Validate artifact schema, size, provenance and rights before handing to next stage. Allow bounded repair once for malformed JSON within budget; otherwise mark unresolved.

Initial templates:
- text.answer.v1: authorized context -> coordinator -> result.
- science.research.v1: plan -> evidence retrieval -> focused scientific analysis -> independent critique / calculation check -> synthesis -> citation/claim validation -> review.
- engineering.architecture.v1: inspect authorized repo -> dependency/constraint map -> coordinator design -> coding model critique -> validation/test plan -> review.
- engineering.modify.v1: inspect authorized pinned revision -> design -> patch candidate in isolated branch/worktree -> approved sandbox build/test -> review diff. No push, merge, deployment, secrets access, or arbitrary shell/network action by a model; use explicit scoped permission and an execution adapter. Changes to repository require an owner-approved target/action; no side effects from retrieval-only subscription.

Science prompt examples (versioned templates, not hidden instructions):
- Planner: Given objective and scoped context, identify a finite question, subquestions, evidence requests, alternative explanations, and discriminating checks; produce typed plan, no invented evidence.
- OpenScholar: Retrieve relevant passages with persistent identifiers, exact source/version, quotation or supported claim, location and uncertainty. Return unavailable/missing explicitly. A generated bibliography is not evidence until retrieval verifies it.
- Quark: Answer one self-contained scientific question with supplied evidence, assumptions, equations, units, derivation/result and uncertainty. Return separate predictions and candidate tests; distinguish simulation from observation. No laboratory actuation, clinical instructions or autonomous biological intervention.
- Critic: Challenge assumptions, causal leaps, unit consistency and source relevance using independent inputs. Agreement between models is not experimental validation.
- Qwen synthesis: integrate verified evidence, analysis, contradictions and limitations into claims/hypotheses with traceable source IDs and next checks. Do not manufacture successful experiments, citations or permissions.

Honeycomb = typed durable neighborhoods for question, evidence, models, critique, outcome and retained relationships (not every generated token). Whirlwind = bounded iteration when critique creates a real new question; at most one additional round by default, stop on no new evidence, duplicate goal, expiry, budget or user cancellation. Honey = evaluated beneficial feedback; negative or uncertain outcomes remain separate. Lily preserves prior validated relationships and provenance, Lotus coordinates progression. Write accepted knowledge as a proposed Tree change through existing review/writer path; no automatic publication or self-reinforcing priority from the model's own unvalidated output.

## 7. Interfaces and first end-to-end science test

Desktop first; no Android rebuild required for initial CLI. Proposed CLI (not implemented):
```text
roots-knowledge run --workflow science.research.v1 --text "Explain the passive membrane RC model and verify its predicted time constant against a digital simulation."
roots-knowledge status <request-id>
roots-knowledge cancel <request-id>
roots-knowledge engines
```
Use actual Roots host executable/argument conventions when implementing. Local gateway later (reuse existing authenticated boundary rather than open a raw engine endpoint): submit request -> request ID, status -> typed progress, subscribe -> bounded event stream, cancel -> acknowledgement, result -> scoped artifacts. Anaiero adapter passes an explicit objective, caller/correlation ID, scope and response schema, consumes the result as external knowledge with origin/evidence, not a physical control signal. No port or protocol changes in P0.

First test:
1. Run deterministic fixture adapters, including a small static source bundle with explicit reference IDs; no network or large model downloads.
2. Run Qwen alone for the same question (control), then Qwen -> local/approved literature retrieval -> Quark single-turn analysis -> Qwen synthesis. Use actual source checks and a deterministic analytic/simulated RC comparison, not wet-lab procedures.
3. Use a held-out question set, compare source correctness, unit/derivation errors, uncertainty, novelty, latency, load/unload count, peak RAM/VRAM and output cost. No claim of better science from more model tokens alone.
4. Run the same request through a manual input, a locally armed Axon desire and an Anaiero request fixture. Verify idempotency, consistent output contract and scope.
5. Simulate unavailable specialist, invalid model ID/hash, malformed output, cancellation, permission revocation, low memory, restart, queue saturation and duplicate wave events. Report partial evidence and failure explicitly. Never silently substitute a different model; owner-configured fallback if enabled is named in provenance.

## 8. Work packages (keep implementation small)

| Phase | Implementation | Exit gate |
| --- | --- | --- |
| P0 | This design, fixture task and permission boundaries | review |
| P1 | Desktop execution core, Astro policy/allocator/ledger fixtures, immutable profile/template records, adapter interface, in-memory bounded queue + promises, fixture CLI and unit tests | deterministic text and science run, cancellation, no changes to translation |
| P2 | ManagedModelProcess-backed pool, loopback adapter, readiness, Astro telemetry/reservations, resource admission/idle eviction, explicit local manifests | cold/warm/switch/release test on existing stack; separately qualify each model |
| P3 | Scientific evidence adapter (fixture/local first), structured stage templates, Qwen/Quark chain, validator | comparative science run and inspectable provenance |
| P4 | Durable Work integration and checkpoint/result recovery, event-driven Axon local execution policy and Astro binding/grant reconciliation | restart resumes without duplicate accepted results; coalesced desire; collect-only peers unchanged |
| P5 | Local text UI, authenticated Anaiero client, review/retention in Tree | same request contract, no unapproved disclosure |
| P6 | Launch engineering Lotus, scoped repo context, architecture, actual isolated workspace modifications and approved test executor | tested patch/diff, artifact delivery and explicit action authority; no implicit merge |
| P7 | Bounded Whirlwind iteration and Honeycomb retention | reviewable evidence-linked new needs, budgets and no cycles |

Candidate layout (confirm project conventions in P1): src/Wds.Roots.Host/KnowledgeExecution/ with EngineRegistry, EngineLeasePool, adapters, WorkflowCatalog, WorkflowRunner, KnowledgeRequestService; shared contracts under the appropriate existing protocol project; config/knowledge-execution.runtime.json; versioned templates under config/knowledge-workflows/; tests/Roots.KnowledgeExecutionChecks; no binary or model weights in Git. Existing Work implementation remains native and transport-neutral. New engine processes are opt-in and only launch on a request. No changes to existing model pin or network share semantics. Build and run existing Host/Intelligence/Tree regression checks before merging any implementation.

## 9. Open choices

- Exact pinned GGUF artifacts, engine versions, verified hardware budget and per-model context ceilings: qualification required on the target desktop.
- OpenScholar retrieval provider: fixture/local permitted subset first; optional full index or approved network endpoint after source rights/privacy/cost review.
- Persistent request anchor/checkpoint/result schema: confirm atomic native Tree integration before claiming durable resume.
- Axon local policy serialization and priority normalization: keep compatible with collect-only subscriptions; test against actual desktop/mobile routing.
- Actual evaluation dataset and independent evidence checks: establish before claiming quality improvements.

This is a software design, not an implemented scheduler or a scientific/laboratory protocol.
