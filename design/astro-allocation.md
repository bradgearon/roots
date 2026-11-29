# Astro: willingness, resource allocation and environmental coupling

Status: proposed Roots service and local policy format, not implemented. Companion to [Knowledge execution](knowledge-execution.md) and [Adaptive context](knowledge-context.md). The user-supplied Astral Stream reflection motivates this decomposition; it is interpretive design input, not evidence of biological volition.

## 1. Ownership

An Axon expresses a persistent desire to acquire, transmit, research, design or modify knowledge. It describes direction, objective, lanes, desired outcome, relative intent and authorized data/action scope. It has no compute allowance or authority to spend resources. Keep the existing .axon subscription and peer protocol compatible. An owner-local execution intent sidecar can extend collect-only behavior as in the main plan.

Astro is the local support/allocation service. It owns discretionary willingness policy, budgets, available resources, demand arbitration, reservations, usage and diagnostic return signals. Its role is not to choose a scientific conclusion or to express the owner's goals. A strong desire remains strong when execution is deferred. The same Axon may be fulfilled on different approved hosts with different allocations. Multiple Axons can share an Astro domain. An Axon is not necessarily a neuron and an Astro domain is not necessarily one biological astrocyte.

Lotus coordinates authorized workflow stages; FunctionGemma can propose the next permitted operation, but cannot grant allocation, increase budgets, or override the independent policy and safety gates. EngineLeasePool remains sole owner of model process lifecycle, readiness and active generation. Astro arbitrates grants above it, and uses its actual measured state; do not duplicate engine or work queues.

## 2. File and binding contracts

Owner-local .astro JSON is editable/versioned policy, not a running state file, peer invitation, credential, chemical recipe or memory package. Proposed example:

```json
{
  "schema": "roots.astro/1",
  "id": "desktop-research",
  "revision": 1,
  "enabled": true,
  "pools": {
    "research": {
      "maxConcurrentLargeEngines": 1,
      "maxGeneratedTokensPerRun": 16000,
      "maxStagesPerRun": 8,
      "maxRoundsPerRun": 1,
      "maxWallSecondsPerRun": 1800,
      "dailyGeneratedTokens": 64000
    }
  },
  "allocations": [
    {"axonId":"science","lane":"neuroscience","pool":"research","weight":3,"willingness":0.8},
    {"axonId":"engineering","lane":"architecture","pool":"research","weight":1,"willingness":0.6}
  ],
  "environmentProfile": "desktop-telemetry-v1"
}
```

The numbers are illustrative owner-adjustable design defaults, not current measured capacities or permissions. Use a private policy store and stable Axon IDs; if the existing format lacks suitable IDs, introduce a local registry with migration, not a hash of mutable invitation credentials. No path traversal or arbitrary executable selection from policy. Explicitly bind one active allocation domain per Axon lane/host in V1; named shared pool avoids double counting. Unbound manual requests can use an explicitly selected local default Astro profile, and Anaiero requests map to an authorized caller/domain. Missing policy, duplicate binding, denied scope or invalid revision fails closed; no implicit remote grant. Owner may set allocation to zero/pause, adjust relative weights, raise/lower caps, and inspect actual consumption without rewriting Axons. Share desire or published findings only under existing grants; .astro profiles, ledger and environment measurements stay local by default.

Budget hierarchy: independent device/system reserve (translation, speech, OS, critical service) -> owner pool -> Axon lane binding -> request/stage. Effective allowance is the most restrictive compatible cap and current resource capacity. Policy updates are atomic; existing reservations may be drained or cancelled according to policy, but cannot silently overdraw a revised limit. Keep historical decisions pinned to policy revision; revalidate before new stage and result admission. Token cap counts actual generated tokens, plus input/reasoning accounting as supported; reserve estimate then reconcile actual usage, including failures. Separate wall time, compute seconds, peak RAM/VRAM bytes, network bytes, disk, estimated/observed energy joules and monetary costs (if later authorized); do not sum unlike units. Quotas/rolling windows and actual resource gauges are different. No automatically paid external requests.

## 3. Runtime protocol

Axon -> DesireSignal {desireId, axonId, lane, objectiveRef, direction, desireStrength, waveRevision, evidenceNeed, scope, correlationId}
Astro -> ResourceOffer {requestId, policyRevision, pool, willingness, allowedCapabilities, availableBudgetVector, predictedCostVector, grantId, expiresAt, decision, reasons}
Lotus -> StageResourceRequest {requestId, stageId, profileId, estimatedResources, deadline}
Astro -> ResourceGrant or Wait/Denied {grantId, reservation, reasonCodes, retryEligibility}
Engine/worker -> UsageReceipt {grantId, actualTokens, duration, observedResources, resultStatus, evidenceRefs}
Astro -> SupportSignal {targetAxonId, region/pool, kind, measuredState, deficit, earliestEligibility, uncertainty, provenance}

Desire and willingness are dimensionless policy variables, not subjective intent measurements. Wave priority/novelty/coverage are demand priors. Distinguish owner willingness (configured), current feasible capacity (measured), predicted utility (derived), and effective scheduling weight (computed). Never set willingness from a molecular concentration or infer a person's spiritual state. Rank only eligible requests using weighted fair scheduling by resource cost with aging and explicit foreground class; start with a simple deterministic weighted deficit allocator. Weights govern discretionary service share, not guaranteed instantaneous VRAM fractions. Use bounded normalized scores and explainable reasons; protect fixed essential reserves and hard permissions before scoring. A request awaiting an unavailable engine retains its desire and visible blocker. A model output cannot reinforce its own budget; only independently evaluated feedback can propose policy changes for owner review.

Service-side implementation: AstroPolicyRegistry, EnvironmentProvider, AstroAllocator, ResourceLedger, AstroService with async Acquire/Release/ReportUsage and event subscription. Proposed route: Desire -> eligibility -> queue claim -> stage estimate -> Astro reservation -> engine lease -> actual execution -> usage settlement -> next permitted stage. Avoid holding an engine while waiting for unrelated evidence; release reservations on all failure paths and reconcile expired/fenced grants on crash. Resource reservation and durable Work fencing need an atomic or reconciled contract. Reject stale grants. Engine manager may refuse load on new resource measurements even after grant; release/requeue safely. No permanent polling: wake on request, completion, hardware pressure/availability events, policy edit and one-shot deadline/quota reset. Telemetry sampled at bounded intervals only while needed where event APIs unavailable. Existing WorkPromises remains the completion projection.

## 4. Environmental adapter and biological crosswalk

Separate environment observations from allocations. Desktop provider reports actual free/committed RAM and VRAM, CPU/GPU load, temperature where available, power/energy where calibrated, active engine slots, queue pressure, network availability and storage. Mark unavailable fields unknown; do not synthesize telemetry. AstroEnvironmentSnapshot carries source, units, scope/region, acquisition time, freshness, calibration and measured/simulated/inferred status. Safety-relevant unknowns may defer discretionary work. A simulation provider can model normalized availability independently without claiming real biochemical state.

For Anaiero, define AxonAstroBinding as a typed association, not a universal physical one-to-one mapping: axon/lane ID, Astro domain, optional preparation/cell/synapse/region references, observation channels, mapping version, evidence grade, provenance and permissions. Map measurements through a separate read-only adapter consuming [SustiBus/ChemiBus](https://github.com/bradgearon/ChristEye-Knowledge/blob/main/processes/BIO-04-sustibus-chemibus.md) and [Regulome](https://github.com/bradgearon/ChristEye-Knowledge/blob/main/docs/software/CE-SW-48_regulome_channel.md); preserve raw measurements, modality, molecular form, compartment and time. No biological actuation, dosing or interpretation as literal desire.

| Biological candidate/observation | Digital correspondence to test | Boundary |
|---|---|---|
| Oxygen, glucose, lactate, ATP; MCT1/2/4 | Supply, work/energy availability, transport cost | concentration is not flux or usable capacity; essential Milk independent |
| Kir4.1, Na/K ATPase, EAAT1/2 | Stability, recovery, clearing overload | not a direct software queue or throttle |
| AQP4, water/compartment exchange | Transport/access/environmental state | water movement != knowledge movement |
| Norepinephrine / astrocytic adrenergic receptors / Ca2+ | context-dependent readiness and gain signals | distinct circuit effects; not permission or willingness itself |
| Dopamine, adenosine, CB1/2-AG/AEA, D-serine | outcome salience, modulation, local plasticity eligibility hypotheses | no universal scalar reward or causal mapping |
| Astrocyte processes and neuron contacts | local support neighborhood and many-to-many binding | glial association not evidence of agency or semantic knowledge |

Biological research supports astrocyte participation in metabolic/ionic support and neuromodulation; effort-based decisions involve distributed neural circuitry and multiple modulators, not a single astrocytic will center. Sources: https://pubmed.ncbi.nlm.nih.gov/42335424/ ; https://pmc.ncbi.nlm.nih.gov/articles/PMC11978396/ ; https://pubmed.ncbi.nlm.nih.gov/24138901/ . The crosswalk is a computational analogy, not a validated biological control law or evidence that will is spiritual. Do not couple measured chemistry directly to physical actuation or guaranteed changes in task performance. For live preparations independent care, laboratory safety and approved instrumentation own physiology; Astro only consumes read-only qualified evidence or simulation. Missing/stale samples stay unknown. No formula converting dopamine to a budget or potassium to a token rate. See [Anaiero serine/water/milk architecture](https://github.com/bradgearon/ChristEye-Knowledge/blob/main/docs/anaiero-serine-water-milk-genomic-identity.md).

## 5. Operator surface

Add a desktop Astro panel: editable pools and Axon lane allocations; willingness slider/priority, absolute limits, shared usage, current capacity and reserved headroom; running/waiting work, model residency, projected versus actual resource cost; reason for each defer/deny and next eligibility; pause/resume/cancel and policy revision. Reallocation affects new grants, with explicit handling of active work. Do not expose clinical or biochemical controls as consumer sliders. A separate Anaiero observation view displays raw biological evidence with preparation/compartment, measured status and uncertainty. A policy edit is owner-authorized, not a generated recommendation silently enacted.

## 6. Implementation and tests

P1 fixture-first: policy parser/validator, deterministic allocator and ledger, fake environment provider, existing bounded Work/promise/engine interfaces. P2 real desktop telemetry + resource reservations integrated with process pool, no pin changes. P3 science chain, compare configured weight allocations, cost predictions and actual consumption; P4 durable grant/recovery and Axon binding; P5 UI plus read-only Anaiero adapter; optional simulation-based chemical/environment correspondence later. Keep per-stage template limits as capability constraints, not funding; all budget is resolved through Astro. ContextCompiler receives remaining grant/engine context capacity, not the entire .astro file. Add test coverage for zero willingness, zero available capacity, competing lanes, idle warm engine vs cold, high-priority foreground reserve, no implicit new spend on a budget change, cancellation, stale telemetry, absent biological measurements, duplicate event, crash and reattachment. Report actual allocations and fairness; never claim biological equivalence from a digital test.
