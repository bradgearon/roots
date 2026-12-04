# Development Lotus — implementation and continuation plan

## Purpose
Use a single initial Spark understanding pass over an owner-selected working tree. FunctionGemma selects only intellectual operations: design_architecture (including reusable responsibilities and abstractions), design_experience, design_behavior, implement. The host imposes dependency order and never permits implementation without the owner grant. Reading, researching, focused reasoning and eventual build/test/repair are tools within operations, not FunctionGemma stages.

## Implemented entry points
- Wds.Roots.Api/Lotus/DevelopmentLotus.cs: request/result/action contracts, stage descriptions, FunctionGemma schemas and stage budgets.
- Wds.Roots.Api/Lotus/IntelligenceMappings.cs: development Spark and selector needs, independent of existing cognitive mapping.
- Wds.Roots.Host/Lotus/DevelopmentWorkspace.cs: copy scoped UTF-8 source from the working tree to immutable baseline and staged files; list/read/search/replace/create; SHA-256 precondition and unique match; atomic replacement; BOM and line-ending preservation; manifest of before/after hashes.
- Wds.Roots.Host/Lotus/DevelopmentDocumentation.cs: exact owner-approved HTTPS document retrieval and optional Microsoft Learn discovery; bounded excerpts, indexed sources, no automatic redirects or model-controlled destinations.
- Wds.Roots.Host/Lotus/DevelopmentRunner.cs: structured JSON action loop, sequential stage summaries, bounded focused calls, knowledge evidence and revision-bound validation/repair receipts. Understanding cannot finish without an actual source read if the snapshot contains files.
- Wds.Roots.Host/Lotus/DevelopmentWorkspaceIndex.cs: revision-aware lexical declaration/dependency candidates for common source languages and project formats.
- Wds.Roots.Host/Lotus/DevelopmentContainerValidator.cs: opt-in owner-configured offline build/test provider with isolated temporary files, resource budgets and actual exit receipts.
- Wds.Roots.Host/Tree/DesktopMeshService.Telephone.cs: common scoped need/deliver implementation reused by Development Lotus; explicit bound peers only.
- Wds.Roots.Host/Lotus/PoeticBackend.cs: FunctionGemma tool selection, bounded single-token probability probes and optional Spark Low-mode final-advice generation.
- Wds.Roots.Api/Lotus/DevelopmentReasoning.cs and Wds.Roots.Host/Lotus/DevelopmentAdaptiveReasoning.cs: measured entropy lower bound, stage-level routing, shared extra-token reservations, recovery and advisory receipts.
- Wds.Roots.Host/Tree/DesktopMeshService.Development.cs: owner-local orchestrator, exclusive native slot lease, Astro admission per model, exact compatible checkpoint export/import and text fallback.
- Wds.Roots.Host/Tree/DevelopmentLotusRoutes.cs and DesktopRootsHost.cs: existing loopback administration boundary; no browser-origin or LAN development endpoint.
- tests/Roots.LotusChecks/DevelopmentLotusChecks.cs: model-free scripted operations and filesystem regression checks.

## Run locally
Install compatible local GGUF files for Spark and FunctionGemma and configure the existing intelligence mapping catalog. Preserve all unrelated existing models and needs; add entries of this shape to models and needs respectively. Paths below are placeholders, not automatic downloads. Use a supported llama.cpp engine for the model/template and existing native slot API.

~~~json
{"models":{"spark":{"backend":"native-kv","modelPath":"U:\\models\\spark.gguf","enginePath":"U:\\engines\\llama-server.exe","cacheMode":"exact","questPages":0},"function-gemma":{"backend":"native-kv","modelPath":"U:\\models\\function-gemma.gguf","enginePath":"U:\\engines\\llama-server.exe","cacheMode":"exact","questPages":0}},"needs":{"intelligence.development.spark":"spark","intelligence.development.selector":"function-gemma"}}
~~~

The above is a fragment to merge into the existing version-1 catalog, not a replacement catalog. GPU/CPU choices remain the existing mapping and Astro admission policy. Model files must be distinct; no native weight/cache state is passed between them.

POST /api/tree/v1/lotus/development/run to the running desktop host, with its existing X-SixStars-Token header. Example body:

~~~json
{"run":"66ba37a0-c3ae-4b3c-ab32-8b1bfcf75409","workspace":"U:\\roots","objective":"Generalize the translation overlay into reusable application capabilities","implement":true,"scope":["src","README.md"],"documentation":[]}
~~~

Use a fresh run GUID and existing scope entries. Set implement=false for design only. The request awaits the complete bounded run; a disconnected caller cancels it. Poll GET /api/tree/v1/lotus/development/{run} from a separate local client; GET /api/tree/v1/lotus/development/{run}/workspace returns the staged path. The status journal begins after snapshot creation. A restarted host marks a formerly running journal as interrupted; automatic resume is not implemented.

## Filesystem semantics
The Mesh data directory contains Development/<run-N>/original, workspace, result.json and a transient understanding.bin. The original working tree is never modified. Scope is chosen by the owner; use narrow directories or files, not a drive root. A directory scope permits new source files under it. Snapshots include uncommitted on-disk files. UTF-8 text only; maximum 2048 files, 256 KiB per file, 64 MiB per snapshot. Generated files, dot directories, common credential names and appsettings files are excluded. These exclusions are not a secret scanner; the owner must select non-sensitive files. This is not an OS sandbox against a hostile local process. Do not modify the staged workspace while the runner is active.

Read returns path, revision, first line, total lines and normalized text. Replace must include the observed revision, nonempty uniquely matching oldText, and explicit newText (empty is allowed for intentional removal). Create requires explicit text and a new in-scope path. No delete/rename, model-provided shell commands, original write-back or automatic commit/push. On completion compare the sibling original and workspace directories using git diff --no-index (exit code 1 means differences), or an IDE directory diff. Manually accept only the desired changes after checking original revisions. A selected subset is not necessarily a buildable checkout. The optional validation adapter copies the entire selected staged manifest into a disposable read-only input, not into the original checkout.

## Cognitive context
First Spark session runs the understanding stage with actual read/search observations and a bounded rolling memory. Its final grounded textual summary is durable. The host tokenizes a stable objective+understanding prefix, verifies a common token prefix, and attempts exact slot export using PoeticCache. FunctionGemma runs on a separate model session and receives textual context only. A third session reloads the same Spark provider, verifies the cache manifest digest and exact tokens, restores the prefix for each selected operation, and reuses native cache_prompt where available. Completed stage summaries are appended to subsequent prompts. Cache export/import failure falls back to the durable text summary; numerical state is not a semantic compression or a transfer of weights. Cache files are transient and local. Existing native context is 4096; long objectives, source excerpts or accumulated summaries can exceed it and must fail or be narrowed, rather than silently drop necessary context.

Ordinary actions keep thinking off; optional native Low mode is available only for focused calls. The run has a 15-minute cancellation budget; ordinary generation calls have a 90-second deadline and bounded action tokens. No claims of measured KV reuse or live-model accuracy until qualification.

## Build/test and repair (second increment)

Validation is optional and available only during implement. The owner creates development-validation.json in the same Mesh directory as intelligence-models.json, alongside the existing local intelligence mappings. It is a dictionary keyed by profile ID. The following example uses Docker Desktop with an already installed Linux toolchain image; replace the placeholder full image ID with the value returned by docker image inspect --format '{{.Id}}' <trusted-image>. Use an installed trusted image without credentials; provision SDKs, dependencies and offline caches in advance. No image is pulled by the Lotus.

~~~json
{
  "dotnet-offline": {
    "dockerPath": "C:\\Program Files\\Docker\\Docker\\resources\\bin\\docker.exe",
    "dockerHost": "npipe:////./pipe/dockerDesktopLinuxEngine",
    "imageId": "sha256:<replace-with-64-lowercase-hex-digits>",
    "build": {
      "executable": "/usr/bin/dotnet",
      "arguments": [
        "build",
        "src/Example/Example.csproj",
        "--no-restore"
      ],
      "timeoutSeconds": 90
    },
    "test": {
      "executable": "/usr/bin/dotnet",
      "arguments": [
        "test",
        "tests/Example.Tests/Example.Tests.csproj",
        "--no-restore"
      ],
      "timeoutSeconds": 90
    },
    "memoryMiB": 2048,
    "cpus": 2,
    "scratchMiB": 1024
  }
}
~~~

Set the request's validationProfile to dotnet-offline (or another configured ID). The project path, executable inside the image, and arguments are owner configuration, not LLM output. The model can call validate with no arguments; a finish action also validates automatically. Build must pass before an optional test is run. Each command gets a fresh container and source copy; a test command must perform its own build if needed. The selected scope must contain all required source/project files. The example --no-restore assumes an appropriate offline restore strategy; adjust the fixed commands to your image/project. Native Windows/WDK/Android device validation is not supplied by this adapter.

Sandbox configuration: fixed local daemon, exact pre-installed image ID, no network, read-only image root and source input, non-root UID, dropped capabilities, no-new-privileges, bounded tmpfs for /work and /tmp, bounded memory/CPU/PIDs/logs, no Docker socket or original workspace mount. A constant host-owned wrapper copies /input to /work and invokes the fixed command via argv. This is defense in depth, not an absolute security boundary; trust the local daemon and toolchain image. The container is removed on normal completion and explicitly cleaned up on abnormal termination; unresolved cleanup halts the run and retains its input snapshot for owner inspection. No automatic execution without a profile grant.

Validation receipts record the exact staged manifest SHA-256, attempt, build/test exit/status, timing and bounded diagnostic output. Failure is returned to the same Spark implementation operation for repair. Unchanged failed revisions do not repeatedly execute the commands. Four distinct validation attempts are permitted per run. An edit invalidates prior verification. A configured validation run cannot finish implementation successfully without a passing receipt for the current revision. Build-only profiles establish build success, not test success. The original repository is still untouched.

## Workspace discovery and knowledge

Spark can invoke symbols(query,count) and dependencies(query,count) during any operation. The bounded index is cached by workspace manifest revision and refreshes after edits. It returns file path, line, declaration candidate and source revision, including common C#/C++/Java/Python/TypeScript declarations and common package/project references. These are lexical candidates, not a resolved AST or compiler symbol table. Read original declarations before using them.

knowledge(query) reuses the authenticated scoped need/deliver operation. Local retained fragments are available without peers; explicitly set knowledgePeers to at most three currently bound private identity pins to permit remote topic queries. Only the short topic is sent, not the source tree or workspace path. As before, returned evidence is untrusted and must be verified; experience fragments are excluded by the shared existing path. The owner grants disclosure of model-generated short technical topics to those selected peers. The lexical query filter is not a secret detector.

Set discoverDocumentation=true to permit the experimental Microsoft Learn public search adapter. It sends short model-generated technical keywords to learn.microsoft.com, not the workspace or complete prompts, and returns bounded result titles, links and source indices. Use documentation(source,query) to retrieve an approved source or discovered Learn page and inspect the excerpt. No arbitrary redirects, model-specified URLs, credentials or search endpoints. The public search interface is not guaranteed stable. Search/knowledge results and provenance are retained in the local run journal. Do not enable external discovery for confidential tasks where generated search terms could reveal private information.

Example incremental request: add the following properties to the earlier run request:
~~~json
{
  "validationProfile": "dotnet-offline",
  "knowledgePeers": [],
  "discoverDocumentation": true
}
~~~

## Adaptive reasoning (third increment)

FunctionGemma's operation catalog is unchanged. Within each Spark operation, use the existing focus tool with an optional focusKind:

~~~json
{"action":"focus","focusKind":"knowledge","query":"File.Move"}
{"action":"focus","focusKind":"reasoning","query":"Which abstraction avoids coupling these components?"}
{"action":"focus","focusKind":"assistance","query":"What is the public File.Move overwrite contract?"}
~~~

Knowledge goes to local declaration/dependency lookup first. If nothing matches, the permitted Roots knowledge and documentation discovery adapters may be used. Knowledge retrieval does not spend extra model-generation tokens. A focused reasoning call receives only a bounded local context (objective/understanding, working notes, recent evidence and the question). It never executes a returned tool proposal by itself. Two consecutive malformed actions or tool errors, or a second distinct failed validation revision, may trigger a bounded local recovery focus; recovery never automatically contacts an advisory peer.

The following optional request property enables the native Spark path:

~~~json
{
  "reasoning": {
    "measureUncertainty": true,
    "nativeThinking": true,
    "entropyThreshold": 1.0,
    "thinkTokens": 256,
    "extraTokenBudget": 4096,
    "advisorCalls": 2
  }
}
~~~

Omitting reasoning retains direct ordinary inference and enables one-token probability probes for focused calls, but does not enable native thinking or remote assistance. Set measureUncertainty=false to avoid probes. Native thinking requires an engine accepting --reasoning auto and the installed Spark template. The backend explicitly checks the closed direct-generation marker and the open Low thinking marker. The native call requests thinking_budget_tokens and reserves a separate final-answer allowance under a hard max_tokens cap; the engine may not honor the thinking-only setting, so the total cap is the independent guard. Only complete, bounded final advice JSON is returned; the private reasoning channel is not written to the Development journal. Unsupported telemetry is unknown, not zero uncertainty. An unavailable or incomplete native result may receive one bounded direct fallback if budget remains.

A one-token probe uses the actual native completion probabilities when available. Entropy is computed from the reported distinct top-token probabilities plus a single remaining-mass bucket, a lower bound in nats rather than full-vocabulary entropy or calibrated correctness. This is an experimental GlimpRouter-inspired boundary heuristic, not the paper's calibrated reasoning-step routing policy. The default threshold is a starting value, not an established Spark threshold. Low measured entropy favors direct focus; high or missing measurement and repeated failures may use native Low if enabled. Reservations charge requested caps, even if an attempt fails, and span all stages and Spark sessions. Additional focus work is separately capped from ordinary action tokens. Each stage still has its original focus-call limit. A probe has a 12-second request deadline, native focus 45 seconds, direct focus 30 seconds, and the total run is bounded by its existing lease.

For an opt-in RelayLLM-inspired advisory path, add reasoning.advisorPeer with a currently bound private identity pin. Spark must explicitly request focusKind=assistance. The host creates a normal remote Cognitive Lotus with just the bounded question, not the objective, source excerpts, tool results or filesystem permissions, and waits for the correlated final output. The peer uses its own configured cognitive provider and compute grants; it is not necessarily stronger than Spark. At most advisorCalls (0–3, default 2) are attempted per run. The local wait is limited to 60 seconds, but the peer's durable cognitive turn may continue after a local timeout; its address is journaled before creation. The returned answer is untrusted advisory evidence, never an executable command. Do not grant a peer access to questions for confidential work unless disclosure is acceptable. Lexical question filtering is not a secret detector.

Receipts in result.json reasoning record the route, reason, entropy estimate and reported mass, reserved tokens, actual generated-token count when reported, wall time and status. Raw token distributions and private native thinking text are not retained in those receipts. Use these receipts to calibrate thresholds against actual validation success and time, rather than assuming the model's confidence equals correctness.

Research references:
- GlimpRouter: https://arxiv.org/abs/2601.05110
- s1: https://github.com/simplescaling/s1
- Spark Low/Off template: https://huggingface.co/XHToken/Spark-X2.6-4B/blob/main/chat_template.jinja
- llama.cpp completion API: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md

## Next code increments
1. Add explicit owner-approved apply transactions (verify baseline hashes, backup, journal, conflict handling). Add rename/delete and a complete worktree provider for projects requiring generated or binary dependencies.
2. Replace lexical candidate discovery with Tree-sitter/LSP/compiler and installed SDK metadata adapters; add dedicated native Windows/Android isolated build workers and dependency provisioning.
3. Generalize documentation discovery to configured search providers and version-aware API verification; retain reusable evidence in the Roots knowledge tree with consent. The current adapter only searches Microsoft Learn and owner-approved/selected Axon knowledge.
4. Persist resumable per-stage checkpoints, add explicit context compaction and distribute operation-specific source/compute needs through authorized private Axons. Primary workspace remains the write authority.
5. Qualify the new token-logprob probe and native thinking on the actual pinned engine and model. Calibrate entropy thresholds and reasoning budgets against observed correctness, latency and token counts. The current implementation routes focus operations, not individual tokens; it does not implement RelayLLM's trained delegation, s1's exact budget forcing or full GlimpRouter step routing.
6. Add desktop workspace picker and progress view, then Android via a workspace grant ID with owner approval, cancellation, resume and apply.

## Verification
Run dotnet run --project tests/Roots.LotusChecks/Roots.LotusChecks.csproj and build src/Wds.Roots.Host/Wds.Roots.Host.csproj. The hosted Development Lotus checks workflow runs both; it does not load models, invoke Docker, or access private source. Scripted checks exercise the failure/repair loop, stale receipt denial, manifest isolation, index refresh, knowledge boundaries, probability parsing, adaptive route policy, capped fallback and question-only advisory calls. Real Spark/FunctionGemma, native thinking/entropy, native cache, two-peer advisory and Docker toolchain qualification remain necessary.
