# Development Lotus — implementation and continuation plan

## Purpose
Use a single initial Spark understanding pass over an owner-selected working tree. FunctionGemma selects only intellectual operations: design_architecture (including reusable responsibilities and abstractions), design_experience, design_behavior, implement. The host imposes dependency order and never permits implementation without the owner grant. Reading, researching, focused reasoning and eventual build/test/repair are tools within operations, not FunctionGemma stages.

## Implemented entry points
- Wds.Roots.Api/Lotus/DevelopmentLotus.cs: request/result/action contracts, stage descriptions, FunctionGemma schemas and stage budgets.
- Wds.Roots.Api/Lotus/IntelligenceMappings.cs: development Spark and selector needs, independent of existing cognitive mapping.
- Wds.Roots.Host/Lotus/DevelopmentWorkspace.cs: copy scoped UTF-8 source from the working tree to immutable baseline and staged files; list/read/search/replace/create; SHA-256 precondition and unique match; atomic replacement; BOM and line-ending preservation; manifest of before/after hashes.
- Wds.Roots.Host/Lotus/DevelopmentDocumentation.cs: exact owner-approved HTTPS document retrieval, bounded excerpts, local text lookup, no automatic redirects or model-controlled network destinations.
- Wds.Roots.Host/Lotus/DevelopmentRunner.cs: structured JSON action loop, sequential stage summaries, bounded focused reasoning calls, durable event and change journal. Understanding cannot finish without an actual source read if the snapshot contains files.
- Wds.Roots.Host/Lotus/PoeticBackend.cs: FunctionGemma tool-selection request using native chat template and bounded tool-call parser.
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

Read returns path, revision, first line, total lines and normalized text. Replace must include the observed revision, nonempty uniquely matching oldText, and explicit newText (empty is allowed for intentional removal). Create requires explicit text and a new in-scope path. No delete/rename, arbitrary shell, original write-back or automatic commit/push. On completion compare the sibling original and workspace directories using git diff --no-index (exit code 1 means differences), or an IDE directory diff. Manually accept only the desired changes after checking original revisions. A selected subset is not necessarily a buildable checkout.

## Cognitive context
First Spark session runs the understanding stage with actual read/search observations and a bounded rolling memory. Its final grounded textual summary is durable. The host tokenizes a stable objective+understanding prefix, verifies a common token prefix, and attempts exact slot export using PoeticCache. FunctionGemma runs on a separate model session and receives textual context only. A third session reloads the same Spark provider, verifies the cache manifest digest and exact tokens, restores the prefix for each selected operation, and reuses native cache_prompt where available. Completed stage summaries are appended to subsequent prompts. Cache export/import failure falls back to the durable text summary; numerical state is not a semantic compression or a transfer of weights. Cache files are transient and local. Existing native context is 4096; long objectives, source excerpts or accumulated summaries can exceed it and must fail or be narrowed, rather than silently drop necessary context.

Thinking remains off on this path. The focus tool issues an additional bounded direct reasoning call (s1-inspired allocation, not an implementation of s1). The run has a 15-minute cancellation budget; ordinary generation calls have a 90-second deadline and bounded action tokens. No claims of measured KV reuse or live-model accuracy until qualification.

## Next code increments
1. Add explicit DevelopmentWorkspaceGrant and WorkspaceRevision contracts for an owner-approved apply transaction. Verify original hashes for every accepted file before writing, preserve backups, journal pending/committed states, and stop on conflicts. Add rename/delete as explicit operations. A worktree provider can supply a complete buildable checkout with user changes imported as a patch; preserve source isolation.
2. Add a DevelopmentToolExecutor interface next to DevelopmentRunner. Implement language-aware symbol lookup (Tree-sitter/LSP), dependency and installed SDK inspection. Add a separately authorized build/test provider with an isolated process/container, restricted network and credentials, exact project command definitions, time/output limits and cancellation. Return structured diagnostics to the same implementation loop for repair. Never execute model-supplied shell strings. Add actual build/test status to result receipts.
3. Add documentation discovery as an Axon knowledge capability: installed metadata first, then configured official documentation/search adapters with provider provenance, version and retrieved excerpt. Verify signatures before code edits. Current approved-document fetch is only a first adapter; no general search, unapproved URLs or external model-supplied API calls.
4. Add an operation scheduler that consumes the existing ordered plan, retains durable evidence and artifact revisions and associates a compatible cache manifest with each stage. Persist resume checkpoints and handle context-budget compaction explicitly. Introduce distinct remote development-compute needs; send only approved source excerpts and exact context artifacts to authorized workers. All filesystem writes remain at the primary workspace owner and require revision-checked proposals. Existing mesh transport should carry these capabilities, not arbitrary remote file access.
5. Integrate GlimpRouter-style uncertainty as measured token distributions/logprobs at reasoning boundaries after the engine supports them. Decide between missing knowledge (documentation/source), more bounded local reasoning (s1-style budgets), or an authorized higher-capability Axon (RelayLLM-inspired delegation). Start at operation boundaries; verify compatibility, usefulness, latency and cost before token-level routing. FunctionGemma remains unchanged. Do not claim these research techniques are implemented by the current focus tool.
6. Add a desktop workspace picker and development progress view on the owner, then an Android client referencing an existing workspace grant ID (not an arbitrary path). Add owner-controlled review, apply, cancel and resume operations and retained evidence. Do not expose the local admin token through the mesh.

## Verification
Run dotnet run --project tests/Roots.LotusChecks/Roots.LotusChecks.csproj and build src/Wds.Roots.Host/Wds.Roots.Host.csproj. Then test actual Spark and FunctionGemma GGUF/tool template/native slot compatibility on the configured engine. Verify the original tree hash before and after, actual selected operations, reported token timings, checkpoint restore/fallback, model switch memory headroom and cancellation. The regression checks are included, but neither a .NET build nor live model qualification has been run in the authoring environment.
