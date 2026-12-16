# RAX cognition discovery (experimental, dense retained host)

This is an observational layer in the existing roots-rax-host and existing HTTP
adapter. It does not start a second model or change prompt handling. It links each
admitted RAX backend call to its model-local weight binding, generic geometry,
input/output tensor names and per-token ordinal tensor identities, token position,
submission order and actual native
cache key when the qualified executable was submitted. The native cache still
compiles/persists asynchronously under its existing admission rules.

Set ROOTS_RAX_COGNITION_TRACE to a local JSONL path before starting the usual
launcher. Each successful dense completion appends one record. Set
ROOTS_RAX_COGNITION_VALUES=1 to additionally sample the first 16 input and output
floats at the last prefill token and first two decode inputs. This is optional
local research data; do not share traces with sensitive activations. The trace
forces direct backend dispatch to observe calls rather than miss CUDA graph
replays. Sampling adds synchronization; do not benchmark inference with it on.
The mapped MoE executor also emits actual ordered expert IDs, using the existing
validated per-token audit read. The executable key and the model-local expert
IDs are different identities. Each route samples all eight expert outputs at
the selected token boundaries; memo hits are labeled and not counted as native
code executions. Trace mode bypasses prompt/KV memo reuse so every prompt token
is observed. Only RAX-submitted projections are recorded, not the full
transformer DAG.
An empty executable key means a static or unidentified RAX route, not a
persisted executable. Verify file existence in the actual cache directory.

Rebuild roots-rax-host and its separately compiled roots-rax-runtime archive
(if configured). Use the same Start-RaxModelApi.ps1 launcher and dense Gemma
GGUF as before. Select gpu@auto+elastic+workers. Use an isolated server for the
probe because one trace record is paired to each sequential HTTP query.

Example (PowerShell, server terminal):
    $env:ROOTS_RAX_COGNITION_TRACE = 'R:\roots-cognition\gemma-trace.jsonl'
    $env:ROOTS_RAX_COGNITION_VALUES = '1'
    $env:ROOTS_RAX_NATIVE_CACHE_DIR = 'R:\roots-cognition\executables'
    .\scripts\Start-RaxModelApi.ps1 -Model $small -Selection 'gpu@auto+elastic+workers'

Client terminal:
    python tests/rax-cognition-probe.py --self-test
    python tests/rax-cognition-probe.py --trace R:\roots-cognition\gemma-trace.jsonl --cache-dir R:\roots-cognition\executables --out R:\roots-cognition\report

The report checks trace coverage and separates code identity, model-local
bindings, invocation sequences, candidate groups sharing an observed tensor object, partial producer-consumer
edges and activation
contrasts. It compares different queries, trains candidate ranking on labeled
examples, and reports held-out separation separately. A dense model can have
identical schedules for different tasks; a shared geometry/sequence alone is
not evidence of a cognitive circuit. The probe does not create or admit
independent cognitive programs. A later pass needs verified dependency edges,
parameterized bindings, intervention/ablation and held-out execution parity
before publishing any independently executable group into Whirlwind/Willow.

This covers the retained fixed-resident and mapped routed MoE runners. RCT
invocation tracing is a separate extension. The schema is model-neutral;
raw tensor names and executable keys remain model/backend-specific bindings.

## Local intervention experiment (mapped MoE only)

Set `ROOTS_RAX_COGNITION_INTERVENTION` on the traced server to an explicit local
plan file. At each mapped request boundary the host reads one line of the form
`observe blk.19.ffn_gate_up_exps.weight 118` or `zero blk.19.ffn_gate_up_exps.weight 118`.
The target is the final prompt position only. Full input and selected output
vectors are captured before any zeroing, and first-token top-32 logits are
recorded. A zero intervention clears the selected gate/up projection output
slot on the same ordered stream before the next graph consumer. The router,
weights, and ordinary API remain unchanged. The trace distinguishes target
absence from applied interventions. Do not use this diagnostic on production
requests; use an isolated local server, with operation memo and persistence
disabled. `tests/rax-cognition-intervention.py` controls the file between
sequential requests and compares baseline, candidate and matched-control
interventions. This is a causal perturbation experiment, not cognitive program
admission. It does not extract the full downstream FFN or model graph.

## Routed input scanning and causal substitution

In the same local plan file, `scan` captures all mapped projection input vectors
at the final prompt position, and the first answer-token logits. `input BINDING N
VALUE...` supplies exactly N finite FP32 values to one mapped RAX projection at
that position. It uses a private CUDA buffer, preserving the original router,
other graph consumers, weight binding, and expert order. The trace records the
original input, applied replacement and first logits. The diagnostic does not
replace the entire layer or residual stream. Existing observe/zero modes remain
compatible. All intervention modes require operation memo and persistence off.
Use `tests/rax-cognition-input-swap.py` on an isolated local server to scan new
paired questions, then test matched donor inputs and an exact self-swap control.
These tests are causal interventions, not independently executable programs.

## Standalone observed projection replay

A roots.rax.cognition.replay-fixture.v1 JSON fixture specifies geometry, original
model basename and tensor binding, exact observed expert IDs, complete FP32
inputs and 16 output coordinates per expert slot. The fixture must be generated
from actual observations, not guessed. Use tests/rax-cognition-package.py with
--fixture, --model, and --out to extract only the union of original expert
weight blocks from a local, single-file GGUF. The package contains original
quantized bytes, not requantized weights. Its JSON sidecar records the weight
hashes and recorded kernel identity. The binary contains no pointers or code.
The standalone CUDA target rax-cognition-replay accepts the package and an
optional full-output.f32 file. It reuses roots-rax-runtime with a sparse indirect
expert table preserving original IDs, and requires bitwise agreement on all
recorded samples. It reports actual native executable dispatch separately from
static execution; output prefixes do not validate unobserved coordinates.
No tokenizer or model owner is loaded. This is a replayable projection fragment,
not an independent comparison program. Treat only locally generated packages
as trusted research inputs. Keep source model/license and bindings with any
retained package; no automatic promotion or publication into Willow.

## Automatic cognition compiler

Run `roots.cmd cognition MODEL.gguf --out OUTPUT --skills comparison,arithmetic,parity`
(or python scripts/roots-cognition.py). It builds the existing host and the
standalone replay target, owns a native teacher process using the existing
RaxDecoder transport, inspects GGUF metadata, generates balanced labeled
operand pairs, and scans admitted final-prompt projections. It ranks binding
candidates using only discovery cases; each selected binding receives a new
held-out test set, exact original-input control and three paired donor swaps.
The original source model stays fixed. The teacher is retired before extracting
and replaying each fragment. RAXCG002 adds fixed-resident dense replay;
RAXCG001 remains compatible with old routed fixtures. Full-row output fixtures
are mandatory for automatic publication; native executable keys are checked
against actual cache files. Results, failed candidates, and source binding
metadata are preserved in compiler-report.json and catalog.json, with partial
request journal and raw traces. No model architecture or expert ID is assumed
by the discovery driver, but the existing RAX host still determines eligible
architectures, numeric formats and projection coverage. Stock fallback and
incorrect teacher answers are recorded rather than admitted. Use an isolated
GPU run and a fresh output directory. A pinned existing host build is preferred;
--llama-source is needed for first-time host configuration. The default candidate
budget is 256 MiB per projection. The manifest reports full-coordinate replay
qualification separately from held-out causal evidence. It is not an autonomous
text-to-answer program, a complete extracted model graph, or a Willow admission.

The standalone executable also accepts `PACKAGE --invoke INPUT.bin OUTPUT.f32`.
Each little-endian input record consists of the original int32 expert IDs in
slot order (dense: one ID equal to zero), followed by cols FP32 activations.
It accepts multiple records, preserves original slot order, rejects unknown
expert bindings and writes full FP32 output rows per slot. It does not require
or receive expected outputs. The compiler separately verifies the invocation
interface against one recorded full output after replay passes. This checks the
interface, not novel-task generalization. Validation recognition scores use
frozen discovery examples; the answer-specific contrast threshold is a
predeclared descriptive heuristic, not proof of necessary or sufficient cognition.

### Adaptive teacher curriculum

The compiler no longer discards a skill after one incorrect answer. It keeps only complete correct opposing-operation pairs, balances the answer orientation, and replenishes a deficient stratum with bounded, simpler, independently labeled integer questions. All rejected queries stay in the journal and all attempts count toward reported teacher accuracy. Discovery and validation operand inventories are disjoint. The validation results are conditional on successful teacher answers, not an unconditional benchmark. `--max-extra-pairs` bounds retries per orientation per split; `--min-teacher-pairs` controls the minimum balanced sample (default two complete pairs, exploratory only). No failing example is relabeled or used as a successful teacher demonstration.

### Typed group compilation and missing bridge topology

At scan time the native collector records bounded symbolic GGML ancestry (operation names, shapes, ordinal tensor IDs and parent IDs; no pointer addresses). This is topology metadata, not proof that all operations were captured or are replayable. The compiler discovers shared input relationships and direct edges across the discovery set and verifies them independently on retained validation cases. Only a shared tensor ID with exact FP32 input agreement, or a producer/consumer ID with correct order, shape and exact full-output agreement, is eligible. Connected companion projections are added within the configured budget. The original input fixtures of every group member must align. Unobserved residual, normalization, attention, router and other bridges remain external or explicitly missing, never inferred from equal dimensions.

After individual native replay qualification, connected groups of up to eight fragments and bounded aggregate resident weights are loaded into one existing `rax-cognition-replay --group GROUP.plan INPUT.bin OUTPUT.f32` process. External input ports are uploaded once per case, direct edges reuse the producer's GPU output, and all nodes use the original RAX runtime and one ordered stream. Qualification checks every output coordinate of every member against the held-out self cases. Group IDs and typed interfaces are retained in `catalog.json`. The local caller can invoke `roots cognition invoke-group --catalog RUN/catalog.json --group ID --input INPUT.bin --out OUTPUT.f32`. Input records are FP32 external ports in manifest order followed by original int32 expert IDs per node; outputs are FP32 node outputs in manifest order. `--verify-packages` opts into full content checks at invocation. This is a resident computational graph fragment, not an independent text-to-answer program, and no automatic Willow admission is claimed.

The CUDA group contract test (`ctest -C Release -R roots-cognition-group-gpu` in the replay build) constructs three small nonzero Q8_0 projections, compares a shared-input/direct-edge graph against independent invocations for every output coordinate, and checks invalid forward dependencies and unknown expert IDs are rejected. It is independent of Gemma or Spark.

### Cross-skill weight consolidation

`roots cognition consolidate --catalog RUN/catalog.json --out RUN/consolidated` merges already qualified local projection packages with identical source binding and geometry. It reads the existing RXC packages, checks each weight block against the recorded hash, preserves original expert IDs and all recorded full-output cases, and rejects conflicting bytes. The teacher GGUF is not opened. Every canonical package must pass fresh standalone exact replay and callable-interface verification before appearing in its consolidated catalog. Separate source-skill evidence remains associated with its original case ranges. Source files and existing group plans are deliberately left intact: the report counts avoidable duplicate weight bytes, not actual freed disk space. Consolidation does not establish semantic equivalence between different tensors or task sufficiency.

### Capturing and independently qualifying stock bridge operations

The opt-in local `bridge` intervention plan extends `scan` at the final prompt boundary. Set `ROOTS_RAX_COGNITION_BRIDGE_DIR` to a fresh output folder; optionally set `ROOTS_RAX_COGNITION_BRIDGE_MATCH` to a substring of the operation tensor name. The existing scheduler isolates eligible stock ADD/MUL/DIV/SCALE/RMS_NORM and supported SwiGLU/GeGLU nodes, captures backed contiguous FP32 operands before dispatch and outputs immediately after completion, and preserves the actual op parameters and per-token tensor IDs in bounded RAXBRG01 archives. In-place input values are read before execution. Unsupported layouts/variants, nonfinite records and budget-limited records are not admitted. Ordinary scan and inference are unchanged. This mode intentionally disables fusion across captured scheduler windows and can change numerics; compare its answers/logits with an ordinary scan before interpreting results. Run `roots-rax-host --replay-bridges FILE.rxb` to reconstruct each operation with the existing pinned GGML CUDA backend without a teacher model, and compare every output bit. These are standalone stock bridge tests, not newly compiled RAX executables or connected cognitive programs. Only locally generated archives should be replayed. Quantized bridges, attention/KV state, strided views, routing, and automatic graph composition across bridges remain separate work.

`roots cognition bridges MODEL.gguf --out OUTPUT --queries 4` automatically builds the host, runs matched ordinary scans and bridge captures using the same local decoder, retires the teacher, and replays the captured archives without model weights. A qualified archive requires exact complete standalone replay and unchanged answer, first logits, admitted projection inputs and expert routing relative to the ordinary scan. The `bridge-report.json` records per-operation parity, omitted capture counts and observed projection adjacency. Use `--match SUBSTRING` to focus on named graph tensors. This is a diagnostic step toward composing RAX groups; no new standalone cognitive program is admitted.

### Mixed projection/bridge graph compilation

An instrumented scan may expose additional native projections. Keep the strict exact-inventory result separate from baseline preservation: extra bindings alone are not a numerical failure, but missing/changed original inputs, routes, answer or recorded logits still block admission. Old run reports are not rewritten.

`roots cognition compose-bridges --run RUN --model MODEL.gguf --out OUTPUT [--match BINDING] [--max-chains 2]` reads the original local bridge run, including trace.jsonl and requests.jsonl, and rechecks ordinary-scan parity and every bridge replay record. It discovers dense FFN residual chains via actual ordered tensor slots: RMS norm, norm scale multiply, two RAX projections sharing the same input, GLU, down projection, residual add. It requires exact full captured input equality and sampled projection output agreement at every edge. No layer naming scheme is used to infer dependencies. A normalization operand is made constant only when the original GGUF tensor and bytes are verified; otherwise it remains an external port. Source model weights are read, not loaded into a teacher. Each RAXMIX01 graph contains only explicit ports, original packed projection weights, and validated bridge operation parameters. `roots-rax-host --invoke-mixed PACKAGE INPUT.bin OUTPUT.f32` accepts FP32 external ports in order, executes all nodes with resident GPU buffers and explicit device-to-device copies at stock GGML bridge boundaries, and returns all node outputs in manifest order. The compiler checks every output bit against separately captured evidence, retains native executable identity, and reports per-node failures. Current graph discovery covers dense FFN residual chains only, not routed expert down projections, attention or KV state. These are activation-to-activation programs, not independently verified text-to-answer cognition.

### Portable trace evidence and missing-trace recovery

Bridge runs retain `trace.jsonl` and a lossless `trace.jsonl.gz` copy alongside the request journal and report. Journal offsets refer to uncompressed bytes and work with either file. Keep the journal, bridge archives and replay logs when moving a run. `compose-bridges` accepts `--trace PATH` for a relocated original trace. If neither trace form or the request journal is present, the compiler automatically creates a separate `recovered-bridges` run under its fresh output directory, recaptures the exact original recorded questions with the selected model, and requalifies each new bridge archive. Recorded capture options are reused; older reports use the original bridge driver's defaults. The source run is untouched, and new evidence is never mixed with the old archive. `--no-recapture` requires existing evidence and prevents loading the teacher. The normal full-input, routing, logit and full-output qualification requirements remain unchanged.

### Fusion-preserving mapped bridge capture

`roots cognition bridges MODEL --out RUN --capture-mode native` observes real unfused, serial CUDA node dispatch on device zero, rather than cutting scheduler windows. `auto` (default) uses this method for mapped MoE and preserves the previously verified split capture for dense. `split` is the explicit diagnostic legacy mode. The native observer makes graph execution direct only during the final prompt token so recorded callbacks actually execute, keeps stock fusion choices and existing RAX projection dispatch unchanged, and captures contiguous backed FP32 operands on the original compute stream before/after the actual node. Fused, concurrent and unsupported nodes are intentionally not captured; exact ordinary-scan parity and standalone replay are still mandatory. CUDA graph replay versus direct execution may itself change numerical behavior, so this is not an unconditional parity guarantee. Future reports record the capture mode. No routed-chain compiler admission is implied.

### Routed expert boundary discovery

`roots cognition compose-routed --run RUN --model MODEL.gguf --out OUTPUT --max-pairs 2` reuses or recaptures the original questions under native bridge observation with `--routed-capture on`. The trace now records full slot-order inputs, original expert IDs and outputs for mapped RAX and actual unfused stock CUDA MUL_MAT_ID dispatch, with bounded diagnostic storage, shared observation order and symbolic tensor view/stride metadata. The mapped records must agree with existing audited route IDs, full scan inputs and sampled outputs. Stock records never inflate the admitted RAX event count. Exact observed dependencies require earlier materialization, matching FP32 bytes and verified direct slot or view ancestry. Symbolic nearest upstream/downstream pairs are retained separately; no intervening computation is fabricated. RAXCG003 extends the existing standalone replay executable to support a separate activation vector per expert slot and ordered Q5_0/Q8_0/Q6_K routed formats, with full-output replay and invocation checked separately. Original RAXCG001/002 packages remain compatible. The older group and consolidation formats do not accept RAXCG003 yet. A stock-to-RAX replacement qualifies only on exact independent replay; different numerical routes may be tried and rejected. A pair of qualified projections is not a qualified composed routed chain. The new catalog uses a distinct schema until routed mixed graph execution is implemented.

### Standalone routed expert chains

`roots cognition link-routed --run ROUTED_RUN --out NEW_RUN --max-pairs 2` uses the already qualified RXC packages, audited routed captures and recorded graph views. It does not load or read the teacher GGUF. It checks each source weight hash and full embedded input/output record against the original trace, verifies the common expert IDs and exact view offsets/strides, then writes RAXCHN01 with only sparse packed expert weights, the two projection plans and candidate GLU kind. Since earlier topology archives lack GLU parameters, the variant is a hypothesis until the independent execution matches all teacher outputs bitwise. The host `--invoke-routed-chain PACKAGE INPUT.bin OUTPUT.f32` computes both projections and the actual strided GLU, returning all three output tensors for qualification. `--invoke-routed-chain-final` returns only the downstream per-expert activations. Input is int32[slots] original expert IDs followed by float32[cols] activation; intermediate data stays on the GPU. No router, expert scale/weighted reduction, residual or tokenizer is included. Native catalog admission requires exact full-chain and output-only invocation parity plus actual persisted RAX dispatches. `--prepare-only` writes candidate packages and audit fixtures without building/running CUDA and admits nothing. No cross-model representation equivalence is claimed.

### Shared executable cognition library

`roots cognition merge-executables --catalog SPARK_MIXED/catalog.json --catalog GEMMA_CHAIN/catalog.json --out LIBRARY` accepts native-qualified dense mixed and routed chain catalogs. It copies packages by content hash, replays each graph with its existing complete independent oracle on the current host, verifies an output-only invocation and native executable publication, and admits successful programs under stable typed IDs. The common library retains the original model and binding identities and uses one native executable cache. `roots cognition invoke-executable --catalog LIBRARY/catalog.json --id ID --input INPUT.bin --out OUTPUT.f32` selects an explicit qualified program and runs its typed activation interface with no source GGUF. These are executable activation transformations, not independent cognitive tasks; a shared library is not automatic semantic transfer or graph composition between different model latent spaces. Cross-model edges need their own learned or proven adapter and independent end-to-end qualification.

`roots cognition test-executable --catalog LIBRARY/catalog.json --out SMOKE [--id PROGRAM_ID]` runs four records per selected program in one host process: original, perturbed activation, original again, perturbed again. It verifies the original against the independent final-output oracle, preserves integer expert IDs, checks exact deterministic repetition, requires changed output coordinates and native dispatch, and prints real output previews. Wall time includes process startup and package loading.


### Learned cross-model activation and text interfaces

`roots cognition learn-cognition --catalog LIBRARY/catalog.json --spark SPARK.gguf --gemma GEMMA.gguf --out LEARN --pairs 8` selects an existing dense source program and sparse routed target program (override with `--source-id` / `--target-id`). The first experiment defaults to comparison. NumPy is required for bounded CPU low-rank ridge training and invocation; the native model and extracted programs use their existing CUDA backend. The two teachers are opened sequentially, never together. Each receives an identical explicit curriculum with disjoint operand pairs and question wording for discovery and validation. Bridge captures and full native boundary replay are checked; teacher correctness is reported but never used to filter evaluation labels.

The training stage learns an SVD-factorized Spark-output-to-Gemma-input map and a separate expert membership score map using only discovery records. The target route is selected from the installed sparse expert inventory, not supplied by the teacher during predicted execution. Held-out transfer tests compare activation and actually executed target output errors to mean and shuffled-alignment controls, measure teacher-route coverage and recall, and require exact source/available-target reference replay. The output comparison is explicitly restricted to matched expert IDs and reports its coverage.

For independent text testing, stable signed character n-gram features are mapped to the source activation, both extracted native packages are actually executed, and a learned binary readout receives source output and an unweighted target slot-mean feature. This slot mean is not a claim of teacher-equivalent expert reduction. No numerical task rule, prompt retrieval, teacher IDs, held-out activation or expected answer is supplied to the invocation path. Training uses discovery labels only. Every held-out question is counted, including those without usable teacher reference captures. Text-only, encoder-only, source-only and shuffled-target controls are reported. Admission requires the transfer gate, at least 80% held-out answer accuracy and a gain of at least two complete opposing-question pairs and two individual answers over the strongest control. These are bounded experimental gates, not proof of broad reasoning.

The output `program.json` binds `learned.npz` and both exact library program contracts by hash. `roots cognition adapt-activation --program LEARN/program.json --input SOURCE.f32 --out TARGET.bin` writes typed target records without a teacher; the target can then be invoked by its library ID. `roots cognition ask-cognition --program LEARN/program.json --prompt "A=17; B=9. Which value is greater? Answer A or B only." --out ASK` runs both native programs from text with no GGUF. Rejected candidates require explicit `--experimental` and are labeled unqualified; they never enter the qualified executable library. `--reuse-spark-run` and `--reuse-gemma-run` reuse captures only if their complete curricula match exactly. `learning-report.json` retains all control results and reasons for rejection. The learned interfaces currently execute CPU FP32 NumPy factors, not a new native tensor kernel; portable cross-model runtime compilation should follow numerical and task qualification.

Single- and two-record library invocations now prepend two in-process qualification records before the requested inputs. Cache files persist, but live native admission is per process/context. The caller receives only the requested records; reference/warm-up outputs must equal the first requested result bitwise, all previously observed native shape keys must be represented, and native dispatch/cache artifacts must exist. The original input, expanded native input/output, log and receipt are retained for diagnostics. This applies to `ask-cognition` and `invoke-executable`, and does not change a learned program's task qualification.

`roots cognition diagnose-cognition --run LEARN --out DIAGNOSTIC --top 6` works offline on a completed learning run. It reads the exact aligned original bridge captures and saved standalone activation batches; no teacher model, CUDA computation or recompilation is needed. It ranks complete projection input bindings with discovery-only leave-operand-pair-out linear probes, freezes the ranking, and evaluates the top candidates and current selected bindings on the original held-out split. Boundary probes separately measure answer information in actual teacher activations versus the saved learned text path, and measure its reconstruction error relative to a discovery mean. These are diagnostic oracle probes, not independent inference or new admission. Because this is the already inspected evaluation set, subsequent candidate improvements must be tested on fresh held-out data.

`roots cognition refine-cognition --run LEARN --diagnostic DIAGNOSTIC/diagnostic-report.json --spark SPARK.gguf --gemma GEMMA.gguf --out REFINED` selects the strongest compatible dense FFN down binding and routed gate/up binding in the frozen diagnostic results, with explicit binding overrides available. The already inspected evaluation split becomes development evidence. The command reuses the original full bridge captures (`--no-recapture`), extracts the selected original GGUF tensor extents, qualifies the actual dense and routed chains, and publishes a separate two-program library. No teacher inference is performed, and no task-level admission is implied. `refinement-report.json` preserves chosen evidence and the old curriculum path for exclusion from the next fresh experiment.

Refined comparison experiments can use `learn-cognition --curriculum matched-v2 --text-features position-v2 --exclude-curriculum OLD/curriculum.json --pairs 16 --seed 20261230`. Both splits have matched operand sign/magnitude categories and balanced answer orientations; validation contains familiar and unseen wording, with all prior operand pairs and prompts excluded. The versioned input feature map adds generic ordered lexical and individual numeric features to character n-grams, but never computes a comparison, chooses an answer, or parses the requested operation. The learned program manifest records the version; old bag-v1 programs remain readable. A new independently trained Gemma-only control uses the same features and installed target chain without Spark. The original admission gates now also require beating that control. This is experimental; the richer lexical encoder could itself solve the bounded task, in which case no native composition is admitted merely for matching it.
