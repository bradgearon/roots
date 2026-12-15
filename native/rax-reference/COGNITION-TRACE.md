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
