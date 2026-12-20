# Raw RAX serve/run parity

The raw GGUF console and HTTP adapter use the same retained C++ RAX model
owner and native wire protocol. The HTTP adapter is only transport; it does
not implement inference or reload the model per request.

Use:

    roots run --model MODEL.gguf --interactive --elastic-kv --context 8192 --attention mesh --verbose
    roots serve --model MODEL.gguf --elastic-kv --context 8192 --attention mesh --verbose --port 18083

Both support --host, --selection, --gpu-layers, --threads, --threads-batch,
--context, --elastic-kv, --operation-memo-mib, --partial-memo-mib,
--attention, --tokens, --prompt-mode and --verbose. Both also accept
--async-operation-restore / --no-async-operation-restore,
--routed-prefill-width 1..32, --kv-index, --kv-canonical, --mesh-tma,
--mesh-tma-mma off|on|auto, --mesh-trace, --mesh-residency /
--no-mesh-residency, --segment-memo-mib, --prompt-memo-mib,
--persist-dir and --persist-archive.

These flags reach roots-rax-host as arguments, not environment settings.
The host applies the validated attention and KV policy to the CUDA backend
before loading the model. Mesh/canonical options require appropriate mesh,
TMA and elastic KV flags. Async exact-record restoration defaults on;
routed prefill defaults to width 1 until explicitly enabled and qualified.
The raw GGUF default context is 2048, or 8192 with elastic KV; token budget
auto uses remaining context. Explicit memo budget zero is an opt-out;
an omitted operation budget belongs to the native adaptive policy.

Example:

    roots run --model MODEL.gguf --interactive --context 8192 --elastic-kv --async-operation-restore --routed-prefill-width 32 --attention mesh --kv-index --kv-canonical --mesh-tma --mesh-tma-mma auto --segment-memo-mib 128 --verbose

For HTTP, replace run with serve, remove --interactive and add --port 18083.
The desktop Lotus host accepts the same attention/cache flags on its
own launch command line and forwards them to its native child; it owns
the elastic KV and context defaults. Existing legacy diagnostic switches
outside this public option set are not migrated by this change.

Serve has a loopback port and optional API-key authentication rather than
console-only interactive/prompt/benchmark flags. Request JSON may override
the default text prompt mode and token budget. Token ID inputs stay raw;
messages use embedded chat formatting. Legacy positional --raw serving
keeps its raw text default; --model defaults to chat, like run.
Stock/recursive/mesh policies require a host compiled with that policy;
the adapter checks the requested policy and real elastic KV readiness.
Compiled RCT serving retains its existing named/plan path.

GET /health and /props expose native ownership and policy; completion
telemetry includes KV committed/reserved bytes and native attention/mesh
submission counters. POST /completion or /v1/completions supports streaming.
Verbose service logs protocol counters without logging token IDs or text
payloads; the run console also prints its native diagnostics file path.

CPU transport qualification:
    python native/memory-fabric/rax-http-transport-check.py
Native CLI argument and subprocess fixture:
    roots --self-test-native-run

GPU/model qualification is independent and must use a matching native host.

## Reuse a pinned operation archive across builds

Add `--accept-cache-upgrade` to the normal raw routed-model command once.
It explicitly accepts the existing pinned archive despite a changed
numerical compatibility signature. The archive is opened under its old
identity and its complete header is validated before the owner reference
is updated. Its geometry, record checksums, file lock and RAM requirements
are unchanged; no archive rename or new cache is required. The approval
assumes the old and new numerical kernels produce compatible results;
it is not a mathematical parity test. Back up the archive before approving
an arithmetic change. Future launches do not need the flag until the
compatibility signature changes again.

If the intended archive is not the pinned owner, select its existing
`<identity>/slots-N/model.rax` under the cache root with
`--reuse-archive PATH`. This is an explicit assertion of provenance,
not automatic discovery by model size. Do not use either approval option
for a different model, quantization, or incompatible operation layout.
These flags are available through run, serve and the Lotus host command line.
