# Raw RAX serve/run parity

The raw GGUF console and HTTP adapter use the same retained C++ RAX model
owner and native wire protocol. The HTTP adapter is only transport; it does
not implement inference or reload the model per request.

Use:

    roots run --model MODEL.gguf --interactive --elastic-kv --context 8192 --attention mesh --verbose
    roots serve --model MODEL.gguf --elastic-kv --context 8192 --attention mesh --verbose --port 18083

Both support --host, --selection, --gpu-layers, --threads, --threads-batch,
--context, --elastic-kv, --operation-memo-mib, --partial-memo-mib,
--attention, --tokens, --prompt-mode and --verbose. The raw GGUF default
context is 2048, or 8192 with elastic KV; token budget auto uses remaining
context. Explicit memo budget zero is an opt-out; ready routes default to
256 MiB unless a persistent archive or nonzero budget is selected.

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
