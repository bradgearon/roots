# Devstral Q6_K: Windows inference streaming experiment

This is an opt-in inference experiment on the pinned b11960 Vulkan backend,
not a claim of arbitrary address paging or direct NVMe-to-VRAM DMA.

1. Keep the normal GPU weight allocations, sector loader, GPU publication
   ring and GGML graph allocator. Host FFN tensors explicitly use Vulkan_Host,
   so their bytes can be transferred by the upstream pinned-host async-copy
   path. Preserve mmap for the rest of the model. No first-load readback.
2. The existing dependency scheduler copies only weights needed by each
   graph split and reuses its scratch allocations. Use the existing
   transfer queue; lowering GGML_OP_OFFLOAD_MIN_BATCH to 1 enables the
   GPU offload policy during single-token decode. The CPU control disables
   op offload with identical placement.
3. Compare streaming alone with ngram-mod speculation (no draft VRAM);
   optionally use a compatible local CPU draft GGUF instead.
4. Separate diagnostic runs count host-weight copy bytes accepted by the
   backend async path and synchronous fallback bytes. A successful async
   enqueue does not establish overlap or dedicated physical DMA. The
   benchmark does not read back or verify model bytes.

Build:

    .\scripts\Build-PoeticQuest.ps1 -Backend Vulkan -Jobs 8

Run:

    python .\tests\devstral-stream-bench.py --engine "<llama-server.exe>" --model "<Devstral-Small-2-24B-Q6_K.gguf>" --host-layers 16 --trace

Use --draft "<compatible.gguf>" for draft-simple (CPU); --draft-max 4/8/16
to compare; --host-layers 12/16/20 to fit available VRAM. Start with
16 and close unrelated GPU applications. The placement count is a
starting point, not automatic sizing; check server logs for actual
weights, KV and scratch budgets. Use only Vulkan0 for this initial
experiment: the upstream Vulkan pinned allocator is device-0 based.
The Vulkan host allocator can fall back to ordinary CPU memory, which
must not be counted as an async transfer. Output includes per-prompt
timings, tokens if provided by the server, draft acceptance if logged,
and full logs. A failed profile remains in report.json. No profile is
automatically promoted. Per-copy logging is only for the short trace
runs; do not compare trace speed with fast runs. The exclusive startup
pool is disabled because the existing owner rejects tensor placement
overrides or speculative model configurations.

Remaining work: allocator-aware lookahead with disjoint GPU staging
ranges and completion fences, budget-aware residency across live
inference, and hardware throughput qualification. GGML's current
split allocator can alias scratch ranges across successive splits;
prefetching directly into a future split's destination could overwrite
live data, so this change deliberately does not do that. No speed
target is asserted before actual measurements.

## Spark smoke test

Spark's pinned spark2_5 implementation uses the same gate/up/down FFN
names. Test only one host FFN layer initially, with SSE output and one
short question. The script records startup, first streamed token,
completion timings and actual request-only async host-copy bytes.
No byte readback. Host placement intentionally excludes those tensors
from the GPU startup coverage counters. Use --host-layers 0 for the
all-resident output-streaming control. Tracing may affect latency.

    python tests/spark-stream-smoke.py --engine <llama-server.exe> --model <Spark.gguf> --host-layers 1

This uses the original GGUF and the existing GPU publication path. The
ROOTS_STRIPE_1 map library is not yet wired into llama.cpp's tensor
reader. A .rootsmap is rejected rather than silently claiming a
multi-disk run. Future integration must translate logical ranges into
shard offsets, preserve tensor binding and fence completion, and report
per-lane storage accounting separately from inference host copies.

### Spark first streaming result

Spark-X2.6-4B-Q8_0 answered 2+3 correctly, generated 16 tokens at
7.662 t/s, first token 926.653 ms, ready 4656.339 ms. All 4,286,074,880
admitted GPU bytes completed without readback or fallback. No host
copy events were observed, so the streaming route is not demonstrated.
The new trace records requested override, actual scheduler source
buffer, backend support/offload decision and direct stderr copy events.
This is a diagnostic change only; it does not force unsupported ops
or change allocation lifetime. Compare against --host-layers 0.
