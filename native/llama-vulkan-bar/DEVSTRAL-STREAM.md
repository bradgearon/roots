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

### One-split graph-aware lookahead (experimental)

Spark sweep: 4/8/16/28 host FFN layers achieved 48.44/32.24/19.39/11.64
 t/s, respectively; 204/408/816/1428 async copies, no sync fallback or
readback, identical output. At 28 layers the payload was 39.774 GB for
17 passes, 2.340 GB per pass. The earlier 8.33 t/s resident control is
not comparable to this newer sweep; remeasure it.

WDS_NVME_LOOKAHEAD_MIB=256 (default 0) advances the next adjacent same-
Vulkan split's dense pinned FFN copy allocation into the previous split.
The GGML allocator retains its actual graph live interval and can recycle
the slot after last use; this is not a full VRAM copy of all host weights.
The one-split logical allocation budget is capped at 1024 MiB; actual
workspace usage is allocator-dependent. A conservative synchronization
retires older work before the producer split. A backend hook enqueues
and submits a copy after the current graph submission, with next split
synchronization before consuming it. Actual current-graph range checks,
queue sharing, pinned allocation and callback availability gate it;
unsupported targets use the normal scheduler. No unsupported op is
forced. This is only single-copy, adjacent same-backend dense FFN;
no MoE, eval callbacks or cross-device lookahead. No readback.

    python tests/spark-stream-smoke.py --engine <server> --model <Spark.gguf> --host-layers 28 --lookahead-mib 256

Compare against --lookahead-mib 0 with identical placement and fresh
resident control. Counters require observed early submissions. They do
not prove measured overlap or improved speed; hardware test pending.
RootsMap still supplies a separate storage layer; no map-aware llama
loader in this change.

### Matched resident control

The subsequent 32-token Spark sweep (128 MiB lookahead on streamed
runs) produced identical tokens in all five runs. 0/4/8/16/28 host
layers yielded 8.446/48.682/33.063/20.019/11.516 t/s. All admitted
GPU weight transfers were fast with zero readback. All streamed
copies were issued ahead of demand (396/792/1584/2772), zero sync
fallbacks, no disk reload. The resident run is anomalously slower.
The original harness also changes two scheduler settings between the
resident and host-weight cases: async transfer queue and explicit op
offload with minimum batch 1. Neither is a proven cause.

Use --host-layers 0 --resident-profile default|transfer|offload|matched
with the same original GGUF and 32 tokens. 'matched' sets both queue and
offload options as in the host-stream test while retaining all weights
on GPU; 'transfer' and 'offload' isolate each option. This does not
match graph splits or Vulkan allocation sharing, which still differ
with host placement/lookahead. Settings and memory log rows appear in
the report. No native build changes, no byte readback. Run repeated
controls in reverse order to reduce run-order effects. Do not claim
that streaming intrinsically accelerates a fully resident model until
these controls identify the cause.

### Striped Devstral: compute/transfer overlap

The striped smoke now enables the existing one-split lookahead by default
(512 MiB max additional logical allocation interval). Use --lookahead-mib 0
for the same-placement control. 16 host FFN layers are 6.606 GB per
decode pass; the prior 0.78 t/s run moved 224.605 GB in 1632 requests.
The experimental --cpu-layers 0,2,4,6 routes selected pinned FFN MUL_MAT
operations to CPU without globally disabling Vulkan offload. The next
eligible Vulkan split can prefetch its immutable weights before a CPU
split executes, with the same allocator live interval and retirement
checks. CPU overlap is opt-in. The counter is accepted submissions, not
a GPU utilization measure. Unsupported prefetches retain normal copy.
No speculative cross-token work, no byte verification, no NVMe paging.

    python tests/devstral-striped-smoke.py --engine <server> --model <gguf> --map <map> --host-layers 16 --lookahead-mib 512
    python tests/devstral-striped-smoke.py --engine <server> --model <gguf> --map <map> --host-layers 16 --lookahead-mib 512 --cpu-layers 0,2,4,6 --threads 8

Try fewer host matrices only if VRAM headroom permits. Compare generated
token IDs, request time, copy bytes and lookahead counts. CPU routing can
be slower due to synchronization and CPU memory bandwidth, so never
promote it without measurement. Native build and hardware tests pending.

### Resident graph/loader diagnostic matrix

All four matched resident settings returned 8.40–8.47 t/s at 32 tokens,
with identical tokens and zero further traced weight copies. The async
queue and explicit offload toggles alone did not account for the
4-layer streamed result of 48.68 t/s. Use --host-layers 0 with
--resident-profile matched and --resident-diagnostic none|mapped|
device-local|no-fusion|no-graph-optimize|submit16|submit1|concurrent.

The mapped case disables the experimental Vulkan loader/publication
without changing the GGUF; the device-local case additionally disables
host-visible VRAM allocations. Compare device-local to mapped, not
only to the native loader. The graph controls retain the native loader
and change just the named setting. Concurrent requests the existing
lookahead buffer-sharing path without placing any host FFN tensors.
No new native patch. Mapped controls have separate success accounting;
not fast GPU-publication qualification. No byte readback. These are
experimental controls, not changes to production defaults. Hardware
results pending.

### Device-local publication experiment

The mapped control yielded 8.364 t/s; disabling host-visible VRAM in
that control yielded 113.163 t/s and identical tokens. All other
resident diagnostics were 8.24–8.45 t/s. This isolates the memory
allocation policy, not the exact driver residency/heap mechanism.

--native-device-local enables WDS_NVME_DEVICE_LOCAL=1 and
GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1, with native publication enabled.
The loader validates actual non-host-visible device-local buffers and
uses owner + offset sector ranges, not CPU-mapped destinations. The
existing dedicated transfer queue handles GPU publication (including
its existing RootsMap source hook); ordinary backend tensor_set is
used for uncovered EOF edges or a rejected pre-submit batch. Fatal
publication errors abort. Existing mapped paths remain unchanged;
legacy mapped pool checkout is disabled for this mode. No synthetic
prewarm or verification readback; pool support is not extended.

    python tests/spark-stream-smoke.py --engine <server> --model <GGUF> --host-layers 0 --native-device-local --tokens 32

A separate device_local_gpu_bytes counter requires actual native local
publication rather than reporting a mapped fallback as a pass.
Native compilation, inference performance and striped source testing
remain to be established. Test resident first, then host FFN streaming.

### Device-local striped startup and grouped lookahead

Devstral striped smoke now opts into the same non-host-visible device-local
allocation and owner/offset publication used for Spark's resident fast path.
Use --mapped-gpu for the previous allocation policy. Both policies use
RootsMap for eligible native GPU publication. The new pinned-host batch
loads exact tensor ranges from the same map using one overlapped reader per
lane (4 x 16 MiB bounded ordinary RAM staging per lane, up to four lanes).
Only the explicitly selected single-file GGUF and allocated Vulkan_Host
tensors qualify. Original GGUF still supplies metadata and noneligible
tensors. A failed admitted host batch aborts; no silent partial success.
No model byte readback. --original-host selects the previous host path.

Grouped lookahead submits eligible nonaliasing copies for a single target
split as one Vulkan transfer command buffer (accepted prefix, individual
fallback for the rest). --ungrouped restores individual submissions.
The grouped counters only count groups with more than one accepted copy;
single-input splits cannot benefit. Existing lifetime fences remain.
--draft <compatible CPU draft GGUF> --draft-max 8 enables draft-simple;
--spec enables ngram-mod instead. Draft compatibility must be established
by the engine. These are opt-in experiments, not speed guarantees.

    python tests/devstral-striped-smoke.py --engine <server> --model <gguf> --map <map> --host-layers 16 --lookahead-mib 512
    python tests/devstral-striped-smoke.py --engine <server> --model <gguf> --map <map> --host-layers 16 --lookahead-mib 512 --mapped-gpu --original-host --ungrouped

Inspect device_local_observed, striped_host_bytes, grouped_submissions,
grouped_copies, copy bytes, tokens and timings. Deeper-than-one-split
prefetch and persistent independent device-local execution slots remain
separate allocator-lifetime work. Hardware qualification pending.

### Bounded multi-split lookahead

--lookahead-splits 2..4 advances eligible unique dense FFN copy
allocations up to that many graph splits, only through contiguous
same-device intermediate splits. A shared immutable input retains
the previous one-split policy. The total additional live allocation
budget is shared across overlapping intervals, not per split. Ready
records are keyed by consumer, with actual-address guards over all
intervening graphs and outstanding prefetched destinations. Existing
conservative fences remain. The default is still one split. Compare
lookahead_max_splits and actual throughput, not the requested horizon.
This is not a persistent cross-graph weight cache. No model readback.

### Persistent execution pool, cross-split batching (experimental)

The optional --execution-slots-mib budget allocates scheduler-owned
device-local buffers and retirement events. The buffers survive graph
rebuilds; their contents do not. Admit only direct dense FFN weights
with a unique consumer split after scanning actual graph uses. Use
nonoverlapping producer-to-consumer intervals to reuse slots. A slot is
never overwritten before its last compute event retires. Ordinary
graph-owned copies retain the original path. Pool allocation failure
falls back to graph allocations. This pool is bounded separately from
the logical lookahead budget and may increase total VRAM pressure.

--cross-split-group batches eligible future copy destinations sharing
a producer and backend, with cross-target alias guards. --independent-dma
opts into skipping broad scheduler fences only for exclusively
slot-owned early copies, using existing Vulkan transfer timeline waits
and slot compute retirement events instead. The backend currently
waits on the latest transfer timeline value, not a distinct per-consumer
value; ordinary activation copies and graph rebuilds may still synchronize.
No new worker thread, no weight content cache, no model readback.
The control is the previous four-split scheduler without these options.

    python tests/devstral-striped-smoke.py --engine <server> --model <gguf> --map <map> --host-layers 16 --lookahead-mib 768 --lookahead-splits 4 --threads 8 --execution-slots-mib 768 --cross-split-group
    python tests/devstral-striped-smoke.py --engine <server> --model <gguf> --map <map> --host-layers 16 --lookahead-mib 768 --lookahead-splits 4 --threads 8 --execution-slots-mib 768 --cross-split-group --independent-dma

Compare identical output tokens, throughput, execution_pool_slots,
execution_slot_copies, execution_retirement_waits, independent_dma_splits,
cross_split_groups. Counters are not GPU utilization measurements.

The independent slot path now has a separate Vulkan timeline semaphore
and a consumer ticket per batch. It records direct pinned-buffer-to-slot
copies on the dedicated transfer queue and waits only on the greatest
ticket required by a consumer, not all future prefetched weights. Normal
Vulkan transfer operations keep their upstream timeline. Synchronization
and destruction drain both timelines before command pool reset. A batch
containing graph-owned destinations retains the old path; unsupported
slot DMA falls back to normal predictive copies. The separate path is
disabled with Vulkan GPU performance logging. See slot_dma_batches,
slot_dma_copies, slot_dma_consumer_waits. No model content verification.

### User-selected tuning values

The smoke test and native scheduler no longer impose 1024 MiB, four-split,
sixteen-slot or forty-host-layer policy caps. Budgets accept nonnegative
integer MiB values representable in native size_t; zero disables the
corresponding feature. The split count accepts any positive integer
representable in size_t and is bounded by the actual graph split count.
The actual allocation is still constrained by the byte budget, backend
allocation success, supported tensor layouts and live intervals. Host
layer count selects the first N existing layers via a compact decimal
regex, including zero for a fully resident control; the report records
observed layer overrides separately. Requesting more layers than exist
does not manufacture tensors. The original device-local policy remains.
Large budgets may cause VRAM pressure or out-of-memory failure; they
are not guaranteed to fit. No verification or warmup is introduced.

    python tests/devstral-striped-smoke.py --engine <server> --model <gguf> --map <map> --host-layers 18 --lookahead-mib 1536 --lookahead-splits 12 --execution-slots-mib 2048 --cross-split-group --independent-dma --threads 8

The request above is illustrative, not a hardware-qualified setting.

### Dense-model slot admission fix

The pinned engine installs an expert callback even for dense models. The slot guard rejected it. Opt-in slots now omit the callback only for dense models without an MoE cache. Ordinary and MoE paths retain the callback. Reports distinguish requested slots, actual admission, independent DMA use and stale native tuning telemetry. Native rebuild and hardware qualification required.

### Build and qualify persistent slots

Run scripts/Test-DevstralExecution.ps1 -Model <gguf> -Manifest <rootsmap>.
It rebuilds the exact Vulkan engine being tested, then runs a matched
ordinary control, persistent slots with conservative fencing, and
independent slot DMA. Optional -Sweep adds three additional configurations;
-LookaheadMiB, -LookaheadSplits, -ExecutionSlotsMiB, -HostLayers and
-Repeats are caller-controlled. -NoBuild is only for an already rebuilt
engine. Results are preserved in a new folder (runs.csv and per-run reports).
A completed ordinary generation is not a qualified slot result: check
actual slot admissions, DMA copies, consumer waits, native tuning telemetry,
zero model verification bytes, and matched output tokens. No prewarming
or model readback. The runner is not a GPU utilization profiler.

### Slot wait and failed-startup diagnostics

The scheduler reports host wall time inside slot-retirement event waits and the conservative lookahead synchronization calls, separately. These are not GPU utilization measurements and omit other engine synchronization paths. The smoke report preserves pool allocation records even if readiness fails, and includes the final 60 native log lines and process exit code. A failed startup is not equivalent to zero slot admission. No new fences, content checks or warmup are added.

### GPU-side retirement (opt-in)

--gpu-retirement with --independent-dma uses a compute timeline signal per consumed split, and attaches the greatest prior retirement ticket of each accepted slot-copy batch to the transfer queue submission. Signals are submitted before dependent DMA. Unsupported transfers and rejected prefixes retain CPU retirement waits. Slot-only and ordinary destinations are batched separately in this mode. The existing path is the control. Compare gpu_retirement_dependencies, slot_retirement_wait_ms, broad_prefetch_wait_ms, output IDs and tokens/sec. This does not retain weight contents or remove all backend synchronization. Native build and hardware testing pending.

### Immutable retained weight slots (experimental)

--retained-weights-mib reserves part of --execution-slots-mib, not extra VRAM. Requires --gpu-retirement and --independent-dma. A reserved slot belongs to one exact immutable original model tensor (pointer, backing buffer, data address and byte size). The original model must outlive the scheduler; not for training or in-place model mutation. No eviction or reuse for rolling scratch. Fill lazily on the first actual inference DMA submission, retain its completion ticket across graph replans, and skip future transfers of that source. A demand fallback invalidates the cache ticket. The actual consumer still depends on the original fill completion. No synthetic prefill or readback. Compare matching output IDs, retained_weight_hits, retained_weight_saved_bytes, actual request_host_copy_bytes, pool capacity and scheduler wait counters. A 2048 MiB pool, eight splits and 800 MiB cache should accommodate six 131.25 MiB Devstral matrices plus nine rolling slots (subject to allocation and graph changes). Native build and GPU qualification pending.

### Startup ingress A/B

The smoke test accepts --storage-depth 8 --storage-chunk-kib 32768 --storage-inflight-mib 256 --striped-schedule adaptive --gpu-timestamps. Compare the actual native queue records and adaptive_lane_rows, not just requested settings. The older defaults remain 12 slots at 16 MiB. Rebuild Vulkan after changes to copied native headers. Startup timestamps are collected after existing fences, not extra model reads or prewarming. Timestamp sums can overlap and are not exclusive GPU busy time. A requested schedule with no native records is unqualified.

### Larger explicit startup staging budgets

The GPU startup path accepts 64..2048 MiB, with the maximum derived from 32 slots times 64 MiB. The default is unchanged (256 MiB for GPU publication). Set --storage-depth 8 --storage-chunk-kib 65536 --storage-inflight-mib 512 to test eight 64 MiB slots. The standalone load-gpu-native command derives its budget from the requested slot count and chunk size (at least 256 MiB). The ring allocates only the requested capacity plus alignment overhead, not the entire configured ceiling. Existing alignment, even slot count, bounded request count and completion checks remain. The separate pinned-host RootsMap phase retains its existing per-lane budget. Larger staging consumes more host RAM and is not necessarily faster. No warmup or model verification changes.

### Experimental cross-context startup and inference optimization

Four opt-in controls are independent: --parallel-host, --fuse-retirement, --inference-timestamps and --auto-retained. Host work starts after all model buffers exist and joins before the host context is published, including on cancellation. The shared disk bandwidth can make parallel loading slower; compare total readiness, not the sum of overlapped intervals. Retirement piggybacks on the final submitted graph command buffer after the timeline exists, with the existing explicit signal as fallback. Profiling collects bounded timestamp pairs after existing synchronization (4096 pairs per cleanup; incomplete or unsupported queries may be missing); sums are not exclusive GPU busy time or measured overlap. Auto budget uses actual non-host-visible local heap budget minus --vram-reserve-mib (default 1024); --auto-rolling-mib reserves 768 MiB by default for rolling slots. Explicit execution and retained values remain caps; zero retained cap in automatic mode allows the remaining available budget. No live eviction; the snapshot is frozen per scheduler. If budget information is unavailable, automatic pool admission is disabled rather than assuming installed VRAM is free. No model readback or synthetic warmup. Hardware qualification pending.

### Resident CPU/GPU placement benchmark

Use tests/devstral-striped-smoke.py --placement native --gpu-layers auto --engine ... --model ... --map ... --storage-depth 8 --storage-chunk-kib 65536 --storage-inflight-mib 512 --striped-schedule adaptive --threads 8. This selects upstream automatic fit and ordinary CPU/GPU layer execution; no host FFN override, lookahead, independent DMA, or execution pool. An exact --gpu-layers N disables fit and gives a placement-matched comparison. Add --normal-engine (no map required) for the conventional loader control, including an external compatible server executable. The test retains the same completion prompt, seed, temperature, token limit and context. Use --striped-cpu to opt into allocating ordinary CPU weights rather than importing read-only mappings and read those weights from the stripes. Repacked CPU types and lazy tensors remain on their normal paths. Vulkan_Host is eligible for the existing striped host reader. Add --parallel-host only after measuring sequential startup; both consumers share physical disk bandwidth. No warmup or model readback. Use actual offloaded layer and allocation logs, not requested counts, when comparing. Auto fit is not guaranteed to select identical placement across different engines. Native Windows build and performance qualification required.

### Resident tuning and layer-aware startup (experimental)

Use --threads 20 --threads-batch 24 to independently select decode and prompt thread counts. Optional --cpu-mask / --cpu-mask-batch take explicit hexadecimal OS logical CPU masks; --cpu-strict requires a generation mask and pins threads using llama.cpp's native controls. Do not assume a logical CPU index implies a performance core. The benchmark explicitly sets log verbosity and records existing model phase timing, tensor phase timing and new cumulative allocation/weight I/O/postprocessing stages. --load-order layer orders validated host tensors and already-coalesced device-local GPU extents by the earliest GGUF block index (embedding first, output last); adaptive lane balancing remains intact. Unknown names use conservative late rank. Per-lane order is a hint; edges and coalesced ranges are not necessarily ready in global layer order. No model execution before complete publication is enabled. --host-storage-depth, --host-storage-chunk-kib and --host-storage-inflight-mib independently tune the host reader per shard (defaults 4, 16384, 64), up to 512 MiB per shard. GPU staging remains a separate budget. These settings apply to actual model reads only; no verification or synthetic warmup. A shared host/GPU admission queue, CUDA ingress and execution-ready graph barriers remain future integration work.

The helper tests/roots-cpu-topology.py reports actual Windows CPU-set efficiency classes and suggested group-0 affinity masks, without binding any processes. The tests/tune-devstral-native.py runner compares repeated real prompt runs with independently chosen decode:batch thread pairs and optional conventional CUDA control. It reports medians, excludes mismatched token sequences and keeps per-run reports. OS caches may persist between fresh processes. Use --gpu-layers with exact counts when placement must be matched, and do not infer the fastest affinity policy from efficiency class alone.

### Shared resident startup ring (experimental)

Use --placement native --striped-cpu --shared-storage --storage-depth 8 --storage-chunk-kib 65536 --storage-inflight-mib 512 --striped-schedule adaptive. Shared mode replaces the separate host queues with a single mixed CPU/GPU plan and a single bounded staging ring. CPU destination stores finish before staging reuse; GPU destinations retire by transfer fence and are acquired by the compute queue before publication. The range ledger covers every shard fragment; the model-side tensor ledger covers admitted host and device-local tensors including fallback tails. Native model readiness is still a full-model barrier. No graph execution before readiness, no weight readback, no synthetic warmup. The mixed ABI does not change the old GPU-only ABI. If mixed admission fails before writes, established separate reads remain available, but the smoke test reports shared qualification failure. A failure after admission aborts the load. Mixed mode ignores separate host queue sizes while admitted. --load-order layer ranks both destinations by earliest tensor layer; file mode sorts both by logical offset. Coalesced GPU ranges may span several layers. Adaptive lane counters now include CPU and GPU bytes in shared mode; GPU-only and CPU-only byte counters remain separate. Windows hardware qualification required.

Use `roots-striped-hello hello-gpu-shared <workspace>` to test the mixed ring using synthetic data only, including unaligned host edges, destination sentinels, a cross-shard GPU range and truncated-shard rejection. Shared readiness timing distinguishes host-range publication from GPU transfer retirement; compute visibility is established by the final handoff. The shared ring currently performs CPU copies on the I/O owner thread (not a dedicated publication worker); measure the impact before making it the default.
