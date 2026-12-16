# Roots Android native adapter
Android uses the existing `Roots::Runtime`, memory fabric, RCP/RCT
assembly and RAX Plan. No separate llama inference frontend, allocator,
tensor instruction set or model runtime is built by this target.

## Build
From the existing Windows checkout:

    .\scripts\Build-AndroidModelApi.ps1 -Sdk G:\sdk -Vulkan -Push

The script builds in build/mobile-native-vulkan (or mobile-native-cpu),
not the previous llama-based build directory. The NDK supplies Vulkan
headers and library; a desktop Vulkan SDK is not required. -Push deploys
the native binaries and runs on-device packed, DMA, GGUF, PLaMo graph,
Vulkan projection/logit parity and mixed assembly checks. The Vulkan build
requires a host glslc (from NDK shader-tools, PATH or -Glslc). It does not install an APK or replace the existing app.

GGUF requires only the pinned b11960 `ggml-base` metadata dependency.
No llama target, model definitions, tokenizer, sampler, GGML CPU backend,
KleidiAI or GGML Vulkan backend is configured. -GgmlDir accepts an existing
pinned ggml directory; the script reuses the prior cached checkout when
present. Otherwise CMake fetches the pinned source but only builds ggml-base.
Use -NoGguf for RCT/RAX raw ranges and ONNX without any GGML.
The HTTP/JSON headers are independently pinned. ONNX uses the matching
official ONNX Runtime Android 1.23.2 AAR; -OrtRoot supplies a cached
extraction, -NoOnnx explicitly omits it.

## Existing native API
- roots/dma.hpp binds symbolic objects to the existing fabric, reads model
  ranges through a bounded or direct RAM ingress, and executes mixed programs.
- roots/vulkan.hpp registers the existing Vulkan provider and copy context.
  The same fabric Move uses native Vulkan copy when compatible; the
  mapped reference TensorProvider executes CPU tensor operations on
  coherent mapped Vulkan buffers. roots/rax-vulkan.hpp adds actual GPU
  compute using a compiled packed-weight RAX projection shader on those
  same registrations; it does not use the GGML Vulkan backend.
- roots/gguf.hpp uses GGML-base for metadata only, the existing RAX
  checked source for named tensor ranges, and existing GGML metadata
  lowering for the Roots tensor dtype and dimensions.
- roots/projection.hpp emits existing matmul_quantized or dense instructions.
- roots/rax.hpp implements the existing mixed::TensorProvider interface.
  Single supported packed projections use the shared RAX Plan and CPU
  runner on borrowed RAM spans. Other supported assembly uses the existing
  mapped reference. The ARM64 FP32 activation path decodes Q4_0, Q4_K and
  Q8_0 directly into NEON registers. No hidden activation quantization or
  dense weight copy.
- RCT MatrixProgram, RCP page directories and packed execution remain
  in the computational-tensor library. RAX Plan, direct packed arithmetic,
  and CPU/NEON paths remain in rax-reference. Android headers only alias
  these shared implementations.

Example with caller-owned registrations:

    auto op = roots::runtime::projection(rows, cols, roots::runtime::isa::dtype::q4_0);
    roots::runtime::MixedRaxCpuProvider provider(4);
    runtime.execute_mixed(owner, {op}, bindings, {}, &provider);

The existing tiered and intent APIs can use the same TensorProvider.
Vulkan supports F32/F16 and Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q4_K/Q5_K/Q6_K
projections. Automatic model selection first probes a real model projection using
cached CPU RAM and Vulkan (single token and 32-token batch). The GPU
endpoint must pass numerical parity and beat the CPU latency estimate
by at least 15%. Eligible shapes on the selected GPU then qualify against
the mapped CPU runner. Decisions are per-process; small and unsupported
operations use the CPU path. Vulkan specializes packed formats and uses
single-token or four-token tiles without expanding model weights.

## Service
One resident PLaMo 3 model, projection or ONNX model per process. Local immutable model
files only; authenticated loopback. Set ROOTS_RESIDENT_API_KEY to a strong
local secret and run from /data/local/tmp/roots-model-api with LD_LIBRARY_PATH=.

    ./roots-mobile-api plamo /data/local/tmp/plamo.gguf --device auto --ctx 512 --packed-budget-mib 1536 --threads 4
    ./roots-mobile-api gguf /data/local/tmp/plamo.gguf --tensor TENSOR_NAME --threads 4
    ./roots-mobile-api rax /data/local/tmp/plamo.gguf --tensor TENSOR_NAME --threads 4
    ./roots-mobile-api rct /data/local/tmp/package --id 0 --threads 4
    ./roots-mobile-api rwm /data/local/tmp/weights/0.rwm --threads 4
    ./roots-mobile-api onnx /data/local/tmp/model.onnx --provider auto --threads 4

Use the actual GGUF tensor name. gguf accepts FP32 activations and runs
the existing typed assembly with RAX CPU dispatch for supported quantized
matrices. rax accepts explicit signed int8 codes and selects Q4_0/Q4_K
from the named GGUF tensor. Raw RAX modes rax-q4_0/rax-q4k also accept
--offset, --rows and --cols. RCT uses the existing packed archive decoder
and shared CPU matrix runner, not the raw GGUF base.

GET /health, GET /v1/models and POST /tensor require Bearer authentication.
POST /tensor for RCT/RAX/GGUF accepts {"data":[...]}. ONNX accepts
{"inputs":[{"name":"input_ids","dtype":"int64","shape":[1,3],"data":[1,2,3]}]}.
ONNX typed numeric/bool and FP16/BF16 bit-pattern inputs are supported,
using ONNX Runtime graph optimization with CPU/XNNPACK selection.
ONNX graph import into native Roots assembly is not implemented.

## Full native PLaMo 3
roots/plamo3.hpp lowers the architecture to existing Roots tensor assembly
and uses the shared provider for projection, with fused QKV and SwiGLU
weights, per-head RMS normalization, split RoPE/YaRN, grouped-query local
and global attention, bounded KV, residuals, final normalization and
greedy decoding. The tokenizer uses the GGUF unigram scores, UTF-8 byte
fallback and PFML3 controls. No external tokenizer or llama context.
Currently only supported plamo3 tensor/metadata geometry is admitted.

Test a local 0.8B GGUF (1536 MiB test cap, 256 token context):

    .\scripts\Build-AndroidModelApi.ps1 -Sdk G:\sdk -Vulkan -Push -Model "C:\models\plamo-3-translate-0.8b-Q4_0.gguf" -ModelDevice auto

The script pushes the model as plamo-model.gguf and runs a real Japanese
to English completion. Compare cpu, vulkan and auto through -ModelDevice.
To rerun without repushing:

    adb shell "cd /data/local/tmp/roots-model-api && LD_LIBRARY_PATH=. ./roots-mobile-plamo-check model plamo-model.gguf auto"

Expected smoke-test output includes roots_plamo_model_loaded=yes,
translation=, prompt_tokens, generated_tokens, prefill_ms and decode_ms.
A nonempty result is a smoke test, not a translation accuracy benchmark.

POST /completion accepts Bearer auth with a request such as:
{"prompt":"会議は来週の月曜日に変更されました。","prompt_mode":"translation","source_lang":"ja","target_lang":"en","n_predict":48,"temperature":0}
It returns text, prompt/output token IDs, timings and GPU dispatch counts.
Use --device cpu for the CPU baseline, auto for measured per-shape
selection, and vulkan to prefer native Vulkan projections. Nonprojection
operators and unsupported shapes execute on CPU; vulkan is not a claim
that every operation runs on GPU. Budget is a cap, not a reservation.
The service uses greedy nonstreaming and layer-major prefill in bounded
batches of up to 32 tokens. Causal KV updates remain ordered within each
layer. The output head runs only for the last prompt token.

## Qualification boundary
The standalone service has native generation and Vulkan projection
fixtures. The existing production Android overlay and its other model
slots are not replaced by this target. Validate real 0.8B model output,
device performance and memory before switching application traffic.
Full RCT/RAX archive-level model orchestration, RCT Vulkan kernels,
ONNX-to-Roots graph import and fully GPU-resident fused graphs remain separate tasks.
No real-device speedup is asserted from host fixture tests.

### RAX memo caches

The standalone PLaMo resident owner uses the same desktop RAX prompt memo
and indexed archive infrastructure. The operation memo uses immutable
weight identity, byte offset, exact geometry and all input activation
bits. A hit skips projection submission; it is not an answer cache.
Complete prompt checkpoints include valid KV and terminal logits;
partial prefix checkpoints exclude invalid or overwritten ring rows.

Default lazy caps: 32 MiB prompt state and 48 MiB operation memo, clipped
by memory headroom after model, KV, microbatch and native workspaces.
Set `ROOTS_RAX_PROMPT_MEMO_MIB` or `ROOTS_RAX_OPERATION_MEMO_MIB` to 0
for a cold benchmark. Use `--repeat 3` with `roots-mobile-plamo-check model`
to compare cold and warm inference within one model owner.

Cross-process persistence is enabled by default in the resident owner
and uses `<model>.rax-cache/` alongside the model. Set
`ROOTS_RAX_PERSIST_DIR` to override this private local directory or
`ROOTS_RAX_PERSIST=0` to disable numerical-state persistence.
The archive may contain prompt-derived activations and KV state.
Model and executable content identities, context, batch, exact ordered
physical partition, driver and numerical settings scope the archive.
Previously verified hashes are reused only while local device/inode,
size, modification and change timestamps remain unchanged.
Set `ROOTS_RAX_IDENTITY_CACHE=0` to rehash every launch.

Adaptive CPU, Vulkan and mixed routes persist qualified per-shape
kernel decisions together with operation records and KV checkpoints.
The archive writer publishes the profile before its checkpoints and
scales its queue to available memory. Unchanged warm requests do not
rewrite the entire archive. Incompatible builds or layouts select a
different archive rather than replaying incompatible numerical state.
Automatic placement estimates all four layer projection families plus
the terminal vocabulary projection, and reuses the saved device plan
on subsequent launches when memory permits. Set
`ROOTS_RAX_RETUNE=1` to measure again. Vulkan driver pipeline data
defaults to the native subdirectory of the model cache.

The portable test runs two separate processes against the same fixture
to check default persistent prompt and operation restoration.
No answer strings, raw device pointers or compiled model frontend
are stored.

The new cooperative Q4 prefill kernel is admitted per shape only after
numeric comparison and measured improvement over the packed matvec
kernel. `ROOTS_RAX_VK_GEMM=0` selects the existing packed path for
comparison. Q6_K projections use packed-word vector decoding.
Dense PLaMo does not have routed experts; the MoE expert-ready group and
RCP expert promotion caches are not used by this graph.

### Roots Android app

The normal APK build links `libroots_rax_translation.so` through
`native/android-runtime/CMakeLists.txt`. Local PLaMo requests use the
same resident owner as the standalone model API. The JNI bridge retains
the existing verified model download, streaming prefix interface and
bounded Java inference queue. Its default device selection is
`gpu@auto+elastic+workers`, with existing CPU-only and explicit worker
preferences respected. The independently cached legacy brain remains
available for FunctionGemma and intelligence models without changing its
JNI ABI. It is not used for local PLaMo translation.

Archives use the app's `getNoBackupFilesDir()/rax-translation` directory
rather than external model/download storage. The cache identity includes
the embedded ELF build ID so changes to the native library invalidate
incompatible numerical state even when Android loads it directly from
an APK. The APK keeps its existing verified 0.8B translation model.
Native RAX Vulkan is built by default independently of the legacy
brain's Vulkan option; `-ProotsEnableRaxVulkan=false` builds CPU-only RAX.

From the repository root, build with `build-android.cmd :app:assembleDebug`
and install the resulting APK to the intended USB device with
`adb -d install -r android/app/build/outputs/apk/debug/app-debug.apk`.
Use Roots' local translation test and inspect `adb -d logcat -s RootsRax`
for the chosen route, disk cache restoration, reused prompt tokens,
operation hits, and per-request execution counts. Initial app caches are
separate from the standalone CLI's archive.

#### Interactive translation latency

The embedded app retains its 4096-token context (subject to model
metadata), but caps its normal prefill arena at 512 tokens. Longer inputs
use successive fitting microbatches. Standalone/API owners retain their
maximum-fit defaults. The app's operation memo prioritizes single-token
projections; prompt checkpoints still cache batched prefill state.

The CPU executor qualifies a full projection per matrix geometry and
power-of-two token bucket, and reuses measured startup CPU decisions.
Causal attention uses one checked Fabric lease per layer, with the
original tensor assembly path retained for parity tests. Persistent
archives retain all compatible admitted records; unchanged prompt
checkpoints are not rewritten, and profile payloads move into the
bounded writer queue rather than being repeatedly copied.

The app logs `profile generated_tokens=...`, projection CPU/GPU time,
attention time, persistence enqueue time, streaming callback time,
residual calls, new qualified shapes, allowed CPUs and caller nice.
Use the same French sample, context and workspace in the standalone
benchmark with `--ctx 4096 --app-profile 1 --repeat 3`. This compares
native execution but does not reproduce the app's Android scheduling
group or Java/overlay work.

#### Visible-screen sequence batching

The embedded JNI model owner supports up to four independent sequence
lanes sharing packed weights, projection workspaces, and one worker pool.
The memory planner accounts for each lane's KV and terminal logits and
reduces lane count if it cannot fit the requested capacity. The 4096
context remains per sequence; the 512-token workspace is shared.

The overlay admits up to four visible jobs. The local translation
provider coalesces arrivals for 45 ms and runs a bounded batch. Each
sequence keeps isolated causal KV positions, prompt checkpoints, output,
EOS, streaming and completion callbacks. Batched prefill flattens token
rows for each layer's projection; decode projects the next token from
each active lane together. Short completed lanes immediately return
their own results; another group begins after the active group finishes.
Desktop routing and the single-owner function-model queue remain intact.
Persistent prompt/operation memo remains enabled by default.

The ARM64 residual path prepares both activation digits using NEON with
the same ties-to-even rounding, residual FMA and bounds as the scalar
implementation. The packed test checks digit bit parity.

For an uncached comparison (standalone benchmark only):

```sh
ROOTS_RAX_PERSIST=0 ROOTS_RAX_PROMPT_MEMO_MIB=0 ROOTS_RAX_OPERATION_MEMO_MIB=0 \
  ./roots-mobile-plamo-check model plamo-model.gguf gpu@auto+elastic+workers \
  --ctx 4096 --app-profile 1 --screen 4 --repeat 3
```

The command alternates serial/batch order, prints every translation and
reports elapsed time, aggregate generated tokens per second, projection
submissions, and exact token matches. The first iteration can include
new kernel qualification. The app's normal always-on persistence is
not disabled by this benchmark. Logcat reports `screen_batch` and
`sequence_complete` separately; batch operation counts are not attributed
to individual requests.

#### Progressive screen presentation

The screen batch prioritizes the shortest remaining prefill first.
Up to 32 prompt tokens share an initial interactive tile; once a lane
is decoding, up to 16 additional prompt tokens can share its next
projection. A lone remaining prompt may use the entire fitting batch.
There is no longer an all-prompt prefill barrier. This favors latency
to the first visible prefix, at a possible cost in aggregate throughput
from additional weight passes. The normal model context and persistent
cache are unchanged. Logcat reports `sequence_first_prefix`,
`first_token_ms`, and `streamed_prefixes` for each lane.

The attached overlay compositor distinguishes geometry changes from
text-only updates. A valid in-flight text frame is not rejected just
because a newer prefix arrived. Actual geometry invalidation, hiding,
or a new target still rejects old frames. The UI retains the latest
provisional prefix per active request and reapplies it to measured
positions after accessibility snapshots; final completions replace
only their own prefixes. Provisional text is never committed to the
translation cache.

#### Exact shared prefill cache

A complete prompt checkpoint can now restore a shorter matching token
prefix, provided every required KV row is still retained (never slice
a checkpoint after a local ring has overwritten needed history).
Terminal logits are restored only for the exact complete checkpoint.
Repeated identical prefix snapshots are deduplicated. During screen
prefill, a lane can defer redundant work and restore a shared checkpoint
produced by another lane in the preceding tile.

The embedded app and `--app-profile 1` benchmark request a lazy 64 MiB
prompt memo cap, still clipped by RAM/queue headroom. Small projection
batches up to the admitted decode lane count now participate in the
existing exact operation memo. Keys still include projection geometry
and every input activation bit; batch reordering may miss. Large new
prefill tiles rely on the KV checkpoint memo rather than filling the
operation cache with large transient activation matrices.

Logcat reports `computed_prefill_tokens`, cache restore/save milliseconds,
and actual reused token counts. Distinct text beyond an exact prefix
still needs model inference. A repeated warm console sample is not a
benchmark of previously unseen screen text. Compare like-for-like app
settings using `--ctx 4096 --app-profile 1 --repeat 3`; no cache-disable
flags are needed to check repeated warm execution. Build/route identity
continues to invalidate incompatible numerical archives.

#### Ten distinct sentences: real translation and cache retention

Use the fixed Japanese-to-English corpus rather than repeating the
single demonstration sentence. It contains ten distinct inputs with
varying lengths, shared translation templates, and human-readable
reference translations. A pass visits each input once; the next pass
revisits the entire corpus in the same order, without clearing the
cache. This exposes eviction under realistic multi-prompt use rather
than only testing an immediate exact replay.

```sh
ROOTS_RAX_PERSIST_DIR=./rax-suite-serial \
  ./roots-mobile-plamo-check model plamo-model.gguf gpu@auto+elastic+workers \
  --ctx 4096 --app-profile 1 --sentences 10 --repeat 2

ROOTS_RAX_PERSIST_DIR=./rax-suite-batch \
  ./roots-mobile-plamo-check model plamo-model.gguf gpu@auto+elastic+workers \
  --ctx 4096 --app-profile 1 --sentences 10 --screen 4 --repeat 2
```

Use previously unused directories for a first-encounter comparison.
Run the same command again to measure restored disk caches; persistence
is enabled throughout. The first pass of an already populated directory
is not necessarily cold. The two modes use independent archives to
avoid allowing one mode to warm the other's first pass. Startup and
qualification are reported separately from corpus timings; first-pass
timings can include lazy kernel qualification.

Each `suite_sentence` reports translation, reference, first-token
latency, prefill reuse, decode and completion time, and exact token/text
match with that sentence's first result. Reference text is for human
quality review, not exact-string scoring. A `suite_group` reports actual
shared projection/cache counters. `roots_rax_suite_summary` gives the
total wall time, aggregate throughput, full prompt-cache hit count,
operation hits/lookups and replay stability. A full prompt hit need not
imply a full operation-cache hit; the bounded memo can evict earlier
projections even while their KV checkpoints remain resident.

#### Operation cache retention and independent CPU tokens

The default 48 MiB resident operation LRU is now backed by up to
512 MiB of persistent variable-size operation records, subject to
available storage and memory headroom. RAM eviction no longer removes
an exact record from the disk tier. The disk file grows as needed,
uses bounded rotating 32 MiB banks, verifies the activation and output
checksums and every input byte, and publishes its directory only after
the qualified numerical route profile is durable. A profile seal rejects
incompatible bank generations. If backing storage fails, the engine
continues with the original RAM memo and profile persistence.

`ROOTS_RAX_OPERATION_DISK_MIB` controls the disk tier (0 selects the
original bounded RAM/profile behavior; values are rounded down to
32 MiB banks and capped at 1024 MiB). Normal app execution does not
need an environment setting.

Contiguous CPU packed projections memoize each token separately, with
distinct keys for FP32 and qualified residual SDOT arithmetic. Cache
hits survive lane reordering and compatible batch size changes;
only missing tokens are gathered and computed using the original
batch's numerical route. Unknown routes must still be qualified first.
GPU and mixed placement continue using whole-batch exact keys.
Large prefill tiles remain subject to the existing memo admission
policy. A warm decode pass may therefore admit additional records
that were not produced in the first mixed prefill/decode pass.

Run the ten-sentence batch suite with `--repeat 3` and then repeat the
same command in a fresh process. Inspect `operation_disk_hits`,
`operation_ram_evictions`, `operation_disk_entries`, `cpu_token_rows`
and output parity. The hit denominator on the CPU now counts eligible
individual token projections instead of full-batch operations.
No cached final answer is substituted for projection execution.

#### Fresh translation acceleration and first-replay coverage

The operation disk tier now uses a bounded asynchronous writer queue
(up to 16 MiB, charged separately in the resident RAM budget). The
producer copies immutable input/output records into the queue; exact
lookups can see queued records even after host LRU eviction. A writer
publishes records in order, after numerical route metadata is durable,
and drains on orderly shutdown. Disk reads on RAM misses are still
synchronous. A full queue applies backpressure rather than losing
records; a changed route profile can still require a durability barrier.

Resident CPU projection qualification fixes the numerical route per
matrix family (type, rows and columns), independent of token batch
size. The selected residual or FP32 arithmetic remains fixed for
prefill and decode. The scheduler explicitly identifies decode token
rows in mixed prefill/decode tiles, allowing their exact operations
to be cached during the first encounter without recording all prompt
prefill activations. This is intended to improve first-replay coverage;
it does not guarantee a hit if exact activation bits differ or disk
records have been evicted.

On AArch64/Linux with SDOT and HWCAP2_I8MM, a paired-row SMMLA kernel
uses the same residual digits and group accumulation order. It is
selected only if the output is bit-for-bit identical to SDOT and the
measured candidate is at least 5% faster. Qualification covers all
six packed residual formats, odd output rows, and token tile remainders.
`ROOTS_RAX_CPU_I8MM=0` selects the previous SDOT path for comparison.

Look for `roots_rax_cpu_route_policy=stable_per_matrix_family`,
`roots_rax_i8mm_kernel=selected` (or `sdot_fallback`), and the
`operation_writer_pending_bytes`, `operation_writer_stalls`,
`operation_pending_hits`, `i8mm_calls`, `operation_hits` and
`cpu_token_rows` suite summary fields. The actual device determines
whether I8MM is supported and profitable. A cold benchmark includes
lazy qualification; compare the same corpus, route and context.
