# Early graph publication contract

This is a staged change, not a claim that llama.cpp runs a prompt before
initial loading finishes.

* The striped range observer fires after the final piece of the logical
  destination retires, not when a storage read is issued. Host copies become
  visible then; Vulkan transfer retirement is distinct from compute acquire.
* A per-load publication gate validates those transitions and can admit a
  dependency set without waiting for unrelated ranges. Its CPU contract
  exercises execution of a first segment while a later range is pending.
* The existing mixed Vulkan route uses this gate to validate actual range
  retirements and final compute acquire. An opt-in qualification mode
  (`--early-range-acquire` on the Devstral smoke test) performs a real
  transfer-to-compute semaphore handoff on each retired GPU range. It
  records the number of pending ranges at the first acquire and handoff
  timings; it deliberately waits on each acquire fence, so compare the
  performance with the default single handoff. The device mutex still
  surrounds the synchronous loader. No early llama graph is dispatched.
* The optional CUDA destination contract supports ordered pieces into an
  existing CUDA allocation and a stream event dependency. It is not yet
  connected to the Windows striped reader or ggml CUDA backend. No GPUDirect
  Storage or NVMe-to-VRAM peer DMA is claimed.

Remaining integration:
1. Plan persistent tensor dependencies from the actual GGML graph, mapping
   every alias/view to its owner, including sector tails and transformed
   weights. Keep source, destination and graph context alive until abort or
   completion. Unknown dependencies must block rather than pass.
2. Refactor synchronous model construction and device lock scope so the
   storage producer can coexist with compute. Use per-range or batched GPU
   acquire tickets and a request-scoped graph dependency consumer.
3. Admit the first real prefill segment before weight_io_complete, recording
   graph submit/start/retire and weight publication timestamps on the same
   clock. Check outputs against the normal full-load path, and test failures.
4. Share the bounded storage plan with the CUDA backend. Each pinned slot
   remains owned until the corresponding copy event retires; a consumer
   stream waits on the recorded event, not a CPU-side completion flag.

Portable contract:
```powershell
cmake -S native/memory-fabric -B build/memory-fabric
cmake --build build/memory-fabric --config Release --target roots-publication-gate-check
ctest --test-dir build/memory-fabric -C Release -R memory-fabric-publication-gate --output-on-failure
```

Optional CUDA destination contract (CMake 3.17+ and installed CUDA toolkit):
```powershell
cmake -S native/memory-fabric -B build/memory-fabric-cuda -DROOTS_MEMORY_FABRIC_CUDA=ON
cmake --build build/memory-fabric-cuda --config Release --target roots-cuda-destination-check
ctest --test-dir build/memory-fabric-cuda -C Release -R memory-fabric-cuda-destination --output-on-failure
```

## Fine range scheduling

Use `--load-order layer-fine --shared-storage --early-range-acquire` to
partition coalesced GPU ranges at layer-priority boundaries. The partition
preserves sector coverage and never duplicates a shared sector. Each rank
bucket reports when its planned ranges are visible, not when the complete
graph layer is ready. In particular, a sector assigned to an earlier rank
may also be needed by a later rank, and uncovered tails still publish after
the ingress call. The ordinary `layer` route remains the throughput control.
Compare request count, first acquire, rank bucket visibility, and total
ingress time. Do not infer first-token overlap from these measurements.

The v2 mixed-ingress observer returns the original range ID after actual
visibility, preserving identity across sorting and shard splitting. The
loader maps each raw tensor to all intersecting destination ranges and
keeps uncovered tails blocked. This is producer-side raw tensor telemetry;
it intentionally does not bypass model postprocessing or admit a GGML graph.

## First model-weight graph consumer

Opt in with `--early-embedding` (and `--early-range-acquire --shared-storage`).
The mixed observer starts a separate CPU backend and executes the actual
GGML GET_ROWS graph on the original host token embedding weight once its
whole range is published. A single explicit token ID (default 1) selects
the row. The producer continues ingesting later ranges while the future
runs; the future joins before any model postprocessing or cleanup. The
result is compared to the same one-row operation after ingress. This does
not reuse the output in the request or execute transformer layers yet, and
requires the embedding to be in the mixed host plan. The smoke test only
qualifies the probe if the graph finishes before ingress ends and the
computed results match. No GPU model readback is performed.

## Exact prompt reuse (experimental)

`--early-prompt-reuse` pretokenizes the known plain completion prompt with
the model vocabulary, bounds it to 128 tokens, and computes the whole
embedding batch while weights are arriving. An exact output comparison
against the post-ingress gather is required before caching. The model
publishes the cache after postprocessing and erases it at destruction.
A matching unmodified Llama graph selects the existing raw embedding
input branch, preserving the original token IDs for other inputs.
Different tokens, mixed inputs, LoRA, embedding transforms/scales, and
unsupported architectures fall back. Cached graphs are not reused;
ordinary graphs are rebuilt if the cached branch is applicable.
The report must show a completed request, early compute retirement, and
matching prepared/reused row sizes. Compare generated token IDs against
a normal control as an additional end-to-end check. No transformer
execution is moved into ingress by this patch.

The prompt reuse architecture allowlist includes mistral3 as well as llama:
both pinned model graph builders call the shared unscaled build_inp_embd.
The semantic gates (no transforms, scales or LoRA) are unchanged. Model
and graph admission rows identify unsupported architectures, inactive
scope, prompt length/token count, and exact-match selection failures.

## First transformer projections

`--early-qkv` implies exact prompt reuse and adds an experimental CPU graph
for layer zero's RMS norm and separate Q/K/V matmuls. The model supplies
actual tensor identities and RMS epsilon; all four weights must be in
the host publication plan, with no projection biases/scales or clamp.
An independent worker waits on the embedding future only after all four
range dependencies retire. Ingress continues; the producer never waits
on the worker until ingress ends. Output comparison is against the same
post-ingress graph. No RoPE, attention, KV cache or FFN is performed and
QKV output is not reused yet. Unsupported placement fails qualification
without reading unavailable weights. Ordinary inference is unchanged.

## Real QKV graph input reuse

`--early-qkv-reuse` implies the earlier QKV probe. The cache is populated
only on exact post-ingress comparison and retirement before ingress ends.
It is keyed by embedding tensor, all four layer-zero weight identities,
and exact token IDs, and erased with the existing model-lifetime cache.
The Mistral3 graph substitutes three F32 inputs before its original RoPE,
attention, KV and FFN nodes, skipping RMS norm and QKV matmuls. It rejects
LoRA, Hadamard, precision overrides, scales, biases, clamps and incompatible
shapes. Cached graphs cannot be reused; nonmatching inputs follow the
ordinary graph. Verify generated token IDs against a normal control;
CPU kernel selection and numeric precision can vary. This is not a full
attention or layer overlap implementation.

The v2 QKV gate checks precision and transforms on the substituted
weights, not unrelated layers, while still rejecting transformed token
embeddings. Preparation, publication and graph admission are logged
separately, with actual versus expected projection dimensions. A cache
miss or any semantic rejection retains the normal graph.

The v3 consumer lives in shared llama-graph.cpp build_qkv, the same
translation unit as the validated embedding consumer. It requires the
actual embedding branch to have been selected, the original weighted RMS
normalization graph to be present, and the cached weight identities to
match. The architecture-local substitution is retired. The ordinary
norm nodes are constructed but are not used by the selected QKV inputs;
normal graph expansion should prune them. The consumer emits admission
records independently of the architecture-local hook.

The v4 consumer removes the conditional graph-context member introduced
in v3. It identifies the raw selected embedding through the existing graph
result, validates the weighted RMS norm's input identity, and resolves the
cache using all four layer weight pointers and exact tokens. This avoids a
new conditional C++ object layout. The dry-run sizing pass must continue to
work without any cached activations; the original path is retained on miss.

## Full dense layer-zero probe

`--early-layer` implies validated QKV reuse. An independent CPU graph waits
for all additional host layer-zero weights, then consumes the early QKV
and embedding activations. It executes RoPE, causal F16 K/V flash attention,
output projection, residual, RMS norm, SwiGLU, down projection and the final
residual. The graph is repeated after ingress to check deterministic output.
Only ordinary/linear RoPE and eligible dense causal configurations enter.
It is an experimental prefill probe, not an equivalence test against the
ordinary request graph, and does not install live KV or reuse layer output.
Unsupported operations are logged and do not invalidate the normal model
load. GPU-resident weights are not admitted. No graph-context layout changes.

The v2 probe handles default-context YaRN extrapolation and both Mistral3
attention-temperature formulas, including the position-dependent query
scale after RoPE. It reports actual rejected configuration fields and any
missing host weight. This still assumes fresh positions 0..n-1 and model
default context parameters, not arbitrary runtime overrides; it is not a
live layer-output equivalence or KV installation test.

`--early-layer-compare` retains the independently qualified output and
marks the ordinary request layer-zero output as a graph output for exact
prompt tokens at positions 0..n-1 in one sequence. It synchronizes and reads
that activation (not weights) after the normal graph completes and reports
exact count, max absolute error, and relative L2 error. Comparison observed
means finite values were compared, not that a tolerance was passed. This is
a diagnostic, not a throughput benchmark, and does not replace live KV.

`--early-layer-reuse` is a separate opt-in experiment from live comparison.
The shared build_cvec layer boundary substitutes the early F32 layer output
for the exact prompt at positions 0..n-1, single sequence, ordinary F16 KV,
flash attention, no active adapter, and matching runtime RoPE/temperature
parameters and weight identities. Ordinary attention and KV writes remain
in the graph, so attention output projection, FFN and residual work should
be pruned, not the live cache updates. No conditional context layout change.
Compare generated tokens with the non-reuse control; timing and pruning
remain to be measured on hardware. This is not yet a general prefix-cache
or arbitrary context reuse mechanism.

## Host prefix chain

`--early-layer-chain` implies live comparison, not layer reuse. Admit a
contiguous dense host-resident prefix (exclude the last layer with output
row selection); stop at the first incompatible layer or missing host
weight. Each additional layer joins its predecessor's immutable activation
future and waits for all of its own weights to retire. Storage callbacks
submit without waiting; no GPU weights are copied or read back. Join all
submitted work even on error; publish only the prefix retired before
storage completion. Compare each pinned boundary against the live request;
report the contiguous bitwise-equal-value prefix, with finite values and
zero absolute error required. No later-layer substitution or KV changes.
The probe may add startup overhead when work finishes after ingress and
comparison synchronizes normal inference; it is not a speed benchmark.

The first ten-layer run completed the host prefix but only layer zero
matched the live graph. Every later layer matched 5120 of 138240 elements.
`--early-layer-chain-trace` retains raw Q/K/V and attention output of layer
one and pins the corresponding live tensors. It reports exact per-token
row counts and first divergent row, plus numerical errors. Pinning may
change graph optimizations, so compare the normal chain result with this
diagnostic. No later-layer substitution is enabled.

Layer-one raw Q/K/V matched all elements, but attention diverged from
position one. The same trace flag now pins Q after RoPE/temperature, K
after RoPE, the first prompt-length rows of the live F16 K/V cache, and
the padded causal mask. Cache comparison requires single-stream packed
rows and assumes fresh consecutive slots (the smoke request). Mask
comparison checks all rows, including padding. No model weight readback
or unqualified activation substitution is introduced.

### Attention geometry parity

The extended trace confirmed exact raw Q/K/V, post-RoPE Q/K, valid F16
cache rows and all 378 causal mask pairs. The ordinary KV-backed graph
uses 256 positions and n_kv_max=0, while the independent graph previously
used 27 and n_kv_max=27. Pad the early K/V tensors with zero rows and mask
all padding with negative infinity; use the same n_kv_max setting. Retain
unpadded trace sizes. Report actual scheduled live flash-attention backend,
shape, strides and scale for layers zero and one. This is a geometry parity
experiment, not a confirmed root-cause fix. Keep exact qualification and
all existing reuse restrictions.

### Initialized chain configuration

The geometry-parity run identified the first divergence: early layer one
used attention scale 0 while the live CPU graph used 0.0883883461. Raw
Q/K/V, post-RoPE tensors, F16 cache rows, mask, backend and geometry all
matched. The chain specification was copied before the beta_fast,
beta_slow and kq_scale assignments in the model patch. Move the chain
construction after all of those assignments; retain the original patch
marker for already-patched source trees. Reject zero or nonfinite resolved
attention scales at execution rather than allowing uniform attention.
Exact live qualification of the complete prefix is still required.

## Full host-prefix reuse (opt-in)

The scale initialization fix qualified all ten host layers exactly for the
27-token Devstral smoke prompt. `--early-layer-chain-reuse` retains each
retired layer's output and F32 post-RoPE K / raw V. The real request checks
exact tokens, model-weight identities, resolved runtime parameters, fresh
causal mask, consecutive K/V slots and no adapters or KV rotations. It
replaces only the contiguous eligible prefix, using ordinary cache
set_rows operations and the cached layer boundary. No prompt attention,
QKV or FFN is rebuilt for reused layers. The last layer stays ordinary.
A separate comparison run is required for numerical qualification; a
reuse run reports actual supplied graph inputs and completed request,
not new live-equivalence measurements. Compare generated tokens to the
ordinary control. No GPU-prefix execution or general prefix caching.

The first full-prefix reuse run retired all ten layers but supplied zero
cached boundaries. Add explicit KV publication counts, layer-zero KV
reference equality, first failed graph-admission predicate, cache lookup
and parameter mismatch reasons, and first differing fresh mask/slot.
Require the ordinary cache index tensors to have one element per token
before building the temporary index probe. No semantic guard is relaxed.

The second reuse run published 10 layer outputs and 10 KV states, with
exact layer-zero KV reference equality, but emitted no architecture
admission or lookup rows. Compile Mistral3 as a standalone source instead
of in the model unity batch, explicitly set the Windows Vulkan feature
define on that source, and trace graph dispatch and architecture entry.
The entry trace exists outside the backend conditional to distinguish a
missing feature define from a missing or stale architecture object. This
is a build/dispatch experiment, not a confirmed root-cause fix. Do not
relax the existing admission checks.

## First GPU boundary probe

The standalone Mistral3 build qualified all ten host-layer reuse inputs
and completed the reference token sequence (27 prompt tokens, 215.054 ms
prompt, 226.052 ms request TTFT). `--early-gpu-layer` extends diagnostic
chain execution to one fully device-resident layer on the same backend.
All its tensor extents must be covered by acquired ranges without tails;
all previous host work must be ready without waiting. Run the independent
GGML QKV and dense layer graph on the ingress owner thread, using the
existing device-local weight buffers. No GPU weights are read back;
small QKV and activation readbacks are part of this experiment. The
storage callback pauses while the GPU graph runs; already submitted I/O
may progress. This is not yet independent GPU scheduling. Report actual
dispatch/compute/finish timestamps and compare the retained GPU boundary
against the normal live graph. No GPU activation reuse. Unsupported ops,
mixed placement, missing dependencies or insufficient device memory must
fall back to ordinary inference; exact live equality is required to qualify.

## Contiguous Vulkan suffix probe

Layer 10 qualified on Vulkan0 for the 27-token Devstral smoke request:
138240/138240 exact, zero error, dispatch 1496.284 ms with 36 ranges
pending, completion 1543.717 ms, ingress completion 2542.037 ms.
`--early-gpu-chain` extends the same diagnostic to a contiguous sequence
of fully acquired same-device layers. Stop at an unsupported layer,
missing or tail-blocked weight, device change, failure, or the final
storage publication. Each stage uses the preceding activation and
retains results only for live comparison. Existing single-layer flag
continues to limit the probe to one GPU layer. Report admitted, retired,
and exactly matching contiguous GPU layer counts separately. This still
runs synchronously on the ingress callback thread and still uses small
activation readbacks; it is not proof of independent queue overlap or
end-to-end latency reduction. No GPU reuse or relaxed tolerances.

## Combined CPU/Vulkan prefix reuse

The 27-token Devstral chain comparison qualified layers 0–38: ten CPU
and twenty-nine Vulkan layers, 5,391,360 exact finite activation values.
Layer 38 finished at 2414.343 ms, before ingress ended at 2471.029 ms.
The final transformer layer remains on the ordinary graph. The new
`--early-gpu-chain-reuse` mode enables both the GPU chain and existing
prefix consumer. Retain post-RoPE F32 K and raw V for each eligible GPU
stage, publish only a contiguous KV prefix, and let ordinary graph cache
writes perform F16 conversion at the actual destination slots. All
existing model identity, runtime attention, prompt and fresh-cache
admission restrictions remain. Report actual GPU reuse separately from
live comparison; require matching reference output tokens in hardware
qualification. The mode still transfers small activations and KV rows
through host memory and runs inside the ingress callback; it is not a
zero-copy activation path or independent GPU scheduling. A partial prefix
is safe to consume if later layers fail or are not ready.

## Compact request-side prefix

The first combined reuse run installed all 39 layers and 29 GPU layers,
with 95.385 ms request prefill and 107.761 ms request TTFT, matching the
reference completion. Ingress finished at 2561.629 ms on the ingress-local
clock; readiness was 4315.553 ms on the process-launch clock (the difference
includes pre-ingress setup as well as post-ingress orchestration).
`--early-prefix-compact` implies combined CPU/GPU reuse. Do not materialize
unused per-layer activation inputs: when another layer passes the complete
identity/context admission, release the preceding input's copied activation
rows. Retain all K/V writes, and allocate the last accepted activation only
at the first ordinary layer, including partial-prefix fallback. Log actual
input upload bytes and qualify one final boundary plus all KV rows. With
39 layers and 27 tokens this reduces activation input payload from
21,565,440 bytes to 552,960 bytes, while retaining 8,626,176 bytes of F32
K/V payload. This is not GPU-resident chaining: loading still uses host
activation readbacks, and the ordinary graph still uploads K/V. Keep the
previous mode for comparison, and check generated tokens against reference.

## Startup placement control

Compact mode qualified all 39 layers, one activation boundary (552960
bytes), and 8626176 bytes of KV input; request prefill 77.184 ms and TTFT
99.925 ms. Five pre-final model passes total 744.547 ms in logged model
phases. The metadata cache was disabled (it is pool-session scoped).
Before broadening its lifetime, compare ordinary auto-fit against a known
explicit offload count. For b11960, i_gpu_start = n_layer_all + 1 - ngl;
40 transformer layers with first GPU layer 10 imply ngl=31 including
output. This is a candidate, not a verified fixed placement. Use
`tests/devstral-startup-pair.py --fixed-gpu-layers 31 --repeat 3 -- ...`
with the existing compact smoke arguments (omit placement and gpu-layers).
The harness alternates order, uses distinct process launches and rejects
pairs with different host/GPU byte counts, prefix counts, prompt counts,
activation/KV payloads, or output tokens. Report exact process-launch to
first-token time including the health-to-request interval, and the sum of
recorded pre-final model phases. Explicit placement is machine/model/
context-specific; do not persist or automatically apply it to a changed
VRAM budget without requalification. No engine changes in this experiment.

## Mistral3 reserve probe reduction

Three alternating fixed-placement pairs qualified all 39 reused layers,
identical output tokens and weight placement. Median cold launch TTFT was
3332.715 ms fixed vs 4275.909 ms auto; median paired savings 984.786 ms.
Model passes fell from six to one. At fixed 31 offload layers the next
experiment skips architecture-unrelated fused-op capability probes for
Mistral3 only (GDN, lightning indexer, DeepSeek HC, top-k mask). Preserve
Flash Attention capability resolution and ordinary worst-case reserve
allocation. No change for other architectures or training. Report reserve
setup, probe and total times; use `devstral-startup-pair.py --stage reserve
--fixed-gpu-layers 31 --repeat 3 -- ...` for alternating exact-output
controls. This does not remove actual context allocation, model loading,
or GPU activation readbacks. Do not treat probe savings as measured until
the paired hardware run passes.

## Merged early GPU QKV/transformer graph

Reserve A/B: all three pairs qualified; ordinary median reserve 24.796 ms,
fast 14.378 ms, paired launch savings only 4.666 ms. Keep optional.
The next experiment uses one GPU graph instead of two per early GPU
layer (`--early-gpu-fused`). QKV tensors are now graph-local matmul
results, reshaped directly into attention operands. No QKV readback or
re-upload and no duplicate activation input upload. Validate every QKV
weight's shape and device, plus every graph operation. All layer output
and required KV readbacks remain for the existing registry and exact
comparison. Failures stop the early prefix, not ordinary inference.
Qualify with the diagnostic mode first (no compact/reuse); the smoke
reports retired fused layers, logical transfers avoided, and exact live
comparison. For the 27-token 29-GPU-layer case the expected elided
payload is 54,521,856 bytes (not measured physical PCIe traffic).
This does not yet keep consecutive layer boundaries GPU-resident or
separate the compute queue from the ingress callback.

## GPU-resident activation boundary

The fused graph diagnostic qualified 29/29 GPU layers and 39 total, with
54,521,856 logical bytes eliminated, 191.269 ms summed dispatch-to-finish
and ingress completion at 2378.473 ms. The next opt-in
`--early-gpu-resident` retains the previous graph's completed output
allocation and binds a new graph input leaf to the same device address
via ggml_backend_tensor_alloc. No source graph links or copy fallback.
Reuse one backend for the chain; retain at most two stage graph allocations
while executing, releasing the preceding allocation only after synchronous
compute and diagnostic reads complete. Validate same device buffer type,
layout and actual input alias after graph allocation. Keep existing host
readbacks for numerical comparison and KV publication; they do not feed
subsequent GPU stages. Expected 28 aliases and 15,482,880 further bytes of
logical input uploads avoided for the qualified 29-layer, 27-token case.
Still synchronous ingress callback, not persistent request-side KV or
independent queue execution. Compare exact ordinary outputs first.
