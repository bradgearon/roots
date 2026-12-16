# Vulkan-only real-model math replay

This diagnostic uses the pinned GGML **Vulkan** backend as the stock baseline. CUDA is not configured, compiled, loaded, or required. A stock decode at three context lengths captures unaliased GPU-resident real model weights, activations, and post-position Q/K/V/masks from the GGUF, then releases the full model. Bounded operand snapshots are replayed through standalone stock Vulkan graphs and the native RAX GLSL/SPIR-V candidates. No synthetic weights, random activations, persistent memo, or full-model token-generation timing is used to rank the candidates.

## Windows

With Vulkan SDK (including glslc), CMake, Visual Studio, and a clean pinned b11960 upstream checkout:

```powershell
cmake -S native/rax-vulkan-math -B build/rax-vulkan-math -G "Visual Studio 17 2022" -A x64 -DROOTS_LLAMA_SOURCE=U:/llama-roots-stock
cmake --build build/rax-vulkan-math --config Release --target roots-rax-vulkan-math --parallel 8
.\build\rax-vulkan-math\Release\roots-rax-vulkan-math.exe $gemma 0 20 999
```

Arguments after GGUF: Vulkan device index, repeated operations per pass, GPU layer count. Run with a GGUF that fits the selected GPU. GPU name must uniquely identify the same physical device for stock and candidate. The context is 2048 tokens, with samples taken after stock prefixes of 64, 256, and 1024 tokens. Unsupported shapes and aliased inputs are skipped; missing any operation family or a failed sample exits nonzero.

## Implementation and measurement

- Tensor: reuse Roots' packed-weight subgroup projection shader, including Q6_K; one subgroup per output row. FP32 arithmetic is compared against stock and a double-precision full-output oracle.
- Scalar: native subgroup RMS normalization with a workgroup reduction and shared scale.
- KV mesh: native packed F16/F32/Q8_0 payload reads, GQA, masks, softcap and optional sinks; up to 128 rows per tile, stable unpruned partial states, separate bounded merge for multiple segments.
- Device-local storage uses Vulkan transfer queues for upload when a dedicated family exists, with concurrent buffer sharing and an explicit semaphore handoff to compute. This is not proof of direct NVMe-to-VRAM or physical DMA engine overlap. No transfer or upload time is included in replay measurements.
- Cooperative matrix extension presence is reported, not enabled. Cooperative matrices and integer-dot specializations are separate candidates requiring feature checks and qualification; neither is needed for subgroup execution.
- Compare stock and candidate **submit-to-retirement wall time**. Candidate Vulkan GPU timestamps are supplementary, not compared against stock wall time. Both operate on resident data. Stock graph preparation and candidate pipeline creation are excluded. Candidate reuses a recorded command buffer; stock uses its ordinary graph API. Host-side copies at capture/replay boundaries are diagnostic only, not a claim of an integrated zero-copy decoder.
- Report captured-stock versus replay-stock control, candidate/stock bit equality, relative L2 and a float64 arithmetic reference (all scalar, mesh and projection outputs). An isolated win is a math-accurate candidate with a consistent control and >3% lower wall latency. It does not establish bitwise parity or end-to-end model speed. Do not enable production routes from this result alone.

The original CUDA engine remains untouched by this Vulkan diagnostic. Native Vulkan live-cache ownership, persistent operation memo and end-to-end execution still need separate integration/qualification. The new shaders and executable require build/run on an actual Vulkan SDK/GPU.

## Optimization sweep (real-data replay)

The original evaluator remains a control. Every eligible Q6_K projection additionally tests a packed-word reuse candidate that decodes the high bits and two low words once for four groups; it keeps FP32 activations and does not add quantization error by changing activation format. Attention tests exact union-mask compaction, retaining each original head bias and all rows not masked with negative infinity for every mask head. F16 GQA with matching K/V heads and at most four query heads per KV head additionally tests a grouped half2 shader (two segment geometries). Every candidate is compared to the same original stock output and original uncompressed FP64 oracle. Mask compaction is prepared on the CPU outside the timing and is not a production live index or a claim of free preprocessing. The compacted candidate reads the retained rows in original order. A fully masked query retains one masked dummy row so the original sink/NaN semantics remain. Per-sample `rax_vk_selected` reports a measured math-qualified wall-time win, otherwise stock. `rax_batch_wall_us` measures many resident operations in one command submission, independent from single-operation wall timing. Fresh batch timestamp command recording plus availability checks replaces the old repeatedly submitted one-operation query pair; GPU timestamps remain supplementary, not admission evidence. This does not yet fuse dependent live graph operations, implement cooperative matrices/int-dot, or persist the prepared masks/memo. No production route is enabled.

`grouped_native` uses the original resident packed buffers without CPU compaction, and uniformly skips fully masked segments in the shader. `grouped_compact` uses compacted operands. `preparation_us`, `including_preparation_speedup` and `preparation_break_even_replays` disclose the separately measured host compaction cost (not including upload; break-even assumes identical reusable prepared rows). `rax_vk_selected` records the winning segment count and preparation cost; only isolated arithmetic is ranked. Both stock and RAX single-submit timings use the median of three pass averages. A CPU layout fixture checks the actual mask compaction helper and the Q6 packed-index transformation over 4,096 blocks. Build `roots-rax-vulkan-layout-check` and run it or `ctest -C Release -R roots-rax-vulkan-layout-check`. This tests layout, not SPIR-V execution.

The qualification oracle now evaluates every output row of each projection, decoding one packed weight row at a time with FP64 accumulation. This replaces the initial four-row check and is outside replay timing. Finite full-output reference errors and matching output extents are required before a candidate is counted as a mathematical win.

## Opt-in live graph integration

Run `scripts/Apply-LlamaVulkanRax.ps1` against a separate pinned b11960 worktree, or use the existing Windows Vulkan BAR engine patch (which invokes this adapter). The graph dispatch inserts the same Q6 packed-reuse shader, un-fused RMS subgroup shader, and strided native GQA mesh into the owner's GGML Vulkan command buffer. All ordinary dependency checks, descriptor allocation, scratch reuse, fusion and submission stay upstream. No separate device, model readback, CPU compaction or per-node fence. Only un-fused, aligned, same-owner operations are eligible. Stock remains default; independently set ROOTS_VK_RAX_PROJECTION=1, ROOTS_VK_RAX_SCALAR=1, ROOTS_VK_RAX_MESH=1. Mode 2 on projection/mesh sweeps the measured losing small/512 shapes; mode 1 leaves them to stock. ROOTS_VK_RAX_MESH_SEGMENTS overrides the adaptive segment target (1–128 subject to the 64-row tile bound). Stock cooperative-matrix attention is retained for the longer 512-dimensional operations, with ROOTS_VK_RAX_TRACE=1 reporting coopmat2 selection counts at cleanup. The new RAX routes are not themselves cooperative-matrix kernels. Upstream RMS+scale and other existing fused routes are preserved. This is source integration, not a qualified live speedup.

### Real weight ingress diagnostic (Windows BAR loader)

Set ROOTS_VK_RAX_INGRESS_PROMPT to a real text prompt when running the patched Windows NVMe mixed-publication engine. For Gemma4, the loader registers token embedding, layer-zero RMS weight and separate Q/K/V matrices, then builds a one-token raw embedding-scale → RMS → norm-weight multiply → Q/K/V graph from those original allocations. The existing acquire observer starts an asynchronous task only when all its exact ranges (including supported tails) are visible and other ranges are outstanding. It never waits in the publication callback. On failure or completion, join before weight owners are freed; compare the same GPU graph after loading. Logs include admission/rejection, pending ranges, actual start/end, ingress end and exact replay equality. This is diagnostic only: no Gemma layer/KV/logit substitution, no claim of final output parity, and no full-model duplicate. The mixed path requires the existing eligible RootsMap/source, device-local and early acquire settings; unsupported ranges fall back. Enable the independent RAX graph flags to exercise those kernels in this worker.

## Full live-graph qualification

```powershell
.\scripts\Test-RaxVulkanLive.ps1 -Model $gemma -Upstream U:/llama-roots-stock -Steps 64 -Context 2048
```

The script creates a separate pinned worktree and build folder; stock, projection, scalar, mesh, combined and two 512-dimensional segment sweeps are separate processes. No evaluation callback, operand capture or one-op replay. Each run uses real token IDs and full model graphs; candidate input tokens are teacher-forced to the stock greedy sequence and every logit is compared. The measured decode interval is decode plus backend synchronization, not console, disk reference writes or argmax; load, ready, prefill and first-logits times are separate. Full-logit bit equality and greedy agreement are printed; a loose 1e-3 per-step L2 diagnostic gate is not production admission. The baseline and each variant must have nonzero relevant node counters before claiming a speedup. Repeat runs for thermal/cache variability.

For the actual loader/compute overlap, use `-StreamLoader -RootsMap <existing validated model RootsMap>` (Windows). This applies the repository's full existing loader patch to the same dedicated worktree and runs additional paired ingress-stock and ingress-rax cases. Verify mode intentionally remains enabled for this experimental storage path. The ordinary Vulkan benchmark does not claim NVMe publication overlap. No model file is changed.
