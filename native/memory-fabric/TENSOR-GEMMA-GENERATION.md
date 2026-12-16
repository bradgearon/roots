# Native Gemma decoder: original ranges, model AOT, short-context attention

This is a bounded qualification path for the same dense Gemma4 architecture as
TENSOR-GEMMA-NATIVE.md. Existing manifests still work. No production endpoint.

- Model-specific AOT: build the ordinary roots-tensor-aot target, then use
  roots-gemma-native-check PLAN --emit-ptx AOT_DIRECTORY. This requires no GPU;
  it reads validated symbolic programs and adds exact immediate-specialized
  pointwise PTX modules to the existing inventory. Run compile-tensor-aot.py
  --directory AOT_DIRECTORY --ptxas PATH --arch sm_120 --incremental.
  ROOTS_TENSOR_AOT_DIR selects the resulting trusted local directory. AUTO
  selects available compiled modules on the first occurrence, with the exact
  source check retained. The bounded in-process kernel cache is now 256.
- Attention: contiguous unscaled Q*K^T, softmax and P*V for one query head,
  up to 32 history positions and width 2048, can execute in one CTA instead
  of three launches. Raw scores and probabilities are still written.
  Disjoint views required; SM70+ only. All graph dependencies retained.
  --no-attention-fusion disables the optimization. Not FlashAttention or
  one launch for all query heads. Longer contexts use existing operations.
- --gguf-direct: Python exports offset/length records for packed and FP32
  projection matrices instead of duplicating weights. Original GGUF is
  explicitly provided via --gguf FILE to the native runner. File size and
  metadata-prefix fingerprint detect accidental wrong source; not a full
  integrity hash. Trusted immutable local files only. F16/BF16 projection
  matrices that need FP32 conversion and small constants still use sidecars.
  Embedding rows are read and dequantized on host. Existing striped file
  range reader uses unbuffered reads when aligned, otherwise buffered.
  Bounded host staging then fabric upload, NOT NVMe-to-VRAM peer DMA.
- --generate N (1..32): --all and --gguf-direct implied. Preplans prompt
  and N-1 future positions (combined maximum 32). Each position after
  prefill consumes the prior selected token. Weights and per-head KV
  remain allocated until last use. Full logits are copied to the host
  for greedy or temperature sampling; --seed controls the RNG. Stops on
  configured EOS or requested count. --logits FILE writes little-endian
  F32 vocabulary logits, suffix .1, .2, ... for multi-step plans.
  No tokenizer, text service, batching, speculative decoding or unbounded
  context growth yet. Use --temperature 0 for reference comparisons.
  No claim of GPU-only sampling or end-to-end zero transfers.
- compare-gemma-logits.py uses llama-server /completion with the exact token
  prefix, compares greedy IDs and log probabilities of the reference top
  tokens, and reports top-set overlap. It does not access raw reference
  logits; full-vector numerical parity requires a separate reference dump.
  The script follows native tokens even after a mismatch.

Suggested qualification: real layer0 --gguf-direct with reference, ordinary
and fused graph, then --generate 4 from tokens 2 100 and compare reference.
Repeat with ordinary attention and new fusion. Record total_run_ms, GPU and
executor timings, peak residency, file/upload bytes, kernel launches, AOT
loads and PTX loads. Timings include different scopes; do not infer
continuous-generation performance from cold startup or GPU-only times.
