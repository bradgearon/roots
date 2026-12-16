# Gemma native retained whole-position execution

Experimental opt-in optimizations following the four-prediction parity baseline.
Existing single-stage and out-of-place fixture paths remain available.

- Export with --fuse-ffn to use in-place GEGLU and logit soft-capping.
  Two quantized projections + GELU + product can become one grouped kernel
  when geometry, alias and launch-budget checks pass. Other projections and
  RMSNorm remain independent. AOT includes common mixed-format GEGLU variants.
- --whole-token groups up to 128 original stages into a single graph,
  bounded by 16,384 registers and 8,192 instructions. Fresh plans record
  position boundaries; older plans split at prediction boundaries.
  No crossing host token feedback or reference checkpoints. Byte-range
  dependencies are indexed by object; bindings are revalidated on launch.
  Fixed-position graph composition, not a mutable graph for all contexts.
- --stream-load rounds eligible reads outward to device/file alignment
  within file extent, copies requested bytes into two reusable pinned
  buffers, and overlaps the next CPU read with asynchronous CUDA upload.
  Retires copies before publishing. Reports physical and unbuffered bytes.
  Ordinary RAM staging remains; not peer DMA or GDS.
- --repeat N retains allocations and up to 128 graph executables; reruns
  the plan, refreshing embeddings and rewriting cache rows. Compare per-run
  total_run_ms and graph_hits. Logit files are overwritten each run.
  --session reads one fixed-length prompt per line (or "run" to repeat,
  "quit" to exit). Requires a fresh direct generation plan. Requests
  serialize; cache state is rebuilt, not shared across unrelated prompts.
- serve-gemma-native.py launches the native session once, exposing loopback
  /health and /completion. Optional matching local tokenizer.json via Python
  tokenizers; token IDs work without tokenizer installation. Prompt length,
  max generation and temperature fixed by plan/launch. No unbounded context,
  external binding, streaming API, batching or OpenAI compatibility claim.

Qualification: build roots-tensor-transformer-check,
roots-tensor-transformer-cuda-check, roots-gemma-native-check and
roots-tensor-aot. Export fresh four-prediction direct plan with --fuse-ffn.
Add model-specific AOT using --whole-token --emit-ptx DIR, compile inventory
incrementally, and run --whole-token --stream-load --repeat 2 --logits FILE.
Compare against original path and llama.cpp. Also export layer-0 --fuse-ffn
with reference and execute without batching. No speedup assumed.
