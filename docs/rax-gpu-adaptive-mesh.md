# GPU residency and adaptive mesh dispatch

## Changes

- The elastic pool no longer forces zero after a third shrinking budget
  sample. Use an escalating 128/256/512 MiB pressure margin bounded by half
  the observed usable budget; cap-only changes remain exact. Segmented
  reclamation and the existing retired-token safety checks remain in place.
  Actual exhaustion, a zero cap, or segment granularity can still yield zero.
  Log every host budget decision before reallocating.
- `--attention mesh` now defaults to automatic TMA selection. For padded
  KV extent below 2048 or multi-row prefill, retain stock CUDA attention.
  For longer single-row decode, try hardware TMA, use automatic MMA for
  supported 128/256 GQA geometries, and fall back to stock if TMA is not
  supported. This is a conservative initial heuristic, not a measured
  stock/TMA crossover or universal performance qualification.
- Explicit ROOTS_RAX_MESH_TMA=0 keeps legacy scalar mesh.
  Explicit =1 retains forced TMA (and legacy scalar fallback).
  ROOTS_RAX_MESH_TMA=auto selects the new policy.
  ROOTS_RAX_MESH_TMA_MMA=0|1|auto overrides MMA choice.
  Hybrid policy has separate numerical identity; existing explicit
  benchmark routes retain their identities. No record format changes.

## Test

Build roots and roots-rax-host, and run the portable residency and dispatch
policy regression checks. On the target GPU run stock, default mesh and
forced TMA with the same model, prompt, greedy decoding, token horizon
and comparable expert pool/memo coverage. Compare short and long contexts
and actual graph replay timings. The existing host-submission counters
are not graph replay execution counters. Check greedy parity separately.
The conservative crossover should be replaced by measured per-device,
geometry and context-range performance evidence. No runtime timing or
synchronization is added to the CUDA graph submission path.

The remaining work is full GPU-measured admission, tile tuning, batched
mesh prefill and qualified upstream projection fusion. Do not claim that
the adaptive heuristic is always optimal.
