# Adaptive execution and projection groups

The existing Memory Fabric remains the owner. No separate pointer registry,
model loader, or executable code cache is introduced.

- adaptive-execution.h: choose a qualified synchronous CPU/RAM or device
  implementation based on current immutable residency, measured compute,
  queue and compile cost, and estimated source/promotion costs. Selection
  and acquisition happen in the same owner job. Only validated, scoped
  region views reach a trusted callback.
- adaptive-rootsmap.h: shared persistent RootsMap reader -> bounded aligned
  staging -> resident RAM, using the existing filesystem-array pipeline.
  Construct the reader with the desired queue settings. Use the existing
  native_cuda_engine::promote callback for pinned-RAM to CUDA promotion.
- tensor-projection-group.h: common symbolic lowering for adjacent,
  single-token Q8_0 projections with identical activation views and
  contiguous weight/output row ranges. No weight value or precision change.
- tensor-program-aot.h: includes grouped and original graph variants in
  the model-specific PTX inventory. Static projection kernels are already
  emitted by tensor-emit-ptx. Use the existing trusted exact-source/SM
  CUBIN cache, with PTX fallback.
- tensor-cuda-executor.h: execution_options::group_contiguous_q8=true
  requests the same lowering before runtime compilation. It cannot
  manufacture contiguous layout from independent device allocations.

## Qwen integration (opt-in)

Set ROOTS_AUDIO_GROUP_Q8=1 before starting the existing native HTTP server
or native session test. The recurrent engine chooses contiguous QKV and
gate/up storage before ingress; it emits ordinary views and lets the shared
lowering pass merge them. The original GGUF offsets may be noncontiguous.
Existing RootsMap ingress scatters the exact ranges into disjoint slices
of a single allocation. The loader's default whole-object contract remains
unchanged. Mixed-format groups retain the original path. No plan-file
schema change or RAX/RCT numerical route activation.

Look for qwen_projection_grouping=yes groups=... removed_projections=...
in the talker and predictor diagnostic logs. Compare actual code/frame
throughput and PCM with the existing ungrouped model; individual benchmark
speedup is not whole-session speedup.

Build the header contract and existing residency/AOT tests:
    cmake --build build/memory-fabric-native --config Release --target roots-adaptive-execution-check roots-tiered-residency-check roots-tensor-program-aot-check
    ctest --test-dir build/memory-fabric-native -C Release -R "memory-fabric-(adaptive-execution|tiered-residency|tensor-program-aot)" --output-on-failure

Build the optional live route:
    cmake --build build/memory-fabric-native --config Release --target roots-qwen-native-recurrent --parallel 12

The deterministic contract uses a simulated GPU. Placement currently
covers immutable read inputs and one device tier, not arbitrary writable
tensor migration. Operations must finish before their callback returns,
including failures. Queue futures do not imply compute/copy overlap.
Caller-provided costs must include any output movement and compile cost
needed by its operation contract. The current cost model is a serial
estimate, not a global scheduler or reservation for concurrent engines.
Remote execution, multi-GPU route selection, event-backed asynchronous
leases, and measured overlap remain separate extensions. No automatically
selected approximate route, remote executable artifact, or persistent
pointer is introduced.
