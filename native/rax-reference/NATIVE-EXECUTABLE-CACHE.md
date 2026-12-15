# Persistent RAX native executable cache

The optional CMake feature ROOTS_RAX_NATIVE_EXECUTABLE_CACHE defaults on
for the standalone CUDA RAX runtime and the direct RAX host/probe build.
The normal packed reference projection remains the fallback. No model weights,
routing IDs, user prompts, activation values, or device pointers are written to
the cache. This is a CUDA CUBIN, not a result memo or a serialized CUDA graph.

Each observed ordered dense or routed projection geometry queues one bounded worker job.
The worker reads an existing image or compiles exact checked-in device source
with NVRTC for the actual SM, specializing geometry and packing policy.
The cache key incorporates the generated source hash and CUDA toolkit version.
The worker writes a checksummed, size-bounded .rax container and atomically
renames the temporary file. Only local, user-controlled cache directories are
used; the checksum detects corruption, not malicious modification.

On Windows the cache is under %LOCALAPPDATA%/Roots/RaxExecutableCache/v1.
On Linux it is under XDG_CACHE_HOME/roots/rax-executable/v1 or ~/.cache.
Every fresh context must qualify the executable on two real non-memoized
projections: reference output and status are compared bit for bit before using
the new kernel. Qualification adds two one-time stream waits and bounded scratch.
Compile/disk work is asynchronous. Failed or unavailable optional paths keep
the original reference projection. Set ROOTS_RAX_NATIVE_CACHE=0 to disable
runtime discovery and dispatch. Rebuild both the standalone static archive
and host if ROOTS_LLAMA_RAX_RUNTIME_LIB is in use.

## Validation on CUDA hardware

1. Build the existing roots-rax-runtime and roots-rax-host targets.
2. Run the existing routed GPU self-test and the host completion verifier.
3. Start the host, send a longer non-memoized prompt, and look for stderr:
   rax_native_executable=compiled ... persisted=yes
   rax_native_qualification=exact ...
   rax_native_dispatch=yes ...
4. Stop the host, start the same model again and send a different prompt.
   Expect rax_native_executable=disk_hit, qualification and native dispatch.
5. Compare output tokens and logits against ROOTS_RAX_NATIVE_CACHE=0 and
   measure new prompts independently of prompt memoization.

Scope: ordered dense Q5_0/Q8_0/Q4_K/Q5_K/Q6_K and routed Q4_K/Q5_K projections, including indirect tables and memo-aware dispatch. Activation preparation still uses the existing kernel. This does
not yet fuse layers, materialize RCP backing or compile a separate binary per
expert ID. The cache is bounded to 256 geometries per process; automatic
cross-version disk pruning and asynchronous GPU shadow validation are future
work. Native performance must be measured; shape specialization alone does
not guarantee a speedup.

## Fused activation + routed projection (phase 2)

For Q4_K/Q5_K routed shapes with at least four rows and at most 8192
columns, the same persisted CUBIN now exports a second executable.
A CTA quantizes the input into shared memory and computes four rows,
retaining the exact reference warp reduction order and runtime expert IDs.
The fused route skips the global scratch preparation kernel. The routed
workspace remains caller-provided scratch, not a promised prepared output.

Admission compares both native variants with the existing two-launch
reference on two non-memoized valid calls. CUDA events measure both
variants, alternating their order. Fusion is selected only if it is at
least 10% faster on both samples than the native projection alone
(excluding the split preparation cost: deliberately conservative).
A losing or mismatching fused variant stays on the split path.
No full expert FFN or multi-layer fusion is claimed.

Logs: rax_native_fusion=selected|split|failed, exact_checks, wins,
split_projection_ms, fused_ms; rax_native_dispatch fused=yes|no
and preparation_launches=0|1. Set ROOTS_RAX_NATIVE_FUSION=0 to keep
the split native route. ROOTS_RAX_NATIVE_CACHE_DIR overrides the local
cache directory for isolation/benchmarking. The generated source hash
changes, so older projection-only CUBINs are not reused for this phase.

On your hardware validate the same routed fixture and completion verifier
with fusion enabled and disabled, then repeat after restart. Include varied
prompts, direct and indirect routes, duplicate IDs, invalid/missing IDs and
memo hits. Fused candidates may lose because they repeat quantization per
four rows; this is why the measured selector is necessary.


The CUDA CTest target rax-native-cache-restart runs the routed GPU fixture
twice in an isolated temporary directory, requires a compiled/persisted
binary on the first invocation and a disk hit with no recompilation on the
second, and checks that both invocations actually qualify and dispatch
native code. It also requires two successful fused comparisons, regardless
of which route wins. The test-only environment ROOTS_RAX_NATIVE_CACHE_TEST_WAIT=1
allows each discovery to wait up to 60 seconds for the worker so a small
fixture cannot terminate before asynchronous compilation finishes.
Never enable this wait in production inference.

## Dense/RCT default executable generation

The same asynchronous compiler and persistent cache now serve ordered dense RAX projections. Dense images reuse the reference ordered arithmetic, including Q6_K, and qualify twice without expert IDs. RCT's embedded RAX archive enables the cache by default as well. CUDA graph replay temporarily returns to ordinary evaluation when a new executable is ready; after qualification, existing graph warmup is reset so subsequent capture uses the admitted kernels. This is not dense fused activation or support for every scalar/FP32/digit route; those retain the existing static kernels. The dense restart fixture checks cold compile, exact qualification, real dispatch, and warm disk reuse for the five ordered formats.
