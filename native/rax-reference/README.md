# RAX 2 — reference-native execution prototype

Isolated extension of the compressed tensor branch. Existing RCT/RAX/RCP,
the qualified Spark package, loader, GGUF and worker are unchanged. This
prototype is not a drop-in replacement for llama.cpp or a full decoder.

## Build and run

Windows (Visual Studio 2022, CUDA installed for the optional GPU test):

    cmake -S native/rax-reference -B build/rax-reference -G "Visual Studio 17 2022" -A x64 -DROOTS_RAX_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
    cmake --build build/rax-reference --config Release --parallel 4
    ctest --test-dir build/rax-reference -C Release -V
    python native/rax-reference/gguf-sample.py "R:\models\llm\google_gemma-4-26B-A4B-it-Q4_K_M.gguf" --exe build/rax-reference/Release/rax-reference-check.exe

CPU only: omit the CUDA flags (or explicitly set ROOTS_RAX_CUDA=OFF).
Linux: omit the Visual Studio generator and -A x64; set CMAKE_BUILD_TYPE=Release.

## What is implemented

* RNR2 exact fixed-width local dictionaries for 8/16/32/64-bit words:
  only observed values, canonical IDs, arbitrary bit widths, constant
  zero-bit stream, raw fallback after accounting for dictionary bytes.
  Preserves float payloads, including NaNs and signed zero. Explicit
  finite FP32 mantissa/exponent extraction. No decimal conversion.
* Sparse method bank: intern exact signed 64-bit constants, compile checked
  add/sub/mul/shift once, execute cached method to return another ID
  without numerical arithmetic. Commutative keys are canonical. Compiled
  instructions can use a dense method handle for a single result-table read.
  Unprepared methods and overflow fail; no unbounded automatic cache growth.
* Exact vectors: four or eight signed int8 values per reference; choose
  packed versus literal representation. Reuse dot products across output
  rows for the same activation group. CPU chooses LUT where small and
  amortizable; CUDA LUT generation uses DP4A with parallel row reduction.
  New input = new LUT. No dense weight array needed by reference path.
* RNR2 checked little-endian word-bank archive: bounds, widths, valid IDs,
  distinct dictionary values, tail padding and FNV checksum. Header plus
  checksum adds 36 bytes. FNV is not cryptographic authentication.
  Matrix geometry is held by the caller, not in this word-bank archive.
* Real GGUF Q4_K execution: keep nibble IDs and packed scales/minima;
  build shared activation*ID results, reduce each 32-weight group, apply
  exact half-scale and affine correction. Compare to scalar evaluation
  on the same raw bytes with signed int8 activations. Preserves existing
  quantized representation, not original unquantized weights.
  Q4_K kernel here is CPU only, not a GGML backend. Actual scale/minimum
  fields and packed patterns also pass exact RNR2 archive round-trip tests.
* Local survey: at most two 256 KiB samples per supported GGUF type; counts
  and entropy for actual numbers, exponents, mantissas, scale fields and
  packed patterns. RNR2 estimates are field-local; exponent/mantissa
  figures are not combined model compression claims. Q4_K fixture
  limited to 256 rows x 4096 columns. No weight/activation payload uploaded.

## Qualification

One CTest suite builds and runs both CPU and GPU checks. Includes all
16-bit patterns, exact 32-bit special values, 64-bit extremes, constant
dictionaries, non-power-of-two widths, raw fallback, archive corruption
and invalid IDs, method cache hits/misses, checked arithmetic boundaries,
odd vector tails, negative inputs, different input versions, and CPU/GPU
integer parity. The GPU timed comparison uses the same packed original
int8 values and a native DP4A dense kernel (not an optimized vendor GEMM).
Includes LUT construction and row reduction; excludes compilation,
allocations and transfers. CPU baseline is scalar integer dot.
Both report results, not a forced speed win.

Q4_K includes a known scale/minimum layout fixture and scalar comparison.
Survey real models locally after CTest. No decoder logits, token rate,
full-model compression or quality claim is made. A lookup table is not
a substitute for arbitrary LLM behavior: novel activation values still
need arithmetic and reference patterns must encode the original model
(or pass a quality gate for lossy changes).

## Next integration boundary

Lower reference descriptors into existing RCT/RAC1 matrix plans only after
a measured win. Preserve the qualified hybrid and original GGUF.
Add shape-bound archive descriptors, versioned activation/cache identities,
GPU Q4_K backend and comparison with stock CUDA kernels. Then test actual
Spark/Gemma model coverage, logits and answers, and use existing RootsMap/
RCP1 transport for authenticated reference pages. Variable-length entropy
coding, learned predictors, tensor cores, cross-matrix reuse, KV compression,
remote execution and model-level scheduling are not implemented by this
standalone milestone.
