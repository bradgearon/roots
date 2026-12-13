# Roots Computational Tensor (RCT) — milestone 1

Experimental C++20 reference for a compressed executable, independently buildable
alongside native/docker-fabric (RFA-AOT1). RCT-AOT1 is a prototype generated
C++ plan, not a stable binary file ABI or a transformer compiler.

## Build and run (Windows PowerShell)

    cmake -S native/computational-tensor -B build/rct -A x64
    cmake --build build/rct --config Release
    ctest --test-dir build/rct -C Release --output-on-failure
    & build/rct/Release/rct-program.exe --info
    & build/rct/Release/rct-program.exe 2 1 -2 3 -4 5
    & build/rct/Release/rct-program.exe 8 1 -2 3 -4 5

Linux: omit -A x64, set -DCMAKE_BUILD_TYPE=Release, run build/rct/rct-program.
The executable contains packed weights and descriptors; it does not read the
source matrix at execution. The build invokes rct-pack, embeds the generated
header, and compiles a fixed matvec + ReLU path.
Set -DROOTS_RCT_MATRIX=/absolute/matrix.txt and -DROOTS_RCT_BITS=2..8 to compile
another matrix. Format: row count, column count, then row-major finite FP32 values.
Activations are exact signed int8 CLI values. This is a small-scale proof, not GGUF
import or a full model.

## Numerical contract

Independent K blocks of up to 256 weights use signed two's-complement bitplanes,
MSB first, least-significant bit of each uint64 word first. Each descriptor
specifies count, stored bit width, power-of-two exponent and word offset.
Partial final words are padded with zero. Weight quantization chooses a scale
that avoids clipping, rounds to nearest (ties away), and stores 2..8 planes.
A prefix p of b planes is an exact signed integer at exponent e+b-p, not a
separately rounded p-bit quantization. Refinements have a monotone worst-case
bound (actual errors need not improve monotonically).

CPU execution computes exact signed prefix dot products via AND + popcount
against packed int8 activations. Checked int64 alignment and accumulation give
an exact result relative to encoded operands. Unsupported exponent ranges,
alignment/accumulator overflow and invalid widths fail rather than silently
round. Output uses the same bitplane representation, widening to as many as
64 bits if needed; ReLU masks negative lanes directly. Prototype stores one
output scalar per block; this is not a compact activation layout.

For each block the weight-error bound relative to original finite binary32
weights is 2^e * (2^(b-p)-0.5) * sum(abs(x)). The row bound is the sum, rounded
upward after each addition, under normal IEEE binary64 arithmetic. ReLU does
not increase the absolute error. This is a local bound, not a guarantee of
network-level quality or identical tokens. No floating-point materialization
of the weight matrix is used during execution. No GPU benchmark is claimed.

## Roadmap / acceptance gates

1. Reference and native embedded executable: exact signed dot, partial tiles,
   negative weights, mixed block exponents, overflow rejection, bounded local
   error, and compiled executable tests.
2. Add a versioned little-endian binary container (checksums, aligned directory,
   page ranges, independent base and refinement planes); map/read on demand.
   Current in-memory C++ descriptor padding is not a serialized format.
3. Add compact block output and graph IR with shape, precision and error
   contracts; lower RCT opcodes into RFA-AOT1 rather than fork the scheduler.
4. CUDA INT/bitplane kernels and SM120 NVFP4 native layout as a distinct encoding;
   validate against reference, benchmark memory traffic and latency.
5. JIT specialization/cache keyed by format, layout, device, driver, shape and
   precision; cache only validated kernels. Add adaptive precision selection
   with explicit higher-precision fallback and DMA plane paging.
6. GGUF/Safetensors import, calibration and sensitive-weight exceptions;
   compile complete small model graphs, test perplexity/task quality and
   compare end-to-end tokens/s against stock llama.cpp at matched quality.
7. Vulkan/Android and distributed VRAM placement, using the same plan contract.

The reference supports prefix selection without reconstruction, not partial
physical residency yet: all stored planes are embedded in the executable.
The executable is a native program containing compressed constants, not a
general CPU/GPU instruction stream or a JIT implementation.
