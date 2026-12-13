# Format-parameterized quantized tensor projection

Generic typed instructions: op::matmul_quantized and op::dequant_quantized.
The packed weight view's dtype is the parameter; the old Q4_K opcodes
remain strict compatibility aliases. F32 activations [M,K], packed
weights [N,K], F32 output [M,N]; M=1 is GEMV. K must be divisible by
the format's block length. storage_bytes() validates packed extents;
element_bytes() represents alignment for packed types.

| dtype | values/block | bytes/block |
|---|---:|---:|
| q2_k | 256 | 84 |
| q3_k | 256 | 110 |
| q4_k | 256 | 144 |
| q5_k | 256 | 176 |
| q6_k | 256 | 210 |
| q8_0 | 32 | 34 |

Layout follows GGML b11960. Exact format must come from tensor metadata;
Q4_K is not Q4_0 or IQ4. Unknown formats reject. Each CUDA module uses
a trusted format-specialized decoder within the resident dot-product
kernel. No expanded weights or host tensor transfers during execution.
Standalone Q4_K/Q6_K GEMV and benchmark remain unchanged; typed projections
use a separate 128-thread block kernel and require separate performance
qualification. No quantized Tensor Core implementation or new wire format.

Feed-forward chooses gate/up/down formats independently. Existing graph
hazards use packed byte extents. Existing work budget applies; no automatic
tiling. Rebuild tensor transformer CPU/CUDA, PTX, assembly, accelerated and
CUDA checks; run CTest regex memory-fabric-tensor-. Fixtures cover all six
formats, multiple blocks, signed values, high scale bits, mixed-format MLP,
M=1/M=2, and invalid extents. GPU tolerance allows different reduction order.
