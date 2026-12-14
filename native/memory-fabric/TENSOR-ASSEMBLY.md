# Typed tensor assembly v0.1
This extends the portable compute layer without modifying RFA1, the owner,
Docker parser, or inference engines. See COMPUTE-ISA.md for the shader audit.

- Up to 256 logical registers, each a dense contiguous rank 1–4 view into
  a Fabric object (ID, byte offset, byte extent, element type and shape).
- 8192 instructions and 2^28 element operations per program. F32 pointwise
  arithmetic, fill, copy, exp/log/rsqrt/relu, scale, sequential f32 sum;
  u32 bit-preserving copy. No strided, broadcast, quantized or matrix views yet.
- Exact in-place elementwise views allowed, partial output overlap rejected.
  Reduction output must be a distinct one-element f32 view. Validate all
  instructions and host binding extents/permissions before execution.
- Conservative fusion: an adjacent pointwise producer and same-destination
  in-place unary consumers form a pass. No algebraic reassociation, arbitrary
  DAG fusion or cross-pass scheduling. Host reference executes the fused
  chain per element, stores only the final value, and uses f32 rounding
  boundaries. Floating exception flags and NaN payload parity are not
  guaranteed; backend numerical tolerance will need explicit qualification.
- Local host bindings are only a test/reference implementation. No GPU
  dispatch, implicit host materialization or new network capability is added.
  Caller owns object lifetime, initialization, exclusivity and authorization.

Example (illustrative notation, not a text parser):
```
REG R0 F32 object=1 offset=0 shape=4
REG R1 F32 object=2 offset=0 shape=4
REG R2 F32 object=3 offset=0 shape=4
REG R3 F32 object=4 offset=0 shape=1
ADD R2 R0 R1
SCALE R2 R2 0.5
EXP R2 R2
SUM R3 R2
```
First three instructions plan as one pass, sum as a second. Next: implement
the same passes in the persistent CUDA owner and Vulkan compute provider,
using real device-resident object mappings and explicit completion; compare
with the reference across odd sizes, exceptional values and alias cases.
Only advertise native support after hardware qualification. Then extend
typed views for quantized blocks and matrices, and integrate the graph/RPC.

## Unified runtime baseline (milestone 1)

The public C++ facade is now native/roots-runtime. Existing tensor::program,
view, instruction, validation and compile() remain authoritative; the
historical v0.1 description above predates the current packed, matrix,
transformer and audio opcodes in tensor-assembly.h. The C++ enum is not a wire
ABI. RFA1 and its affine wire format remain unchanged.

Use ProgramBuilder to construct the same typed program, Compiler to validate
and obtain its pass plan, and the existing model-specific AOT inventory for
trusted PTX generation. Existing CUDA execution is accessed with the caller's
owner and executor; no secondary allocator or JIT cache is created. CPU
reference execution retains all existing binding validation. See
../roots-runtime/README.md for supported APIs and build commands.

Compression is currently a planning/qualification sidecar. RCP page images
and RCT bitplanes must not be represented as ordinary dense tensor views.
Future compressed assembly operands must carry explicit encoding, logical
shape, physical extent, range dependencies, precision and access contract,
and lower through existing validated RCT/RAX/RCP routes. Do not append an
opcode to the enum until its validator, access model, lowering, backend
capability and reference qualification are defined. Never silently expand
weights or dispatch an approximate operation under an exact policy.

### Local compressed assembly extension

compressed-assembly.h exposes the existing RCP PACK and page-range UNPACK
instructions and the RCT packed DOT instruction with an explicit MSB prefix.
The dot produces an exact signed dyadic coefficient/exponent relative to
the encoded inputs. The adapters call the existing RCP and RCT oracles;
they do not densify data, add a second arithmetic implementation or alter
tensor::op values. Access is local and synchronous; no remote wire opcode,
GPU dispatch, unified dependency scheduler, or implicit quantization is
introduced. These are the first typed compressed operands for future
owner-bound lowering and qualification.
