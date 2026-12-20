# Model-format discovery and Prism compatibility bridge

This branch adds an independent little-endian GGUF v2/v3 directory reader before the pinned llama.cpp loader. It accepts GGUF and RootsMap inputs and never treats unrecognized disk IDs as GGML enums. The directory, not a payload fingerprint, identifies architecture, mixed tensor types and quantization block geometry.

## Commands

Build the normal CUDA roots-rax-host target. The format commands exit before CUDA initialization.

```powershell
$hostExe = ".\build\rax-ordered\Release\roots-rax-host.exe"
$model = "R:\models\llm\Ternary-Bonsai-2-27B-PTQ1_0.gguf.rootsmap"
& $hostExe --check-model-formats
& $hostExe --inspect-model $model
& $hostExe --convert-prism $model "R:\models\llm\Ternary-Bonsai-2-27B-PTQ1_0-compat-Q2_0.gguf"
```

Inspection prints architecture, file type, type histogram, block geometry and three 16 KiB windows (beginning/middle/end) from one representative matrix per layer and per additional format. FNV-1a checksums are diagnostic only. No sampled checksum proves identity or full-file integrity. Normal host startup scans the directory but does not read the sampled payloads.

## Compatibility implementation

| disk type | format | block values | bytes |
|---|---|---:|---:|
| 142 | Prism PQ2_0 | 128 | 34 |
| 143 | Prism PTQ1_0 | 128 | 28 |
| 42 | pinned upstream Q2_0 | 64 | 18 |

The explicit compatibility conversion copies each scale's FP16 bits to two Q2_0 blocks. It transposes PTQ1_0's packed ternary digit planes, preserves every PQ2_0 code (including +2), and copies other supported tensors unchanged. It does not decode all weights into floats or re-quantize. It retains the entire original Hadamard metadata, including folded-weight names, explicit signs and inverse embedding configuration; the pinned engine already implements the transformation graph for the supported architectures. Tensor offsets, type IDs and general.file_type are updated. The converted artifact is separately named and validated before publication. The source and existing cache are left untouched.

The bridge does not add native PTQ1_0/PQ2_0 CUDA kernels, or claim bit-identical logits compared with Prism's different reduction schedules. It needs full-model conversion once, extra disk space, and end-to-end engine validation. Native Prism support and RAX acceleration of Q2_0 are separate work. Split GGUF and unsupported Hadamard variants are rejected rather than guessed. Unknown tensor types can be inspected but cannot be executed by the pinned backend.

References: PrismML-Eng/llama.cpp prism branch ggml-common.h blob a9f22ca9 and ggml-quants.c blob 62badbae; pinned ggml-org/llama.cpp 8642541b255bfb5dc39cd351a178be09013a55d6, ggml-common.h, ggml-quants.c, llama-model.cpp.
