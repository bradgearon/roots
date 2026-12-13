# Audio tensor assembly: phase 1

The audio extension targets the existing tensor program, object/range bindings,
validation, dependency planner and CUDA executor. No independent inference
runtime is launched. The audio operations lower to existing typed instructions,
plus the new sine opcode (host, interpreted CUDA and compiled CUDA).
Existing opcode numbers remain unchanged.

## Implemented

- PCM framing from caller-padded resident ranges.
- Periodic-Hann dense real DFT and power spectrum.
- Mel projection, log10 floor, global dynamic-range clamp and Whisper normalization.
- Time-major 1D cross-correlation, explicit stride/dilation, optional bias.
- Uncropped transposed convolution, explicit stride/dilation and overlap addition.
- Affine layer norm and Qwen codec SnakeBeta.
- Dense selector/codebook projection and one-head cross-attention.
- Metadata-only source byte-range inventory for unquantized legacy Whisper GGML
  and Qwen safetensors (including BF16 descriptors, not BF16 execution).

All scratch ranges and immutable constants are supplied by the caller. Model
payload uploads and verification readback are separate from compute. The
CUDA qualification checks executor payload transfer counters, not PCIe traffic
or storage DMA. The dense DFT, patch extraction, transposed scatter, dense
codebook projection and broadcast GEMMs are correctness paths; they are not
optimized FFT, convolution, layer norm or sparse gather kernels. The sine
opcode uses CUDA approximate sine; qualify accuracy against actual model values.

## Whisper port contract

16 kHz, 400-sample periodic Hann, 160-sample hop, model-specific mel filters
(80/128). Mel output is time-major, and checkpoint filter layout is mel-major:
the importer must transpose it. Exact padding/history and encoder frame count
are caller responsibilities. Log-mel maximum is global over the supplied
window: do not normalize independent tiles. Tiling and explicit work/register
budgets are required for model-sized graphs. Still required: optimized FFT,
native convolution layout conversion, multi-head encoder/decoder orchestration,
token embedding, positional bias, sampling, token/timestamp decoding, native
DMA range binding and real-model parity.

## Qwen3-TTS 12 Hz port contract

Talker, sequential code predictor, 16 codebooks of 2048 entries, causal
codec decoder. Existing RMSNorm, RoPE, attention, SiLU and projection operations
can be reused; convolution, transposed convolution and SnakeBeta provide initial
codec building blocks. Still required: BF16 conversion/execution, integer gather,
grouped/causal convolution and transposed convolution crop, streaming state,
codec transformer and residual VQ aggregation, speaker conditioning, model
generation loop, native DMA range binding and real-model parity. Dense one-hot
selection is a qualification path only, not the production codebook route.

The source inventory is not an existing rootsmap format, and is not sufficient
to instantiate a model. It preserves raw tensor file offsets, dtype and shape
for later mapping to authorized resident allocations. It does not rearrange
or convert weights and never reads tensor payloads. Use an explicit Qwen model
or tokenizer checkpoint directory for each separate inventory.

## Qualification

Build roots-tensor-audio-check and optionally roots-tensor-audio-cuda-check
with ROOTS_MEMORY_FABRIC_CUDA_DRIVER=ON. CTest:
memory-fabric-tensor-audio, memory-fabric-tensor-audio-cuda, and
memory-fabric-audio-model-ranges (when Python is available).
Run audio-model-ranges.py --self-test independently if desired.

The C++ test exercises numeric fixtures, shape rejection, CPU reference,
CUDA interpreter and compiled routes and zero intermediate payload transfers.
The Python fixture checks source offsets and truncated input rejection.
These are primitive qualification targets, not end-to-end ASR/TTS qualification.

## Reference implementations

- https://github.com/ggml-org/whisper.cpp/blob/master/src/whisper.cpp
- https://github.com/ggml-org/whisper.cpp/blob/master/models/convert-pt-to-ggml.py
- https://github.com/QwenLM/Qwen3-TTS
- https://github.com/QwenLM/Qwen3-TTS/blob/main/qwen_tts/core/tokenizer_12hz/modeling_qwen3_tts_tokenizer_v2.py
