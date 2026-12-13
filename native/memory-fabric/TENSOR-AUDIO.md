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


## Actual speech qualification and warm voice contract

The supplied Elusiaa WAV is a local fixture (24 kHz mono PCM16, 15.44 s,
SHA-256 0ab04a71049172c1b9f8e42408ba2ff9088761d430a7735b0b2b81783ee89b3c).
It is not checked into this repository. The expected transcript is the
Six Stars Elusiaa profile transcript; inspect STT output to confirm it matches.
The benchmark refuses a different waveform without an explicit transcript.

1. tests/prepare-audio-native-fixture.py creates an independent NumPy RFFT
   reference using a bounded window of the recording and actual Whisper
   checkpoint mel filters. It resamples on the host, and the native executables
   accept --fixture FILE to verify spectral power and log-mel on CPU and both
   CUDA routes. This qualifies frontend primitives on actual speech, not whole
   utterance normalization or a native decoder.
2. tests/audio-reference-bench.py exercises local whisper.cpp (/inference or
   an explicit compatible transcription URL) and qwentts.cpp (/v1/audio/voices
   and /v1/audio/speech). It registers a content-addressed voice exactly once
   if absent, then completes an unmeasured warmup, and sends repeat requests
   by voice ID only. First audio, total time, real-time factor, WER and output
   WAVs are written to a per-run report. Host input preparation (including
   ASR resampling) is outside the inference timer. These results are external
   reference-engine results, not Roots inference throughput.
3. scripts/Start-AudioReference.ps1 launches a dedicated local Qwen Base model
   server, waits for health, registers the voice, runs warm synthesis and
   writes ready.json with the process ID and voice ID. The process stays
   alive; the caller is responsible for its eventual shutdown. It is not a
   network access gate, so clients must wait for ready.json themselves.
   Existing server processes are never stopped by the startup script.
   A separate benchmark run finds the cached voice by content-addressed name.

For the future native Qwen session: distinguish persistent model allocations,
persistent speaker embedding/reference RVQ codes and per-utterance mutable
KV/cache state. Prepare the voice and complete representative codec/talker
warmup before publishing voice-ready. Reuse immutable conditioning on each
request; reset the request's decode cursor and KV state independently.
Invalidate prepared conditioning on reference/model/tokenizer changes or
residency revocation. Do not claim zero host conditioning traffic for the
reference server: its registry stores host latents and copies them into each
request; GPU-resident voice conditioning must be independently qualified.
