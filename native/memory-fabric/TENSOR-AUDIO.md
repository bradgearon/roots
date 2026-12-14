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


## Persistent Whisper decode and full-context qualification

`prepare-audio-native-fixture.py --decoder-prompt ... --decode-steps 1..8`
generates RFAUD7 with prefill outputs and independent full-prefix NumPy
recomputation of each raw greedy next-token distribution. Native execution
runs prefill once per request, then separate resident phases for each
additional token. The phases reuse decoder weights, append each layer's
self-attention K/V and retain cross-attention K/V from prefill. A native
token gather consumes the previous GPU argmax; no tensor payload leaves
the executor between phases. The bounded decode uses fixed-position
programs, not an unbounded reusable dynamic-position session.

`--full-context --offset 0` creates a centered, fixed checkpoint-duration
window with zero padding or cropping (3000 mel frames / 1500 encoder
positions for Large v3 Turbo). `window_pack` removes per-frame copy
instructions in long framing and contiguous convolution patches.
The explicit maximum program-work ceiling is 2^41, while default and
per-launch work budgets remain unchanged. Full-context F32 qualification
requires substantial GPU and host RAM and is not the optimized FP16 or DMA
loading route.

`roots-tensor-audio-cuda-check --fixture FILE --repeat 3 --graph --gpu-only`
skips the scalar CPU executor and checks the designated independent
fixture outputs for both routes on the first and final repetitions.
It still transfers input weights at setup and downloads selected
qualification outputs after execution. Use normal CPU/CUDA parity on
the small regression fixtures. Graph tickets and allocations are reused
within the benchmark; all stages are rebuilt on a new process.

`tests/decode-whisper-native-tokens.py --model MODEL --log LOG` renders
validated raw greedy token IDs using the checkpoint vocabulary, truncating
display at EOT. This is not a full transcription policy: runtime early
termination, timestamp/suppression rules, long-audio segmentation, and a
reusable dynamic-position decoder are still pending. No external inference
server is needed.


## Standard Qwen server with selectable inference backend (Windows)

Use the Qwen project's existing `tts-server.exe`, not a Roots-owned HTTP
listener. The Windows integration is in
[bradgearon/qwentts.cpp feature/roots-native-backend](https://github.com/bradgearon/qwentts.cpp/tree/feature/roots-native-backend),
initial integration commit `578fa1c7ae41e3780af2e1040d66564ca9eb1125`.
It is based on the newer upstream server interface with language and subtalker
sampling fields, not the older immutable Six Stars `pinned-a8a7716` tag.
Use a separate checkout/build; do not replace the existing installed engine
until qualification succeeds.

- `tts-server --backend ggml ...` (or omit the selector) runs normal GGML inference.
- `tts-server --backend roots ... -- <controller arguments>` selects the
  compiled Roots inference workers before any standard model context is
  created. The Qwen server owns HTTP routes, parsing and audio framing;
  RQA1 is a private worker channel, not an HTTP proxy.
- Roots mode binds only to 127.0.0.1, rejects Origin headers and unrecognized
  Host/model values, and exposes only its preconfigured private voice.
  Dynamic voice registration is unsupported in that mode.
- The legacy `roots-rct-audio-server` remains a comparison harness only.

Build the fork's normal `tts-server` target, then from the Roots repo:

~~~powershell
$env:ROOTS_AUDIO_GROUP_Q8 = "1"
$env:ROOTS_AUDIO_FUSE_SWIGLU = "1"
$env:ROOTS_AUDIO_FRAME_GRAPH = "1"

& $ttsServer --backend roots --roots-python (Get-Command python).Source `
    --roots-controller (Join-Path $PWD "tests/qwen-native-session.py") `
    --alias roots-qwen --port 8086 -- `
    --build build/memory-fabric-native/Release `
    --model "$models\tts\qwen-talker-0.6b-base-Q8_0.gguf" `
    --codec "$models\tts\qwen-tokenizer-12hz-Q8_0.gguf" `
    --reference "U:\roots-vulkan\elusiaa_clone.wav" --work build/tts-native `
    --storage-threads 8 --map-read-mib 128 --map-queue-depth 8 `
    --map-io-chunk-kib 8192 --frames 32 `
    --stripe-dir "R:\roots-audio-cache" --stripe-dir "U:\roots-audio-cache" `
    --native-predictor --stream-first-frames 1 --stream-chunk-frames 8
~~~

The three optimization flags are opt-in. Verify that the predictor actually
executed the full graph with `qwen_frame_graph_complete=yes` in
`build/tts-native/code_pred.log`, and inspect
`qwen_graph_compiled` fusion counters and `qwen_projection_grouping`.
PCM parity by itself cannot establish which route was active. RAX Q8 shared
activation remains a separate qualified projection path; the residency and
cross-device planners are not yet wired into live Qwen migration.

The GPU-free HTTP contract test uses a deterministic RQA1 fixture:

~~~powershell
python tests/rct-audio-host-check.py --upstream --exe $ttsServer
~~~

Then run the existing real model `rct-audio-http-bench.py` against port 8086.
Compare first PCM, total stream time, buffered time and cross-build PCM parity
with frame graph disabled and enabled in separate fresh server processes.

### Lightweight transport build and comparison

Configure a separate build with `-DQWEN_ROOTS_TRANSPORT_ONLY=ON` in qwentts.cpp commit `8303b85a6f2a89e4d6459540b50f9952e2c2fbb4`. It omits all GGML and CUDA targets. Use `tests/compare-tts-servers.py` to compare the installed Six Stars executable and transport-only server sequentially. Raw voice and generated audio stay local. The comparison workflow uses the existing GRASSHOPPAH worker and refuses to interrupt active speech services.

The current Speech Axon resolves local speech needs and reserves Astro capacity before streaming provider responses. Its TTS provider expects loopback port 8101. A future Lotus adapter can replace the local provider transport with authenticated typed speech invocations and bounded streaming buffers; DMA remains an endpoint-local allocation/transfer mechanism, not an internet protocol.
