#!/usr/bin/env python3
"""Build real-WAV spectral parity fixture for the native audio assembly.
Requires NumPy (already used by GGUF tooling). Reference is a bounded window,
not a full Whisper utterance; its log-mel max is over this window only.
"""
import argparse
import importlib.util
import struct
import sys
from pathlib import Path

import numpy as np


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--whisper-model", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--offset", type=float, default=2.0)
    p.add_argument("--frames", type=int, default=32)
    p.add_argument("--encoder-convs", action="store_true", help="include actual Whisper convolution weights and parity outputs")
    a = p.parse_args()
    if not (1 <= a.frames <= 64 and 0 <= a.offset):
        p.error("frames must be 1..64 and offset nonnegative")
    root = Path(__file__).resolve().parents[1]
    bench = load_module("audio_bench",root/"tests/audio-reference-bench.py")
    importer = load_module("audio_ranges",root/"native/memory-fabric/audio-model-ranges.py")
    import io
    import wave
    with wave.open(io.BytesIO(bench.asr_wav(a.reference.read_bytes())), "rb") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()),dtype="<i2").astype(np.float32)/32768
    sample = round(a.offset*16000)
    n = 400 + (a.frames-1)*160
    if sample+n > len(pcm):
        p.error("fixture window exceeds reference recording")
    pcm = pcm[sample:sample+n].copy()
    # Read only the filter range, not full model payload. This is the original
    # checkpoint layout [mel,bins], transposed to the native [bins,mel].
    manifest = importer.whisper(a.whisper_model)
    mel = manifest["tensors"][0]
    assert mel["name"] == "@mel_filters"
    mels, bins = mel["shape"]
    if bins != 201 or mels not in (80,128):
        p.error("expected Whisper 80/128 mel filterbank")
    with a.whisper_model.open("rb") as f:
        f.seek(mel["offset"])
        raw = f.read(mel["bytes"])
    filters = np.frombuffer(raw,dtype="<f4").reshape(mels,bins).T.copy()
    frames = np.stack([pcm[i*160:i*160+400] for i in range(a.frames)])
    hann = .5-.5*np.cos(2*np.pi*np.arange(400)/400)
    # Independent FFT reference, rather than reusing our dense DFT.
    power = np.abs(np.fft.rfft(frames.astype(np.float64)*hann,axis=1))**2
    logmel = np.log10(np.maximum(power @ filters.astype(np.float64),1e-10))
    logmel = (np.maximum(logmel,logmel.max()-8)+4)/4
    extra = []
    width = 0
    if a.encoder_convs:
        index = {t["name"]: t for t in manifest["tensors"]}
        width = manifest["hparams"]["n_audio_state"]
        if not (1 <= width <= 1280):
            p.error("unsupported encoder width")
        def weight(name, shape):
            t = index[name]
            if np.prod(t["shape"]) != np.prod(shape) or t["dtype"] not in ("F16","F32"):
                raise ValueError(f"unexpected weight descriptor: {t}")
            with a.whisper_model.open("rb") as f:
                f.seek(t["offset"])
                data = f.read(t["bytes"])
            return np.frombuffer(data, dtype="<f2" if t["dtype"]=="F16" else "<f4").astype(np.float32).reshape(shape)
        def layer(x, name, cin, stride):
            # Original legacy GGML order [kernel, input, output] (fastest first).
            # Transpose once for native time-major im2col [kernel*input,output].
            w = weight(name+".weight", (width,cin,3)).transpose(2,1,0).reshape(3*cin,width).copy()
            b = weight(name+".bias", (width,))
            padded = np.pad(x, ((1,1),(0,0)))
            patches = np.stack([padded[i:i+3].reshape(-1) for i in range(0,len(x),stride)])
            z = patches.astype(np.float64) @ w.astype(np.float64) + b
            y = (0.5*z*(1+np.tanh(np.sqrt(2/np.pi)*(z+0.044715*z**3)))).astype(np.float32)
            return w,b,y
        w1,b1,y1 = layer(logmel.astype(np.float32),"encoder.conv1",mels,1)
        w2,b2,y2 = layer(y1,"encoder.conv2",width,2)
        extra = [w1,b1,y1,w2,b2,y2]
        print(f"actual_encoder_weights=yes width={width} output_frames={len(y2)}")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.output.resolve() in (a.reference.resolve(),a.whisper_model.resolve()):
        p.error("output would overwrite source")
    with a.output.open("wb") as f:
        f.write(struct.pack("<8sIII",b"RFAUD2\0\0" if a.encoder_convs else b"RFAUD1\0\0",a.frames,mels,n))
        if a.encoder_convs:
            f.write(struct.pack("<I",width))
        for v in (pcm,filters,power,logmel,*extra):
            f.write(np.asarray(v,dtype="<f4",order="C").tobytes())
    print(f"native_audio_fixture={a.output} frames={a.frames} mels={mels} offset={a.offset}s samples={n}")
    print("reference=numpy_rfft checkpoint_mel_filters=yes normalization=window_global")


if __name__ == "__main__":
    main()
