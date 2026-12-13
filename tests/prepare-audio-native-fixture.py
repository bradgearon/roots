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
    p.add_argument("--encoder-block", action="store_true", help="include encoder block zero and positional embeddings; implies --encoder-convs")
    p.add_argument("--encoder-blocks", type=int, default=0, help="qualify consecutive encoder blocks starting at zero, 1..32")
    p.add_argument("--decoder-step", action="store_true", help="append all decoder blocks for one initial token and tied vocabulary logits; requires complete encoder")
    p.add_argument("--token-id", type=int, default=50258, help="initial decoder token ID")
    p.add_argument("--decoder-prompt", help="comma-separated decoder token IDs (1..32); implies decoder-step")
    p.add_argument("--decode-steps", type=int, default=0, help="additional greedy tokens after prompt (0..8)")
    p.add_argument("--full-context", action="store_true", help="centered fixed-context mel input; zero-pad or crop the recording to checkpoint duration")
    p.add_argument("--text-only", action="store_true", help="suppress non-text special tokens except EOT")
    p.add_argument("--eot", type=int, default=50257, help="end-of-transcript token")
    p.add_argument("--suppress", default="", help="additional comma-separated token IDs to suppress")
    a = p.parse_args()
    if (a.text_only or a.suppress) and not a.decoder_prompt:
        p.error("token policy requires --decoder-prompt")
    try:
        suppress = [int(t.strip()) for t in a.suppress.split(",")] if a.suppress else []
    except ValueError:
        p.error("suppression list must contain integers")
    policy = bool(a.text_only or suppress)
    if not 0 <= a.decode_steps <= 8 or (a.decode_steps and not a.decoder_prompt):
        p.error("decode-steps must be 0..8 and requires --decoder-prompt")
    if a.decoder_prompt:
        a.decoder_step = True
        try:
            prompt = [int(t.strip()) for t in a.decoder_prompt.split(",")]
        except ValueError:
            p.error("decoder prompt must contain integer token IDs")
        if not 1 <= len(prompt) <= 32:
            p.error("decoder prompt length must be 1..32")
    else:
        prompt = [a.token_id]
    if not 0 <= a.encoder_blocks <= 32:
        p.error("encoder-blocks must be 1..32 (or 0 to disable)")
    if a.decoder_step and not a.encoder_blocks:
        p.error("--decoder-step requires --encoder-blocks equal to model depth")
    if a.encoder_blocks:
        a.encoder_block = True
    if a.encoder_block:
        a.encoder_convs = True
    if not (1 <= a.frames <= 3000 and 0 <= a.offset):
        p.error("frames must be 1..3000 and offset nonnegative")
    root = Path(__file__).resolve().parents[1]
    bench = load_module("audio_bench",root/"tests/audio-reference-bench.py")
    importer = load_module("audio_ranges",root/"native/memory-fabric/audio-model-ranges.py")
    import io
    import wave
    with wave.open(io.BytesIO(bench.asr_wav(a.reference.read_bytes())), "rb") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()),dtype="<i2").astype(np.float32)/32768
    # Metadata only; checkpoint weights are read as needed below.
    manifest = importer.whisper(a.whisper_model)
    sample = round(a.offset*16000)
    if sample >= len(pcm):
        p.error("offset exceeds reference recording")
    if a.full_context:
        a.frames = 2*manifest["hparams"]["n_audio_ctx"]
        if not 1 <= a.frames <= 3000:
            p.error("unsupported full-context frame count")
        length = a.frames*160
        clip = pcm[sample:sample+length]
        input_samples = len(clip)
        clip = np.pad(clip,(0,length-len(clip)))
        pcm = np.pad(clip,(200,200),mode="reflect")[:400+(a.frames-1)*160].copy()
        print(f"full_context=yes frames={a.frames} input_samples={input_samples} context_seconds={length/16000}")
    else:
        n = 400 + (a.frames-1)*160
        if sample+n > len(pcm):
            p.error("fixture window exceeds reference recording")
        pcm = pcm[sample:sample+n].copy()
    n = len(pcm)
    # Original checkpoint layout [mel,bins], transposed to native [bins,mel].
    # Use BLAS FP32 for long dense references to avoid repeated FP64 weight expansion.
    acc_dtype = np.float32 if a.frames>512 else np.float64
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
            z = patches.astype(acc_dtype) @ w.astype(acc_dtype) + b
            y = (0.5*z*(1+np.tanh(np.sqrt(2/np.pi)*(z+0.044715*z**3)))).astype(np.float32)
            return w,b,y
        w1,b1,y1 = layer(logmel.astype(np.float32),"encoder.conv1",mels,1)
        w2,b2,y2 = layer(y1,"encoder.conv2",width,2)
        extra = [w1,b1,y1,w2,b2,y2]
        print(f"actual_encoder_weights=yes width={width} output_frames={len(y2)}")
        if a.encoder_block:
            heads = manifest["hparams"]["n_audio_head"]
            if width % heads:
                p.error("encoder head geometry")
            rows = len(y2)
            hidden = width * 4
            positions = weight("encoder.positional_embedding", (manifest["hparams"]["n_audio_ctx"],width))[:rows].copy()
            count = a.encoder_blocks or 1
            if count > manifest["hparams"]["n_audio_layer"]:
                p.error("requested blocks exceed checkpoint depth")
            final_norm = bool(a.encoder_blocks and count == manifest["hparams"]["n_audio_layer"])
            if a.decoder_step and not final_norm:
                p.error("decoder step requires complete encoder and final norm")
            prefix = ""
            def w(name, shape):
                value = weight(prefix+name, shape)
                extra.append(value)
                return value
            def norm(x, name):
                g = w(name+".weight", (width,))
                b = w(name+".bias", (width,))
                z = x.astype(np.float64)
                z -= z.mean(axis=-1,keepdims=True)
                return (z/np.sqrt((z*z).mean(axis=-1,keepdims=True)+1e-5)*g+b).astype(np.float32)
            def linear(x, name, nout, bias=True):
                matrix = w(name+".weight", (nout,x.shape[1]))
                b = w(name+".bias", (nout,)) if bias else 0
                return (x.astype(acc_dtype) @ matrix.astype(acc_dtype).T+b).astype(np.float32)
            def gelu(z):
                z = z.astype(np.float64)
                return (0.5*z*(1+np.tanh(np.sqrt(2/np.pi)*(z+0.044715*z**3)))).astype(np.float32)
            extra.append(positions)
            x = y2 + positions
            for block in range(count):
                prefix = f"encoder.blocks.{block}."
                z = norm(x,"attn_ln")
                q = linear(z,"attn.query",width)
                k = linear(z,"attn.key",width,False)
                v = linear(z,"attn.value",width)
                dh = width//heads
                qh,kh,vh = [p.reshape(rows,heads,dh).transpose(1,0,2).astype(acc_dtype) for p in (q,k,v)]
                scores = (qh @ kh.transpose(0,2,1))/np.sqrt(dh)
                scores -= scores.max(axis=-1,keepdims=True)
                scores = np.exp(scores)
                scores /= scores.sum(axis=-1,keepdims=True)
                attended = (scores @ vh).transpose(1,0,2).reshape(rows,width).astype(np.float32)
                x = x + linear(attended,"attn.out",width)
                z = norm(x,"mlp_ln")
                z = gelu(linear(z,"mlp.0",hidden))
                x = x + linear(z,"mlp.2",width)
                extra.append(x)
                print(f"actual_encoder_block={block} heads={heads} head_width={dh} mlp_width={hidden} attention=unmasked_window")
            if final_norm:
                prefix = "encoder."
                x = norm(x,"ln_post")
                extra.append(x)
                print("encoder_final_norm_reference=yes")
            if a.decoder_step:
                hp = manifest["hparams"]
                decoder_layers, decoder_heads, vocab = hp["n_text_layer"],hp["n_text_head"],hp["n_vocab"]
                if hp["n_text_state"] != width or width % decoder_heads or not all(0 <= t < vocab for t in prompt) or len(prompt)+a.decode_steps>hp["n_text_ctx"]:
                    p.error("unsupported decoder dimensions or token")
                if not 1 <= decoder_layers <= 32 or not 1 <= decoder_heads <= 32:
                    p.error("unsupported decoder layers or heads")
                encoded = x
                if policy:
                    if not 0 <= a.eot < vocab or any(not 0 <= t < vocab or t == a.eot for t in suppress):
                        p.error("invalid EOT or suppression token")
                    mask = np.zeros((1,vocab),dtype=np.float32)
                    if a.text_only:
                        mask[:,a.eot+1:] = -1e9
                    mask[:,suppress] = -1e9
                else:
                    mask = 0
                # Store each decoder weight once. Later reference steps deliberately
                # recompute the entire causal prefix, independent of native KV reuse.
                decoder_weights = {}
                def w(name, shape):
                    key = prefix+name
                    if key not in decoder_weights:
                        decoder_weights[key] = weight(key,shape)
                        extra.append(decoder_weights[key])
                    return decoder_weights[key]
                token_table = weight("decoder.token_embedding.weight",(vocab,width))
                all_positions = weight("decoder.positional_embedding",(hp["n_text_ctx"],width))[:len(prompt)+a.decode_steps].copy()
                position = all_positions[:len(prompt)]
                token = token_table[prompt].copy()
                extra.extend((token,position))
                x = token + position
                def attention(q,k,v,causal=False):
                    dim = width//decoder_heads
                    qh,kh,vh = [p.reshape(len(p),decoder_heads,dim).transpose(1,0,2).astype(acc_dtype) for p in (q,k,v)]
                    score = (qh @ kh.transpose(0,2,1))/np.sqrt(dim)
                    if causal:
                        score = np.where(np.arange(len(k))[None,None,:] <= np.arange(len(q))[None,:,None],score,-np.inf)
                    score -= score.max(axis=-1,keepdims=True)
                    prob = np.exp(score)
                    prob /= prob.sum(axis=-1,keepdims=True)
                    return (prob @ vh).transpose(1,0,2).reshape(len(q),width).astype(np.float32)
                def evaluate_decoder(ids, capture):
                    nonlocal prefix
                    x = token_table[ids] + all_positions[:len(ids)]
                    for block in range(decoder_layers):
                        prefix = f"decoder.blocks.{block}."
                        z = norm(x,"attn_ln")
                        q = linear(z,"attn.query",width)
                        k = linear(z,"attn.key",width,False)
                        v = linear(z,"attn.value",width)
                        x = x + linear(attention(q,k,v,True),"attn.out",width)
                        z = norm(x,"cross_attn_ln")
                        q = linear(z,"cross_attn.query",width)
                        k = linear(encoded,"cross_attn.key",width,False)
                        v = linear(encoded,"cross_attn.value",width)
                        x = x + linear(attention(q,k,v),"cross_attn.out",width)
                        z = norm(x,"mlp_ln")
                        z = gelu(linear(z,"mlp.0",hidden))
                        x = x + linear(z,"mlp.2",width)
                        if capture:
                            extra.append(x)
                            print(f"actual_decoder_block={block} prompt={ids}")
                    prefix = "decoder."
                    x = norm(x,"ln")
                    logits = (x[-1:].astype(acc_dtype) @ token_table.astype(acc_dtype).T).astype(np.float32)
                    return x,(logits+mask).astype(np.float32) if policy else logits
                x,logits = evaluate_decoder(prompt,True)
                extra.extend((x,token_table,logits))
                if policy:
                    extra.append(mask)
                    print(f"decoder_text_policy=yes eot={a.eot} suppressed={int(np.count_nonzero(mask))}")
                print(f"decoder_raw_logit_reference=yes vocab={vocab} argmax={int(logits.argmax())}")
                ids = list(prompt)
                for step in range(a.decode_steps):
                    ids.append(int(logits.argmax()))
                    x,logits = evaluate_decoder(ids,False)
                    extra.extend((all_positions[len(ids)-1:len(ids)],logits))
                    print(f"decoder_incremental_reference step={step+1} input_token={ids[-1]} raw_argmax={int(logits.argmax())}")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.output.resolve() in (a.reference.resolve(),a.whisper_model.resolve()):
        p.error("output would overwrite source")
    with a.output.open("wb") as f:
        f.write(struct.pack("<8sIII",b"RFAUD8\0\0" if policy else b"RFAUD7\0\0" if a.decode_steps else b"RFAUD6\0\0" if a.decoder_prompt else b"RFAUD5\0\0" if a.decoder_step else b"RFAUD4\0\0" if a.encoder_blocks else (b"RFAUD3\0\0" if a.encoder_block else (b"RFAUD2\0\0" if a.encoder_convs else b"RFAUD1\0\0")),a.frames,mels,n))
        if a.encoder_convs:
            f.write(struct.pack("<I",width))
        if a.encoder_block:
            f.write(struct.pack("<I",heads))
        if a.encoder_blocks:
            f.write(struct.pack("<II",count,int(final_norm)))
        if a.decoder_step:
            f.write(struct.pack("<IIII",decoder_layers,decoder_heads,vocab,prompt[0]))
        if a.decoder_prompt:
            f.write(struct.pack("<I",len(prompt)))
            f.write(struct.pack("<"+"I"*len(prompt),*prompt))
        if a.decode_steps or policy:
            f.write(struct.pack("<I",a.decode_steps))
        if policy:
            f.write(struct.pack("<I",a.eot))
        for v in (pcm,filters,power,logmel,*extra):
            f.write(np.asarray(v,dtype="<f4",order="C").tobytes())
    print(f"native_audio_fixture={a.output} frames={a.frames} mels={mels} offset={a.offset}s samples={n}")
    print("reference=numpy_rfft checkpoint_mel_filters=yes normalization=window_global")


if __name__ == "__main__":
    main()
