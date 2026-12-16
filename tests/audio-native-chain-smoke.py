#!/usr/bin/env python3
"""Exercise RFAUD5 with a deterministic tiny GGML Whisper checkpoint.
No download, private audio, network or reference inference server.
"""
import argparse
import math
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

try:
    import numpy as np
except ImportError:
    print("audio chain smoke skipped: NumPy unavailable")
    sys.exit(77)


def checkpoint(path):
    rng = np.random.default_rng(42)
    width, heads, layers, vocab, mels, ctx = 8, 2, 2, 16, 80, 8
    with path.open("wb") as f:
        hp = (vocab,ctx,width,heads,layers,ctx,width,heads,layers,mels,0)
        f.write(struct.pack("<14i",0x67676D6C,*hp,mels,201))
        filters = rng.uniform(.0001,.01,(mels,201))
        f.write(np.asarray(filters,dtype="<f4").tobytes())
        f.write(struct.pack("<i",vocab))
        for i in range(vocab):
            token = str(i).encode()
            f.write(struct.pack("<i",len(token))+token)
        def tensor(name, shape, values=None):
            if values is None:
                values = rng.normal(0,.1,shape)
            data = np.asarray(values,dtype="<f4").reshape(shape)
            name = name.encode()
            f.write(struct.pack("<3i",len(shape),len(name),0))
            f.write(struct.pack("<"+"i"*len(shape),*reversed(shape)))
            f.write(name)
            f.write(data.tobytes())
        def norm(prefix):
            tensor(prefix+".weight",(width,),np.ones(width))
            tensor(prefix+".bias",(width,),np.zeros(width))
        def linear(prefix,out_channels=width,in_channels=width,bias=True):
            tensor(prefix+".weight",(out_channels,in_channels))
            if bias:
                tensor(prefix+".bias",(out_channels,))
        def attn(prefix):
            linear(prefix+".query")
            linear(prefix+".key",bias=False)
            linear(prefix+".value")
            linear(prefix+".out")
        def block(prefix,decoder):
            norm(prefix+".attn_ln");attn(prefix+".attn")
            if decoder:
                norm(prefix+".cross_attn_ln");attn(prefix+".cross_attn")
            norm(prefix+".mlp_ln")
            linear(prefix+".mlp.0",4*width,width)
            linear(prefix+".mlp.2",width,4*width)
        tensor("encoder.positional_embedding",(ctx,width))
        tensor("encoder.conv1.weight",(width,mels,3));tensor("encoder.conv1.bias",(width,))
        tensor("encoder.conv2.weight",(width,width,3));tensor("encoder.conv2.bias",(width,))
        for i in range(layers):
            block(f"encoder.blocks.{i}",False)
        norm("encoder.ln_post")
        tensor("decoder.positional_embedding",(ctx,width))
        tensor("decoder.token_embedding.weight",(vocab,width))
        for i in range(layers):
            block(f"decoder.blocks.{i}",True)
        norm("decoder.ln")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe",required=True,type=Path)
    a=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="roots-audio-chain-") as folder:
        folder=Path(folder)
        model=folder/"tiny.bin"; audio=folder/"tiny.wav"; fixture=folder/"chain.bin"
        checkpoint(model)
        pcm=(np.sin(2*np.pi*440*np.arange(2400)/16000)*12000).astype("<i2")
        with wave.open(str(audio),"wb") as w:
            w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(pcm.tobytes())
        for flags,markers in [
            (["--decoder-step","--token-id","1"], ["whisper_decoder_raw_logits_validated=yes layers=2 vocab=16 input_token=1"]),
            (["--decoder-prompt","1,2,3"], ["whisper_causal_prefill_validated=yes prompt_rows=3",
                                          "whisper_decoder_raw_logits_validated=yes layers=2 vocab=16 input_token=1"]),
            (["--decoder-prompt","1,2,3","--decode-steps","2","--full-context"],
             ["whisper_causal_prefill_validated=yes prompt_rows=3",
              "whisper_resident_decode_validated=yes steps=2 encoder_runs=1 cross_kv_reused=yes self_kv_appended=yes",
              "dynamic_decode_programs=1 replay_steps=2"]),
            (["--decoder-prompt","1,2,3","--decode-steps","2","--text-only","--eot","12","--suppress","2"],
             ["whisper_token_suppression_validated=yes eot=12","dynamic_decode_programs=1 replay_steps=2"]),
        ]:
            subprocess.run([sys.executable,str(root/"tests/prepare-audio-native-fixture.py"),
                            "--reference",str(audio),"--whisper-model",str(model),"--offset","0","--frames","8",
                            "--encoder-blocks","2",*flags,"--output",str(fixture)],check=True)
            gpu_flags = ["--gpu-only","--graph"] if "cuda" in a.exe.name.lower() and "--decode-steps" in flags else []
            if gpu_flags and "--text-only" in flags:
                gpu_flags.extend(["--checkpoint",str(model),"--generate","4"])
                markers = [*markers,"whisper_generation_complete=yes"]
            result=subprocess.run([str(a.exe.resolve()),"--fixture",str(fixture),"--repeat","2",*gpu_flags],
                                  stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            print(result.stdout,end="")
            if result.returncode:
                return result.returncode
            for marker in ["whisper_encoder_chain_validated=yes blocks=2 final_norm=1",*markers]:
                if marker not in result.stdout:
                    raise RuntimeError("missing qualification marker: "+marker)
    print("native_audio_chain_smoke_validated=yes")
    return 0


if __name__=="__main__":
    sys.exit(main())
