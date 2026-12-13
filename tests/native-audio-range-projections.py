#!/usr/bin/env python3
"""Qualify actual original Whisper FP16 and Qwen packed projection matrices.
Only the independent input/output oracle is written; the worker loads the
original checkpoint range into resident VRAM via the bounded staged DMA path.
"""
import argparse
import importlib.util
import subprocess
import tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ranges", ROOT / "native/memory-fabric/audio-model-ranges.py")
ranges = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ranges)

def qualify(exe, model, entry, work):
    rows, cols = entry["shape"]
    fmt = entry["dtype"]
    with model.open("rb") as f:
        f.seek(entry["offset"])
        raw = f.read(entry["bytes"])
    if len(raw) != entry["bytes"]:
        raise ValueError("truncated checkpoint projection")
    if fmt == "Q8_0":
        blocks = np.frombuffer(raw, dtype=np.dtype([("scale","<f2"),("q","i1",(32,))]))
        w = (blocks["scale"].astype(np.float32)[:,None] * blocks["q"].astype(np.float32)).reshape(rows,cols)
    elif fmt in ("F16","F32"):
        w = np.frombuffer(raw,dtype="<f2" if fmt=="F16" else "<f4").astype(np.float32).reshape(rows,cols)
    else:
        raise ValueError("unsupported projection format")
    x = (np.sin(np.arange(cols)*0.031)*0.125).astype("<f4")
    y = (w.astype(np.float64) @ x.astype(np.float64)).astype("<f4")
    oracle = work / "oracle.bin"
    oracle.write_bytes(x.tobytes()+y.tobytes())
    print(f"native_checkpoint_tensor={entry['name']} format={fmt}",flush=True)
    subprocess.run([str(exe),str(model),str(entry["offset"]),str(rows),str(cols),fmt,str(oracle),"4"],check=True)

def eligible(t):
    return (len(t["shape"]) == 2 and t["dtype"] in ("F16","Q8_0","F32")
            and 0 < t["bytes"] <= 128*1024*1024 and max(t["shape"]) <= 65536
            and (t["dtype"]!="Q8_0" or t["shape"][1]%32==0))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe",required=True,type=Path)
    p.add_argument("--whisper",required=True,type=Path)
    p.add_argument("--talker",required=True,type=Path)
    p.add_argument("--codec",required=True,type=Path)
    a=p.parse_args()
    with tempfile.TemporaryDirectory(prefix="roots-audio-projection-") as folder:
        work=Path(folder)
        whisper=ranges.whisper(a.whisper)["tensors"]
        selected=[t for t in whisper if t["name"] in ("encoder.blocks.0.attn.query.weight","decoder.blocks.0.cross_attn.key.weight") and t["dtype"]=="F16" and eligible(t)]
        if len(selected)!=2:
            raise RuntimeError("expected original FP16 Whisper projection matrices")
        for t in selected:
            qualify(a.exe,a.whisper,t,work)
        print("whisper_fp16_checkpoint_projection_validated=yes count=2",flush=True)
        talker=ranges.qwen(a.talker)["tensors"]
        names=("talker.blk.0.attn_q.weight","talker.blk.0.attn_k.weight","talker.blk.0.attn_v.weight",
               "talker.blk.0.ffn_gate.weight","talker.blk.0.ffn_up.weight","talker.blk.0.ffn_down.weight",
               "talker.codec_head.weight","code_pred.blk.0.attn_q.weight","code_pred.lm_head.0.weight")
        index={t["name"]:t for t in talker}
        for name in names:
            t=index.get(name)
            if t is None or not eligible(t):
                raise RuntimeError("missing supported Qwen projection: "+name)
            qualify(a.exe,a.talker,t,work)
        print(f"qwen_talker_code_predictor_projections_validated=yes count={len(names)}",flush=True)
        codec=[t for t in ranges.qwen(a.codec)["tensors"] if eligible(t) and t["dtype"]=="Q8_0"]
        if not codec:
            raise RuntimeError("no supported packed codec projection")
        # Qualify one original codec matrix; does not execute full waveform decoding.
        qualify(a.exe,a.codec,codec[0],work)
        print("qwen_codec_projection_validated=yes count=1",flush=True)

if __name__=="__main__":
    main()
