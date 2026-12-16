#!/usr/bin/env python3
"""Export a dense Llama-style GGUF FFN parity fixture with an independent
GGUF Python decoder and NumPy reference. No model inference is performed.
Use gguf-py from the pinned llama.cpp checkout, not Roots decoding code.
"""
import argparse
import pathlib
import struct
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

FORMATS = {2:(32,18),3:(32,20),6:(32,22),7:(32,24),8:(32,34),
           10:(256,84),11:(256,110),12:(256,144),13:(256,176),14:(256,210)}
MAX_ELEMENTS = 1 << 28

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=pathlib.Path)
    p.add_argument("output", type=pathlib.Path)
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--tokens", type=int, default=1)
    p.add_argument("--input-npy", type=pathlib.Path)
    p.add_argument("--epsilon", type=float, default=1e-5)
    a = p.parse_args()
    if not 1 <= a.tokens <= 128 or a.layer < 0 or not np.isfinite(a.epsilon) or a.epsilon <= 0:
        p.error("invalid layer, token count or epsilon")
    reader = GGUFReader(str(a.model))
    tensors = {t.name:t for t in reader.tensors}
    prefix = f"blk.{a.layer}."
    def weight(name):
        t = tensors[prefix+name+".weight"]
        typ = int(t.tensor_type)
        if typ not in FORMATS or len(t.shape) != 2:
            raise ValueError(f"{t.name}: unsupported matrix layout/type {typ}")
        k,n = map(int,t.shape)
        block,bs = FORMATS[typ]
        if k<=0 or n<=0 or k%block or k*n>MAX_ELEMENTS:
            raise ValueError(f"{t.name}: matrix extent")
        data = np.asarray(t.data).view(np.uint8).reshape(n,k//block*bs)
        return t,typ,k,n,data
    gate=weight("ffn_gate")
    up=weight("ffn_up")
    down=weight("ffn_down")
    h,f=gate[2:4]
    if up[2:4]!=(h,f) or down[2:4]!=(f,h):
        raise ValueError("incompatible FFN matrix shapes")
    if a.tokens*max(h,f)>MAX_ELEMENTS or a.tokens*h*f*3>1<<38:
        raise ValueError("work budget")
    norm=tensors[prefix+"ffn_norm.weight"]
    if int(norm.tensor_type) not in (0,1) or tuple(map(int,norm.shape))!=(h,):
        raise ValueError("expected dense F32/F16 norm weights")
    nw=np.asarray(norm.data,dtype=np.float32).reshape(h)
    x=(np.load(a.input_npy,allow_pickle=False).astype(np.float32) if a.input_npy
       else np.random.default_rng(123).normal(0,0.25,(a.tokens,h)).astype(np.float32))
    if x.shape!=(a.tokens,h) or not np.isfinite(x).all() or not np.isfinite(nw).all():
        raise ValueError("invalid activation or normalization weight")
    def dot(x,w):
        t,typ,k,n,data=w
        y=np.empty((x.shape[0],n),np.float32)
        # Bounded reference memory, actual packed rows decoded by gguf-py.
        for start in range(0,n,128):
            end=min(n,start+128)
            decoded=np.asarray(dequantize(data[start:end],t.tensor_type),dtype=np.float32).reshape(end-start,k)
            y[:,start:end]=x @ decoded.T
        return y
    z=(x/np.sqrt(np.mean(x*x,axis=1,keepdims=True,dtype=np.float32)+np.float32(a.epsilon)))*nw
    g=dot(z,gate)
    u=dot(z,up)
    # Stable sigmoid avoiding positive exponent overflow.
    sig=np.empty_like(g)
    pos=g>=0
    sig[pos]=1/(1+np.exp(-g[pos]))
    eg=np.exp(g[~pos]);sig[~pos]=eg/(1+eg)
    g=(g*sig)*u
    d=dot(g,down)
    out=x+d
    if not all(np.isfinite(v).all() for v in (z,g,u,d,out)):
        raise ValueError("nonfinite oracle")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.output.with_suffix(a.output.suffix+".tmp")
    try:
        with tmp.open("wb") as file:
            file.write(struct.pack("<8s6If",b"RFFN001\0",a.tokens,h,f,gate[1],up[1],down[1],a.epsilon))
            for v in (x,nw):
                file.write(np.asarray(v,dtype="<f4").tobytes())
            for w in (gate,up,down):
                file.write(w[4].tobytes())
            for v in (z,g,u,d,out):
                file.write(np.asarray(v,dtype="<f4").tobytes())
        tmp.replace(a.output)
    finally:
        if tmp.exists(): tmp.unlink()
    print(f"fixture={a.output} layer={a.layer} tokens={a.tokens} hidden={h} ffn={f} "
          f"formats={gate[1]},{up[1]},{down[1]} activation={'provided' if a.input_npy else 'synthetic'} "
          f"reference=gguf-py+numpy epsilon={a.epsilon}")

if __name__=="__main__":
    main()
