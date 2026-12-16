#!/usr/bin/env python3
"""Original Qwen DAC weights, independent NumPy waveform reference.
Starts from synthetic DAC-input latent rows, not text or codec tokens.
Convolution kernels follow qwentts.cpp's FP16 rounding; transposed
convolutions preserve source values. All causal padding and right trim
are included. Output is raw mono 24 kHz PCM float.
"""
import argparse
import importlib.util
import struct
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("ranges",ROOT/"native/memory-fabric/audio-model-ranges.py")
ranges=importlib.util.module_from_spec(spec);spec.loader.exec_module(ranges)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--rows",type=int,default=1)
    p.add_argument("--upsample",action="store_true",help="include both ConvNeXt upsample blocks before DAC")
    a=p.parse_args()
    if not 1<=a.rows<=32: p.error("qualification rows must be 1..32")
    if a.output.resolve()==a.model.resolve(): p.error("output aliases checkpoint")
    index={t["name"]:t for t in ranges.qwen(a.model)["tensors"]}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.model.open("rb") as source,a.output.open("wb") as out:
        out.write(struct.pack("<8sI",b"RFQDAC2\0" if a.upsample else b"RFQDAC1\0",a.rows))
        def emit(v): out.write(np.asarray(v,dtype="<f4").tobytes())
        def weight(name,shape,conv=False):
            t=index[name]
            if np.prod(t["shape"])!=np.prod(shape): raise ValueError("DAC geometry "+name)
            source.seek(t["offset"]); raw=source.read(t["bytes"])
            if len(raw)!=t["bytes"]: raise ValueError("truncated DAC tensor "+name)
            if t["dtype"]=="Q8_0":
                blocks=np.frombuffer(raw,dtype=np.dtype([("s","<f2"),("q","i1",(32,))]))
                w=(blocks["s"].astype(np.float32)[:,None]*blocks["q"].astype(np.float32)).reshape(-1)
            elif t["dtype"]=="BF16":
                w=(np.frombuffer(raw,dtype="<u2").astype("<u4")<<16).view("<f4")
            elif t["dtype"] in ("F16","F32"):
                w=np.frombuffer(raw,dtype="<f2" if t["dtype"]=="F16" else "<f4").astype(np.float32)
            else: raise ValueError("unsupported DAC weight "+name+" "+t["dtype"])
            if conv: w=w.astype(np.float16).astype(np.float32)
            return w.reshape(shape)
        def conv(x,name,oc,k,dilation=1):
            ic=x.shape[1];w=weight(name+".weight",(oc,ic,k),True)
            b=weight(name+".bias",(oc,))
            emit(w.transpose(2,0,1));emit(b)
            pad=np.pad(x,((dilation*(k-1),0),(0,0)))
            y=np.zeros((len(x),oc),dtype=np.float32)
            for j in range(k):
                y+=pad[j*dilation:j*dilation+len(x)]@w[:,:,j].T
            return y+b
        def snake(x,name):
            c=x.shape[1]
            alpha=weight(name+".alpha",(c,));beta=weight(name+".beta",(c,))
            emit(alpha);emit(beta)
            return (x+np.sin(x*np.exp(alpha))**2/(np.exp(beta)+1e-9)).astype(np.float32)
        def transconv(x,name,oc,stride,k=None):
            ic=x.shape[1];k=k or 2*stride
            w=weight(name+".weight",(ic,oc,k));b=weight(name+".bias",(oc,))
            packed=w.transpose(0,2,1).reshape(ic,k*oc).copy()
            emit(packed);emit(b)
            projected=(x@packed).reshape(len(x),k,oc)
            y=np.zeros(((len(x)-1)*stride+k,oc),dtype=np.float32)
            for j in range(len(x)): y[j*stride:j*stride+k]+=projected[j]
            return y[:len(x)*stride]+b
        def pointwise(x,name,oc):
            w=weight(name+".weight",(oc,x.shape[1]));b=weight(name+".bias",(oc,))
            emit(w);emit(b);return x@w.T+b
        def convnext(x,prefix):
            c=x.shape[1];w=weight(prefix+".dwconv.weight",(c,1,7),True).reshape(c,7)
            b=weight(prefix+".dwconv.bias",(c,));emit(w.T);emit(b)
            pad=np.pad(x,((6,0),(0,0)))
            y=sum(pad[j:j+len(x)]*w[:,j] for j in range(7))+b
            g=weight(prefix+".norm.weight",(c,));b=weight(prefix+".norm.bias",(c,));emit(g);emit(b)
            z=y-y.mean(axis=1,keepdims=True);y=z/np.sqrt(np.mean(z*z,axis=1,keepdims=True)+1e-6)*g+b
            y=pointwise(y,prefix+".pwconv1",4*c)
            y=.5*y*(1+np.tanh(np.sqrt(2/np.pi)*(y+.044715*y*y*y)))
            y=pointwise(y,prefix+".pwconv2",c)
            gamma=weight(prefix+".gamma",(c,));emit(gamma)
            return (x+y*gamma).astype(np.float32)
        x=(np.sin(np.arange(a.rows*1024)*.023)*.1).reshape(a.rows,1024).astype(np.float32)
        emit(x)
        if a.upsample:
            for i in range(2):
                prefix=f"tok_dec.upsample.{i}"
                x=convnext(transconv(x,prefix+".conv",1024,2,2),prefix)
                emit(x)
                print(f"qwen_upsample_reference_block={i} rows={len(x)}",flush=True)
        x=conv(x,"tok_dec.dec.0.conv",1536,7);emit(x)
        for i,(oc,stride) in enumerate(zip((768,384,192,96),(8,5,4,3)),1):
            prefix=f"tok_dec.dec.{i}"
            x=snake(x,prefix+".snake")
            x=transconv(x,prefix+".conv_t",oc,stride)
            for j,d in enumerate((1,3,9)):
                pre=prefix+f".res.{j}";res=x
                h=snake(x,pre+".act1")
                h=conv(h,pre+".conv1",oc,7,d)
                h=snake(h,pre+".act2")
                x=(res+conv(h,pre+".conv2",oc,1)).astype(np.float32)
            emit(x)
            print(f"qwen_dac_reference_block={i} rows={len(x)} channels={oc}",flush=True)
        x=snake(x,"tok_dec.dec.5.snake")
        x=conv(x,"tok_dec.dec.6.conv",1,7);emit(x)
    print(f"qwen_dac_fixture=yes samples={len(x)} rate=24000",flush=True)

if __name__=="__main__":
    main()
