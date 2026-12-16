#!/usr/bin/env python3
"""Independent Qwen ECAPA speaker encoder oracle from a local 24 kHz WAV.
The resulting fixture contains personal audio/embeddings. Keep it local.
"""
import argparse
import importlib.util
import struct
import wave
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("ranges",ROOT/"native/memory-fabric/audio-model-ranges.py")
ranges=importlib.util.module_from_spec(spec);spec.loader.exec_module(ranges)

def slaney_filters():
    step=np.log(6.4)/27
    maxmel=15+np.log(12000/1000)/step
    m=np.linspace(0,maxmel,130)
    hz=np.where(m<15,m*(200/3),1000*np.exp(step*(m-15)))
    f=np.arange(513)*24000/1024
    lo,mid,hi=hz[:-2,None],hz[1:-1,None],hz[2:,None]
    return (np.maximum(0,np.minimum((f-lo)/(mid-lo),(hi-f)/(hi-mid)))*2/(hi-lo)).T.astype("<f4")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--frames",type=int,default=0,help="0 uses full recording; otherwise bounded number of leading frames")
    a=p.parse_args()
    if a.output.resolve() in (a.model.resolve(),a.reference.resolve()): p.error("output aliases source")
    with wave.open(str(a.reference),"rb") as w:
        if w.getframerate()!=24000 or w.getnchannels()!=1 or w.getsampwidth()!=2 or w.getcomptype()!="NONE":
            p.error("reference must be 24 kHz mono PCM16")
        pcm=np.frombuffer(w.readframes(w.getnframes()),dtype="<i2").astype(np.float32)/32768
    if not 0<=a.frames<=4096 or len(pcm)<4096: p.error("invalid speaker reference duration")
    if a.frames: pcm=pcm[:a.frames*256]
    frames=len(pcm)//256
    if not 16<=frames<=4096: p.error("speaker frames must be 16..4096")
    padded=np.pad(pcm,(384,384),mode="reflect")[:1024+(frames-1)*256]
    bank=slaney_filters()
    window=.5-.5*np.cos(2*np.pi*np.arange(1024)/1024)
    windows=np.lib.stride_tricks.sliding_window_view(padded,1024)[::256]
    mag=np.sqrt(np.abs(np.fft.rfft(windows*window,axis=1))**2+1e-9)
    mel=np.log(np.maximum(mag@bank,1e-5)).astype(np.float32)
    index={t["name"]:t for t in ranges.qwen(a.model)["tensors"]}
    fc=index["spk_enc.fc.weight"];emb=fc["shape"][0]
    if not 1<=emb<=4096 or np.prod(fc["shape"])!=emb*3072: p.error("speaker embedding geometry")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.model.open("rb") as source,a.output.open("wb") as out:
        out.write(struct.pack("<8sIII",b"RFSPEAK1",frames,len(padded),emb))
        def emit(v): out.write(np.asarray(v,dtype="<f4").tobytes())
        emit(padded);emit(bank);emit(mel)
        def weight(name,shape):
            t=index[name]
            if np.prod(t["shape"])!=np.prod(shape) or t["dtype"] not in ("F32","F16"):
                raise ValueError("speaker tensor geometry "+name)
            source.seek(t["offset"]);raw=source.read(t["bytes"])
            if len(raw)!=t["bytes"]: raise ValueError("truncated speaker tensor")
            return np.frombuffer(raw,dtype="<f4" if t["dtype"]=="F32" else "<f2").astype(np.float32).reshape(shape)
        def conv(x,name,oc,k=1,dilation=1,relu=False):
            w=weight(name+".weight",(oc,x.shape[1],k));b=weight(name+".bias",(oc,))
            emit(w.transpose(2,0,1));emit(b)
            n=len(x);pad=(k-1)*dilation//2
            x=np.pad(x,((pad,pad),(0,0)),mode="reflect") if pad else x
            y=sum(x[j*dilation:j*dilation+n]@w[:,:,j].T for j in range(k))+b
            return np.maximum(y,0) if relu else y
        x=conv(mel,"spk_enc.conv0",512,5,relu=True);emit(x)
        blocks=[]
        for i,dilation in enumerate((2,3,4),1):
            prefix=f"spk_enc.blk.{i}";res=x
            h=conv(x,prefix+".tdnn1",512,relu=True)
            parts=np.split(h,8,axis=1);out_parts=[parts[0]]
            for j in range(1,8):
                chunk=parts[j] if j==1 else parts[j]+out_parts[-1]
                out_parts.append(conv(chunk,prefix+f".res2net.{j-1}",64,3,dilation,True))
            h=conv(np.concatenate(out_parts,axis=1),prefix+".tdnn2",512,relu=True)
            se=conv(h.mean(axis=0,keepdims=True),prefix+".se.conv1",128,relu=True)
            se=conv(se,prefix+".se.conv2",512)
            x=(res+h/(1+np.exp(-np.clip(se,-80,80)))).astype(np.float32)
            blocks.append(x);emit(x)
        x=conv(np.concatenate(blocks,axis=1),"spk_enc.mfa",1536,relu=True);emit(x)
        mean=x.mean(axis=0,keepdims=True);std=np.sqrt(np.mean((x-mean)**2,axis=0,keepdims=True)+1e-12)
        h=np.concatenate((x,np.broadcast_to(mean,x.shape),np.broadcast_to(std,x.shape)),axis=1)
        h=np.tanh(conv(h,"spk_enc.asp.tdnn",128,relu=True))
        logits=conv(h,"spk_enc.asp.conv",1536)
        prob=np.exp(logits-logits.max(axis=0,keepdims=True));prob/=prob.sum(axis=0,keepdims=True)
        mean=(prob*x).sum(axis=0,keepdims=True)
        std=np.sqrt((prob*(x-mean)**2).sum(axis=0,keepdims=True)+1e-12)
        stats=np.concatenate((mean,std),axis=1).astype(np.float32);emit(stats)
        embedding=conv(stats,"spk_enc.fc",emb);emit(embedding)
    print(f"qwen_speaker_fixture=yes frames={frames} embedding_width={emb}")

if __name__=="__main__":
    main()
