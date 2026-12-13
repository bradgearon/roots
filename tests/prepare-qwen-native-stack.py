#!/usr/bin/env python3
"""Independent dense Qwen3-TTS decoder-stack oracle from original GGUF.
Input is deterministic synthetic embedding rows, not speech or a voice clone.
Packed projection matrices stay in the original model; fixture contains range
descriptors, norm gains, input and per-layer expected outputs only.
"""
import argparse
import importlib.util
import struct
from pathlib import Path
import numpy as np
from gguf import GGUFReader

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("ranges", ROOT/"native/memory-fabric/audio-model-ranges.py")
ranges=importlib.util.module_from_spec(spec);spec.loader.exec_module(ranges)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--stack",choices=("talker","code_pred","codec"),required=True)
    p.add_argument("--layers",type=int,default=0)
    p.add_argument("--rows",type=int,default=3)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--codes",action="store_true",help="for codec, start from sixteen RVQ IDs per frame")
    a=p.parse_args()
    if a.codes and a.stack!="codec": p.error("--codes requires codec stack")
    reader=GGUFReader(str(a.model),"r")
    codec=a.stack=="codec"
    def meta(key):
        field=reader.get_field(("qwen3-tts-tokenizer.decoder." if codec else "qwen3-tts."+a.stack+".")+key)
        if field is None or len(field.data)!=1:
            raise ValueError("missing scalar model metadata: "+key)
        return field.parts[field.data[0]].item()
    d=int(meta("hidden_size" if codec else "embedding_length")); ff=int(meta("intermediate_size" if codec else "feed_forward_length"))
    nq=int(meta("num_attention_heads" if codec else "attention.head_count")); nk=int(meta("num_key_value_heads" if codec else "attention.head_count_kv")); hd=int(meta("head_dim" if codec else "attention.key_length"))
    total=int(meta("num_hidden_layers" if codec else "block_count")); layers=a.layers or total
    eps=float(meta("rms_norm_eps" if codec else "attention.layer_norm_rms_epsilon")); theta=float(meta("rope_theta" if codec else "rope.freq_base"))
    window=int(meta("sliding_window")) if codec else a.rows
    if not (1<=a.rows<=8 and 1<=layers<=total<=48 and nq%nk==0 and hd%2==0 and eps>0 and theta>0):
        raise ValueError("unsupported stack geometry")
    index={t["name"]:t for t in ranges.qwen(a.model)["tensors"]}
    prefix_base="tok_dec.pre_tfm" if codec else a.stack
    head=prefix_base+(".output_proj.weight" if codec else ".codec_head.weight" if a.stack=="talker" else ".lm_head.0.weight")
    vocab,head_width=index[head]["shape"]
    if head_width!=d: raise ValueError("head width")
    input_width=index[prefix_base+".input_proj.weight"]["shape"][1] if codec else d
    x=(np.sin(np.arange(a.rows*input_width,dtype=np.float64)*.017)*.15).reshape(a.rows,input_width).astype("<f4")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.output.resolve()==a.model.resolve(): raise ValueError("output aliases checkpoint")
    with a.model.open("rb") as model,a.output.open("wb") as out:
        out.write(struct.pack("<8s8I2f",b"RFQST03\0" if a.codes else b"RFQST02\0" if codec else b"RFQST01\0",a.rows,d,ff,nq,nk,hd,layers,vocab,eps,theta))
        if codec: out.write(struct.pack("<II",input_width,window))
        def emit(v): out.write(np.asarray(v,dtype="<f4").tobytes())
        if not a.codes: emit(x)
        def tensor(name,shape,projection=False):
            t=index[name]
            if np.prod(t["shape"])!=np.prod(shape) or (projection and tuple(t["shape"]) not in (tuple(shape),(*shape,1))):
                raise ValueError("tensor geometry: "+name)
            model.seek(t["offset"]); raw=model.read(t["bytes"])
            if len(raw)!=t["bytes"]: raise ValueError("truncated "+name)
            fmt=t["dtype"]
            if fmt=="Q8_0":
                b=np.frombuffer(raw,dtype=np.dtype([("s","<f2"),("q","i1",(32,))]))
                w=(b["s"].astype(np.float32)[:,None]*b["q"].astype(np.float32)).reshape(shape)
            elif fmt in ("F16","F32"):
                w=np.frombuffer(raw,dtype="<f2" if fmt=="F16" else "<f4").astype(np.float32).reshape(shape)
            else: raise ValueError("unsupported "+fmt+" "+name)
            if projection:
                out.write(struct.pack("<IQQ",{"F32":0,"F16":1,"Q8_0":8}[fmt],t["offset"],t["bytes"]))
            else: emit(w)
            return w
        def norm(x,w):
            return (x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+eps)*w).astype(np.float32)
        def proj(x,name,n):
            w=tensor(name,(n,x.shape[-1]),True)
            return (x@w.T).astype(np.float32)
        angle=np.arange(a.rows)[:,None]*theta**(-2*np.arange(hd//2,dtype=np.float64)/hd)
        cos=np.cos(angle).astype(np.float32)[:,None,:];sin=np.sin(angle).astype(np.float32)[:,None,:]
        def rotate(x):
            u,v=np.split(x,2,axis=-1)
            return np.concatenate((u*cos-v*sin,u*sin+v*cos),axis=-1)
        if a.codes:
            # Sixteen deterministic code IDs, one semantic and fifteen acoustic.
            codes=(np.arange(a.rows*16).reshape(a.rows,16)*97+13)%2048
            emit(codes)
            groups=[]
            for group,start,count in (("first",0,1),("rest",1,15)):
                prefix="tok_dec.vq_"+group
                acc=np.zeros((a.rows,256),dtype=np.float32)
                for j in range(count):
                    table=tensor(prefix+f".{j}.codebook",(2048,256))
                    acc+=table[codes[:,start+j]]
                groups.append(proj(acc,prefix+".output_proj.weight",512))
            x=groups[0]+groups[1];emit(x)
            w=tensor("tok_dec.pre_conv.weight",(input_width,512,3))
            # tensor() above emits original [OC,IC,K] layout, pre-conv
            # uses the checkpoint's FP16-rounded values as in qwentts.cpp.
            w=w.astype(np.float16).astype(np.float32)
            b=tensor("tok_dec.pre_conv.bias",(input_width,))
            pad=np.pad(x,((2,0),(0,0)))
            x=sum(pad[j:j+a.rows]@w[:,:,j].T for j in range(3))+b
            emit(x)
        if codec:
            x=proj(x,prefix_base+".input_proj.weight",d)+tensor(prefix_base+".input_proj.bias",(d,))
        for i in range(layers):
            prefix=f"{prefix_base}.blk.{i}."
            h=norm(x,tensor(prefix+"attn_norm.weight",(d,)))
            q=proj(h,prefix+"attn_q.weight",nq*hd).reshape(a.rows,nq,hd)
            k=proj(h,prefix+"attn_k.weight",nk*hd).reshape(a.rows,nk,hd)
            v=proj(h,prefix+"attn_v.weight",nk*hd).reshape(a.rows,nk,hd)
            q=rotate(q if codec else norm(q,tensor(prefix+"attn_q_norm.weight",(hd,))))
            k=rotate(k if codec else norm(k,tensor(prefix+"attn_k_norm.weight",(hd,))))
            k=np.repeat(k,nq//nk,axis=1);v=np.repeat(v,nq//nk,axis=1)
            q,k,v=[z.transpose(1,0,2) for z in (q,k,v)]
            scores=q@k.transpose(0,2,1)/np.sqrt(hd)
            delta=np.arange(a.rows)[:,None]-np.arange(a.rows)[None,:]
            scores=np.where(((delta>=0)&(delta<window))[None,:,:],scores,-np.inf)
            prob=np.exp(scores-scores.max(axis=-1,keepdims=True))
            prob/=prob.sum(axis=-1,keepdims=True)
            attended=(prob@v).transpose(1,0,2).reshape(a.rows,nq*hd).astype(np.float32)
            projected=proj(attended,prefix+"attn_output.weight",d)
            if codec: projected=projected*tensor(prefix+"attn_scale",(d,))
            x=x+projected
            h=norm(x,tensor(prefix+"ffn_norm.weight",(d,)))
            gate=proj(h,prefix+"ffn_gate.weight",ff)
            up=proj(h,prefix+"ffn_up.weight",ff)
            silu=gate/(1+np.exp(-np.clip(gate,-80,80)))
            projected=proj(silu*up,prefix+"ffn_down.weight",d)
            if codec: projected=projected*tensor(prefix+"ffn_scale",(d,))
            x=(x+projected).astype(np.float32)
            emit(x)
            print(f"qwen_reference_layer={i} stack={a.stack}",flush=True)
        h=norm(x,tensor(prefix_base+(".norm.weight" if codec else ".output_norm.weight"),(d,)))
        logits=proj(h if codec else h[-1:],head,vocab)
        if codec: logits=logits+tensor(prefix_base+".output_proj.bias",(vocab,))
        emit(h);emit(logits)
    print(f"qwen_stack_fixture=yes stack={a.stack} layers={layers} rows={a.rows} heads={nq}/{nk} head_dim={hd}",flush=True)

if __name__=="__main__":
    main()
