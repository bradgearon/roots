#!/usr/bin/env python3
"""Export a bounded dense Gemma4 single-sequence program from real GGUF weights.

Default: layer 0, two supplied token IDs, independent NumPy reference.
--all: token IDs through all dense layers and vocabulary projection.
Tokenization, embedding row selection, and RoPE tables are host preparation.
"""
import argparse
import pathlib
import math
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

FORMATS = {2:(32,18),3:(32,20),6:(32,22),7:(32,24),8:(32,34),
           10:(256,84),11:(256,110),12:(256,144),13:(256,176),14:(256,210)}
LIMIT = 1 << 28
NONE = 65535

class Export:
    def __init__(self, folder, reference, direct=False):
        self.folder = folder
        self.reference = reference
        self.objects = []
        self.values = {}
        self.weights = {}
        self.stages = 0
        self.direct = direct
        self.ranges = {}
        self.row_sources = {}
        self.steps = []
        self.positions = []
        self.row_positions = {}
        self.position_data = {}
        self.begin()

    def begin(self):
        self.views, self.code, self.checks, self.logits = [], [], [], []

    def obj(self, rows, cols, *, data=None, typ=0, rank=2, writable=False, source=None):
        assert 0 < rows * cols <= LIMIT
        block, size = FORMATS.get(typ, (1,4))
        assert cols % block == 0
        n = rows * cols // block * size
        ident = len(self.objects) + 1
        self.objects.append((ident,n,int(writable),int(data is not None or source is not None)))
        if data is not None:
            path = self.folder / f"object-{ident}.bin"
            if typ == 0:
                data = np.asarray(data, dtype="<f4").reshape(rows,cols)
            else:
                data = np.asarray(data, dtype=np.uint8).reshape(rows,cols//block*size)
            if source is None:
                with path.open("wb") as out:
                    data.tofile(out)
            if self.reference:
                self.values[ident] = data.copy()
        elif self.reference:
            if source is not None: raise ValueError("reference source requires known data")
            self.values[ident] = np.full((rows,cols),np.nan,np.float32)
        if source is not None:
            kind, record = source
            (self.ranges if kind=="range" else self.row_sources)[ident] = record
        return (ident,0,n,typ,rank,cols if rank==1 else rows,0 if rank==1 else cols)

    def const(self, data, rank=2):
        a=np.asarray(data,np.float32)
        if rank==1: return self.obj(1,a.size,data=a,rank=1)
        a=np.atleast_2d(a)
        return self.obj(*a.shape,data=a)

    def position_const(self, values):
        a=np.asarray(values,dtype='<f4')
        if a.ndim!=3 or not np.isfinite(a).all():raise ValueError('position data geometry')
        key=(a.shape,a.tobytes())
        if key not in self.position_data:
            v=self.const(a[0]);self.position_data[key]=v
            a.tofile(self.folder/f'position-input-{v[0]}.bin')
        return self.position_data[key]

    def scratch(self, rows, cols):
        return self.obj(rows,cols,writable=True)

    def view(self, v, start, rows, cols):
        assert v[3]==0 and v[4]==2 and start>=0 and (start+rows*cols)*4<=v[2]
        return (v[0],v[1]+start*4,rows*cols*4,0,2,rows,cols)

    def reg(self, v):
        if v not in self.views:
            self.views.append(v)
        return self.views.index(v)

    def val(self,v):
        ident,off,n,typ,rank,rows,cols=v
        a=self.values[ident]
        if typ:
            return np.asarray(dequantize(a, self.weight_type[ident]),np.float32).reshape(rows,cols)
        return a.reshape(-1)[off//4:(off+n)//4].reshape((rows,) if rank==1 else (rows,cols))

    def op(self,name,d,a,b=None,imm=0):
        self.code.append((name,self.reg(d),self.reg(a),self.reg(b) if b is not None else NONE,float(imm)))
        if self.reference:
            x=self.val(a); y=self.val(b) if b is not None else None
            if name=="copy": z=x
            elif name=="add": z=x+y
            elif name=="mul": z=x*y
            elif name=="scale": z=x*np.float32(imm)
            elif name=="gelu": z=0.5*x*(1+np.tanh(np.float32(math.sqrt(2/math.pi))*x*(1+np.float32(.044715)*x*x)))
            elif name=="tanh": z=np.tanh(x)
            elif name=="rmsnorm":
                z=x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True,dtype=np.float32)+np.float32(imm))
                if y is not None: z=z*y
            elif name in ("matmul_quantized","matmul_f32_t"): z=x@y.T
            elif name=="matmul_f32": z=x@y
            elif name=="softmax":
                z=np.exp(x-np.max(x,axis=-1,keepdims=True));z=z/z.sum(axis=-1,keepdims=True)
            elif name=="rope_split":
                half=x.shape[1]//2;c=y[:,::2];s=y[:,1::2]
                z=np.concatenate((x[:,:half]*c-x[:,half:]*s,x[:,:half]*s+x[:,half:]*c),axis=1)
            else: raise ValueError(name)
            self.val(d)[...] = z.copy()
        return d

    def unary(self,name,a,imm=0):
        return self.op(name,self.scratch(a[5],a[6]),a,imm=imm)

    def norm(self,a,w,eps):
        if w is not None and (w[4]!=1 or w[5]!=a[6]):raise ValueError("norm geometry")
        return self.op("rmsnorm",self.scratch(a[5],a[6]),a,w,eps)

    def binary(self,name,a,b):
        if a[5:]!=b[5:]:raise ValueError("binary geometry")
        return self.op(name,self.scratch(a[5],a[6]),a,b)

    def project(self,a,w):
        if a[6]!=w[6]:raise ValueError("projection geometry")
        return self.op("matmul_quantized" if w[3] else "matmul_f32_t",self.scratch(a[5],w[5]),a,w)

    def check(self,v):
        if self.reference:
            self.checks.append(self.reg(v))

    def finish(self):
        if not self.code or len(self.views)>256: raise ValueError("stage register budget")
        j=self.stages
        with (self.folder/f"stage-{j}.txt").open("w",encoding="ascii") as out:
            out.write(f"{len(self.views)} {len(self.code)} {len(self.checks)} {len(self.logits)}\n")
            for v in self.views: out.write(" ".join(map(str,v))+"\n")
            for i in self.code: out.write(" ".join(map(str,i))+"\n")
            for r in self.checks+self.logits: out.write(str(r)+"\n")
        for r in self.checks:
            data=self.val(self.views[r])
            if not np.isfinite(data).all(): raise ValueError("nonfinite oracle")
            np.asarray(data,dtype="<f4").tofile(self.folder/f"ref-{j}-{r}.bin")
        self.stages+=1;self.begin()

    def finalize(self, model):
        if self.direct:
            # Fingerprint metadata prefix for accidental wrong-model detection;
            # the caller must still supply the same immutable trusted GGUF.
            with model.open("rb") as src:
                prefix=src.read(65536)
            h=14695981039346656037
            for byte in prefix: h=((h^byte)*1099511628211)&0xffffffffffffffff
            with (self.folder/"gguf-source.txt").open("w",encoding="ascii") as out:
                out.write(f"ROOTS_GGUF_RANGES_V1 {model.stat().st_size} {h:016x} {len(self.ranges)} {len(self.row_sources)}\n")
                for ident,record in self.ranges.items(): out.write(str(ident)+" "+" ".join(map(str,record))+"\n")
                for ident,record in self.row_sources.items(): out.write(str(ident)+" "+" ".join(map(str,record))+"\n")
        if self.positions:
            with (self.folder/"positions.txt").open("w",encoding="ascii") as out:
                out.write(f"ROOTS_POSITIONS_V1 {len(self.positions)} {len(self.row_positions)}\n")
                for position,end,tid in self.positions: out.write(f"{position} {end} {tid}\n")
                for ident,position in self.row_positions.items(): out.write(f"{ident} {position}\n")
        if self.steps:
            with (self.folder/"steps.txt").open("w",encoding="ascii") as out:
                out.write(f"ROOTS_GENERATE_V1 {len(self.steps)}\n")
                for step in self.steps: out.write(" ".join(map(str,step))+"\n")
        with (self.folder/"model.txt").open("w",encoding="ascii") as out:
            out.write(f"ROOTS_GEMMA_V1 {len(self.objects)} {self.stages}\n")
            for o in self.objects: out.write(" ".join(map(str,o))+"\n")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=pathlib.Path);p.add_argument("directory",type=pathlib.Path)
    p.add_argument("--tokens",type=int,nargs="+",required=True,help="actual input token IDs, in sequence order")
    p.add_argument("--all",action="store_true",help="all dense layers and final logits")
    p.add_argument("--reference",action="store_true",help="also generate full-model mathematical reference (slow)")
    p.add_argument("--gguf-direct",action="store_true",help="reference original packed GGUF ranges instead of copying weights")
    p.add_argument("--multi-head",action="store_true",help="batch head normalization, rotary preparation and consecutive attention triplets")
    p.add_argument("--fuse-ffn",action="store_true",help="use in-place GEGLU and logit epilogues")
    p.add_argument("--reusable-position",action="store_true",help="single position-independent graph with bounded KV backing")
    p.add_argument("--context-capacity",type=int,default=0,help="prepare variable-length sessions with up to 64 token positions")
    p.add_argument("--generate",type=int,default=0,help="bounded native autoregressive predictions, implies --all and --gguf-direct")
    a=p.parse_args()
    if a.context_capacity:
        if not 1<=a.context_capacity<=64 or a.reference or len(a.tokens)!=1 or a.generate:
            p.error("context capacity requires one seed token, 1..64 positions, no --generate or --reference")
        a.generate=a.context_capacity
    elif a.generate<0 or a.generate>32: p.error("generate must be 0..32")
    if a.generate:
        if a.reference: p.error("generated token IDs are not known to the offline oracle; compare with llama.cpp")
        a.all=True;a.gguf_direct=True
    prompt_count=len(a.tokens)
    if not 1<=prompt_count<=32 or prompt_count+max(0,a.generate-1)>(a.context_capacity or 32):
        p.error("bounded single sequence: prompt plus generated inputs <=32")
    if a.reusable_position and not a.context_capacity:p.error('--reusable-position requires --context-capacity')
    a.tokens=list(a.tokens)+([] if a.reusable_position else [-1]*max(0,a.generate-1))
    if a.directory.exists() and any(a.directory.iterdir()): p.error("choose an empty export directory")
    a.directory.mkdir(parents=True,exist_ok=True)
    reader=GGUFReader(str(a.model));ts={t.name:t for t in reader.tensors}
    def meta(key,default=None):
        field=reader.fields.get(key)
        if field is None:
            if default is not None:return default
            raise ValueError("missing "+key)
        return field.contents()
    if meta("general.architecture")!="gemma4": raise ValueError("Gemma4 only")
    def m(key,default=None): return meta("gemma4."+key,default)
    H=int(m("embedding_length"));L=int(m("block_count"));P=int(m("embedding_length_per_layer_input",0))
    eps=float(m("attention.layer_norm_rms_epsilon"))
    pattern=list(m("attention.sliding_window_pattern"));window=int(m("attention.sliding_window"))
    shared=int(m("attention.shared_kv_layers",0));own=L-shared
    if len(pattern)!=L or own<2 or window<=0 or not math.isfinite(eps) or eps<=0:raise ValueError("model metadata")
    # This path supports standard inference RoPE only; no YaRN or runtime overrides.
    scaling=m("rope.scaling.type","none")
    if scaling not in ("none","linear") or float(m("rope.scaling.factor",1.0))!=1.0:
        raise ValueError("unsupported RoPE scaling")
    def per(key,l,default=None):
        value=m(key,default)
        return int(value[l] if isinstance(value,(list,tuple,np.ndarray)) else value)
    ex=Export(a.directory,not a.all or a.reference,a.gguf_direct);ex.weight_type={}
    def tensor(name): return ts[name]
    def dense_rows(name,start=0,count=None):
        t=tensor(name);shape=list(map(int,t.shape))
        if len(shape)==1:
            if start or count is not None:raise ValueError("vector slice")
            if int(t.tensor_type) in (0,1):return np.asarray(t.data,np.float32).reshape(-1)
            return np.asarray(dequantize(np.asarray(t.data),t.tensor_type),np.float32).reshape(-1)
        if len(shape)!=2:raise ValueError("matrix rank "+name)
        k,n=shape;count=n-start if count is None else count
        if start<0 or count<=0 or start+count>n:raise ValueError("row extent "+name)
        if int(t.tensor_type) in (0,1):return np.asarray(t.data[start:start+count],np.float32).reshape(count,k)
        return np.asarray(dequantize(np.asarray(t.data[start:start+count]),t.tensor_type),np.float32).reshape(count,k)
    def weight(name,start=0,count=None):
        t=tensor(name);k,n=map(int,t.shape);count=n-start if count is None else count
        if start<0 or count<=0 or start+count>n:raise ValueError("weight row extent "+name)
        key=(name,start,count)
        if key in ex.weights:return ex.weights[key]
        typ=int(t.tensor_type)
        if typ in FORMATS:
            block,bs=FORMATS[typ]
            if k%block:raise ValueError("packed row "+name)
            row_bytes=k//block*bs
            raw=np.asarray(t.data[start:start+count]).view(np.uint8).reshape(count,row_bytes)
            source=("range",(int(t.data_offset)+start*row_bytes,count*row_bytes)) if ex.direct else None
            v=ex.obj(count,k,data=raw,typ=typ,source=source);ex.weight_type[v[0]]=t.tensor_type
        elif typ==0 and ex.direct:
            v=ex.obj(count,k,data=dense_rows(name,start,count) if ex.reference else None,
                     source=("range",(int(t.data_offset)+start*k*4,count*k*4)))
        elif typ in (0,1,30):
            v=ex.const(dense_rows(name,start,count))
        else:raise ValueError(f"unsupported weight {name} type {typ}")
        ex.weights[key]=v;return v
    def norm_weight(name):
        key=(name,"norm")
        if key not in ex.weights:ex.weights[key]=ex.const(dense_rows(name),rank=1)
        return ex.weights[key]
    # Refuse unsupported model variants instead of silently dropping tensors.
    for name in ts:
        if any(x in name for x in ("ffn_gate_inp","ffn_gate_exps","ffn_gate_up_exps","ffn_down_exps")):
            raise ValueError("MoE unsupported")
        if name.endswith((".scale",".weight_scale",".input_scale",".bias")) and (name.startswith("blk.") or name.startswith("output.")):
            raise ValueError("unsupported projection scale or bias "+name)
    vocab=int(tensor("token_embd.weight").shape[1])
    if any(i<0 or i>=vocab for i in a.tokens[:prompt_count]):raise ValueError("token ID outside vocab")
    def token_row(name,tid,start,count,scale):
        if not ex.direct:
            return ex.const(dense_rows(name,tid,1).reshape(-1)[start:start+count]*np.float32(scale))
        t=tensor(name);width,rows=map(int,t.shape);typ=int(t.tensor_type)
        if typ in FORMATS: block,bs=FORMATS[typ]
        elif typ in (0,1,30): block,bs=1,4 if typ==0 else 2
        else:raise ValueError(f"unsupported token embedding type {typ}")
        if width%block or rows!=vocab or not 0<=start<width or count<=0 or start+count>width:
            raise ValueError("token row geometry")
        data=dense_rows(name,tid,1).reshape(-1)[start:start+count]*np.float32(scale) if ex.reference else None
        result=ex.obj(1,count,data=data,source=("row",(int(t.data_offset),width//block*bs,rows,width,typ,start,count,float(scale),tid)))
        ex.row_positions[result[0]]=pos
        return result
    layers=L if a.all else 1
    caches={}
    if a.reusable_position:
        position=ex.position_const(np.arange(a.context_capacity,dtype=np.float32).reshape(-1,1,1))
        def mask(window):
            idx=np.arange(a.context_capacity);positions=idx[:,None]
            return ex.position_const(np.where((idx[None,:]<=positions)&(idx[None,:]>=positions-window+1),0.,-1e30).reshape(a.context_capacity,1,-1))
    for pos,tid in enumerate(a.tokens):
        x0=token_row("token_embd.weight",tid,0,H,math.sqrt(H))
        x=x0
        for l in range(layers):
            prefix=f"blk.{l}."
            def w(name):return weight(prefix+name+".weight")
            def nw(name):return norm_weight(prefix+name+".weight")
            swa=bool(pattern[l])
            D=per("attention.key_length_swa" if swa else "attention.key_length",l)
            Q=per("attention.head_count",l);KV=per("attention.head_count_kv",l)
            if D<=0 or D%2 or Q<=0 or KV<=0 or Q%KV:raise ValueError("head geometry")
            nr=per("rope.dimension_count_swa" if swa else "rope.dimension_count",l,D)
            if nr<=0 or nr>D or nr%2:raise ValueError("RoPE dimension")
            freq=float(m("rope.freq_base_swa" if swa else "rope.freq_base"))
            if not math.isfinite(freq) or freq<=0:raise ValueError("RoPE frequency")
            angle=np.power(freq,-np.arange(0,nr,2,dtype=np.float64)/nr)
            theta=pos*angle
            if not swa:
                name=prefix+"rope_freqs.weight"
                if name not in ts:name="rope_freqs.weight"
                if name in ts:
                    factors=dense_rows(name).reshape(-1)[:nr//2]
                    if len(factors)!=nr//2 or np.any(factors<=0):raise ValueError("RoPE factors")
                    angle=angle/factors;theta=theta/factors
            rope_values=np.stack((np.cos(theta),np.sin(theta)),axis=-1).reshape(1,nr)
            if a.reusable_position:
                all_theta=np.arange(a.context_capacity,dtype=np.float64)[:,None]*angle[None,:]
                all_rope=np.stack((np.cos(all_theta),np.sin(all_theta)),axis=-1).reshape(a.context_capacity,1,nr)
            def rope_rows(rows):
                return ex.position_const(np.tile(all_rope,(1,rows,1))) if a.reusable_position else ex.const(np.tile(rope_values,(rows,1)))
            rope=rope_rows(1)
            z=ex.norm(x,nw("attn_norm"),eps)
            fused=prefix+"attn_qkv.weight" in ts
            def qkv(name,start,count):
                return weight(prefix+"attn_qkv.weight",start,count) if fused else w(name)
            q=ex.project(z,qkv("attn_q",0,Q*D))
            if q[6]!=Q*D:raise ValueError("query geometry")
            if l<own:
                k=ex.project(z,qkv("attn_k",Q*D,KV*D))
                v=ex.project(z,qkv("attn_v",(Q+KV)*D,KV*D)) if fused or prefix+"attn_v.weight" in ts else k
                if k[6]!=KV*D or v[6]!=KV*D:raise ValueError("KV geometry")
                if l not in caches:
                    def cache():
                        return ex.obj(a.context_capacity,D,data=np.zeros((a.context_capacity,D),np.float32),writable=True) if a.reusable_position else ex.scratch(len(a.tokens),D)
                    caches[l]=[(cache(),cache()) for _ in range(KV)]
                if a.multi_head:
                    kn_all=ex.norm(ex.view(k,0,KV,D),nw("attn_k_norm"),eps)
                    vn_all=ex.norm(ex.view(v,0,KV,D),None,eps)
                    if nr==D:
                        ex.op("rope_split",kn_all,kn_all,rope_rows(KV))
                for head,(kc,vc) in enumerate(caches[l]):
                    kn=ex.view(kn_all,head*D,1,D) if a.multi_head else ex.norm(ex.view(k,head*D,1,D),nw("attn_k_norm"),eps)
                    vn=ex.view(vn_all,head*D,1,D) if a.multi_head else ex.norm(ex.view(v,head*D,1,D),None,eps)
                    if not a.multi_head or nr!=D:
                        kr=ex.view(kn,0,1,nr)
                        ex.op("rope_split",kr,kr,rope)
                    if a.reusable_position:
                        ex.op("kv_store",kc,kn,position);ex.op("kv_store",vc,vn,position)
                    else:
                        ex.op("copy",ex.view(kc,pos*D,1,D),kn)
                        ex.op("copy",ex.view(vc,pos*D,1,D),vn)
                        ex.check(ex.view(kc,pos*D,1,D));ex.check(ex.view(vc,pos*D,1,D))
                source=l
            else:
                source=own-(2 if swa else 1)
                if source not in caches or len(caches[source])!=KV or caches[source][0][0][6]!=D or bool(pattern[source])!=swa:
                    raise ValueError("shared KV geometry")
            att=ex.scratch(1,Q*D)
            first=max(0,pos-window+1) if swa else 0
            length=pos-first+1
            if a.reusable_position:
                first=0;length=a.context_capacity;attention_mask=mask(window if swa else length)
            if a.multi_head:
                qn_all=ex.norm(ex.view(q,0,Q,D),nw("attn_q_norm"),eps)
                if nr==D:
                    ex.op("rope_split",qn_all,qn_all,rope_rows(Q))
                else:
                    for head in range(Q):
                        qr=ex.view(qn_all,head*D,1,nr);ex.op("rope_split",qr,qr,rope)
            for head in range(Q):
                qn=ex.view(qn_all,head*D,1,D) if a.multi_head else ex.norm(ex.view(q,head*D,1,D),nw("attn_q_norm"),eps)
                if not a.multi_head:
                    qr=ex.view(qn,0,1,nr);ex.op("rope_split",qr,qr,rope)
                kc,vc=caches[source][head//(Q//KV)]
                keys=ex.view(kc,first*D,length,D);vals=ex.view(vc,first*D,length,D)
                score=ex.op("matmul_f32_t",ex.scratch(1,length),qn,keys)
                if a.reusable_position:ex.op("add",score,score,attention_mask)
                prob=ex.unary("softmax",score)
                ex.op("matmul_f32",ex.view(att,head*D,1,D),prob,vals)
            ex.check(att)
            att=ex.project(att,w("attn_output"))
            att=ex.norm(att,nw("post_attention_norm"),eps);x=ex.binary("add",x,att);ex.check(x)
            ex.finish()
            z=ex.norm(x,nw("ffn_norm"),eps)
            gate=ex.project(z,w("ffn_gate"));up=ex.project(z,w("ffn_up"))
            if a.fuse_ffn:
                ex.op("gelu",gate,gate);ex.op("mul",gate,gate,up)
            else:
                gate=ex.unary("gelu",gate);gate=ex.binary("mul",gate,up)
            ex.check(gate)
            down=ex.project(gate,w("ffn_down"));down=ex.norm(down,nw("post_ffw_norm"),eps)
            x=ex.binary("add",x,down);ex.check(x)
            if P:
                # PLE token row selection is host-side; model projection, RMS,
                # GELU gating, down projection, residual are resident.
                pweight=weight("per_layer_model_proj.weight",l*P,P)
                pe=ex.project(x0,pweight);pe=ex.unary("scale",pe,1/math.sqrt(H))
                pe=ex.norm(pe,norm_weight("per_layer_proj_norm.weight"),eps)
                pe=ex.binary("add",pe,token_row("per_layer_token_embd.weight",tid,l*P,P,math.sqrt(P)))
                pe=ex.unary("scale",pe,1/math.sqrt(2))
                pg=ex.unary("gelu",ex.project(x,w("inp_gate")))
                pe=ex.binary("mul",pg,pe);pe=ex.project(pe,w("proj"))
                pe=ex.norm(pe,nw("post_norm"),eps);x=ex.binary("add",x,pe)
            name=prefix+"layer_output_scale.weight"
            if name in ts:
                scalar=dense_rows(name).reshape(-1)
                if scalar.size!=1:raise ValueError("layer scale")
                x=ex.unary("scale",x,float(scalar[0]))
            ex.check(x);ex.finish()
        if a.all and (pos==len(a.tokens)-1 or a.generate and pos>=prompt_count-1):
            x=ex.norm(x,norm_weight("output_norm.weight"),eps)
            ex.check(x);ex.finish()
            name="output.weight" if "output.weight" in ts else "token_embd.weight"
            cap=float(m("final_logit_softcapping",0.0))
            for at in range(0,vocab,8192):
                logits=ex.project(x,weight(name,at,min(8192,vocab-at)))
                if cap:
                    if a.fuse_ffn:
                        ex.op("scale",logits,logits,imm=1/cap);ex.op("tanh",logits,logits);ex.op("scale",logits,logits,imm=cap)
                    else:
                        logits=ex.unary("scale",logits,1/cap);logits=ex.unary("tanh",logits);logits=ex.unary("scale",logits,cap)
                ex.check(logits);ex.logits.append(ex.reg(logits));ex.finish()
            eos=int(meta("tokenizer.ggml.eos_token_id",-1))
            ex.steps.append((ex.stages-1,pos,tid,eos,vocab))
        ex.positions.append((pos,ex.stages-1,tid))
        print(f"exported token_position={pos} token_id={tid} layers={layers} stages={ex.stages}",flush=True)
    ex.finalize(a.model)
    if a.context_capacity:
        magic="ROOTS_REUSABLE_CONTEXT_V1" if a.reusable_position else "ROOTS_CONTEXT_V1"
        (a.directory/"context.txt").write_text(f"{magic} {a.context_capacity}\n",encoding="ascii")
        if a.reusable_position:
            with (a.directory/"position-inputs.txt").open("w",encoding="ascii") as out:
                out.write(f"ROOTS_POSITION_INPUTS_V1 {len(ex.position_data)}\n")
                for v in ex.position_data.values():out.write(f"{v[0]}\n")
    print(f"fixture={a.directory} mode={'full' if a.all else 'layer0'} reference={ex.reference} objects={len(ex.objects)} stages={ex.stages}")

if __name__=="__main__":
    main()
