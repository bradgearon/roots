#!/usr/bin/env python3
"""Native Qwen recurrent session controller (speaker-embedding mode).
No qwentts.cpp server, GGML inference, or external service. Python handles
tokenization, small text/embedding projections and sampling in this first
integration; native CUDA executes both transformers. Binary worker channels
are private. Codec integration uses separately warmed native programs.
"""
import argparse
import contextlib
import concurrent.futures
from collections import OrderedDict
import hashlib
import json
import importlib.util
import os
import pathlib
import platform
import re
import struct
import subprocess
import sys
import tempfile
import time
import numpy as np
from gguf import GGUFReader
import regex

ROOT=pathlib.Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("ranges",ROOT/"native/memory-fabric/audio-model-ranges.py")
ranges=importlib.util.module_from_spec(spec);spec.loader.exec_module(ranges)
spec=importlib.util.spec_from_file_location("audio_identity",ROOT/"tests/audio-cache-identity.py")
audio_identity=importlib.util.module_from_spec(spec);spec.loader.exec_module(audio_identity)

class Model:
    def __init__(self,path,fingerprints=None,cache=None):
        self.path=pathlib.Path(path)
        self.fingerprints=fingerprints
        self.gg=None;self.metadata=None
        self.index={}
        target=None
        if fingerprints is not None and cache is not None:
            from importlib.metadata import version
            identity={"version":1,"gguf":version("gguf"),
                      "source":fingerprints.digest(self.path),
                      "parser":fingerprints.digest(ROOT/"native/memory-fabric/audio-model-ranges.py")}
            key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
            target=pathlib.Path(cache)/(key+".json")
            try:
                # No pickle or executable metadata. The digest detects
                # corruption in the trusted-local serialized index.
                record=json.loads(target.read_text(encoding="utf-8"))
                payload=record["payload"]
                if record["sha256"]!=self.metadata_digest(payload): raise ValueError("metadata cache checksum")
                self.load_metadata(payload)
                print("qwen_metadata_cache=hit",flush=True)
            except (OSError,ValueError,KeyError,TypeError,AttributeError):
                self.metadata=None;self.index={}
        if self.metadata is None:
            self.gg=GGUFReader(str(self.path),"r")
            # Previously GGUFReader parsed the entire tokenizer twice.
            self.index={t["name"]:t for t in ranges.gguf(self.path,self.gg)["tensors"]}
            if target is not None:
                fields={}
                for stack in ("talker","code_pred"):
                    for name in ("embedding_length","feed_forward_length","attention.head_count",
                                 "attention.head_count_kv","attention.key_length","block_count",
                                 "vocab_size","attention.layer_norm_rms_epsilon","rope.freq_base"):
                        key="qwen3-tts."+stack+"."+name;fields[key]=self.scalar(key)
                for name in ("pad","bos","eos","think","nothink","think_bos","think_eos"):
                    key="qwen3-tts.codec."+name+"_id";fields[key]=self.scalar(key)
                for name in ("pad","bos","eos"):
                    key="qwen3-tts.text.tts_"+name+"_id";fields[key]=self.scalar(key)
                for key in ("qwen3-tts.num_code_groups","qwen3-tts.text.im_start_id"):
                    fields[key]=self.scalar(key)
                for key in ("tokenizer.ggml.tokens","tokenizer.ggml.merges","qwen3-tts.codec.language_names"):
                    fields[key]=self.strings(key)
                key="qwen3-tts.codec.language_ids";fields[key]=self.numbers(key)
                payload={"fields":fields,"tensors":list(self.index.values())}
                self.load_metadata(payload)
                audio_identity.atomic_json(target,{"payload":payload,"sha256":self.metadata_digest(payload)})
                print("qwen_metadata_cache=prepared",flush=True)
        self.file=self.path.open("rb")
    @staticmethod
    def metadata_digest(payload):
        return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    def load_metadata(self,payload):
        size=self.path.stat().st_size
        index={};intervals=[]
        for t in payload["tensors"]:
            name=t["name"];at=t["offset"];n=t["bytes"];shape=t["shape"]
            if not isinstance(name,str) or name in index or type(at) is not int or type(n) is not int or not 0<=at<size or not 0<n<=size-at or not 1<=len(shape)<=4 or not all(type(x) is int and x>0 for x in shape):
                raise ValueError("cached tensor geometry")
            index[name]=t;intervals.append((at,at+n))
        intervals.sort()
        if not intervals or any(a[1]>b[0] for a,b in zip(intervals,intervals[1:])):
            raise ValueError("cached tensor overlap")
        if not isinstance(payload["fields"],dict): raise ValueError("cached field directory")
        self.index=index;self.metadata=payload["fields"];self.gg=None
    def field(self,key):
        if self.gg is None: raise ValueError("raw metadata reader is not open")
        f=self.gg.get_field(key)
        if f is None: raise ValueError("missing GGUF field "+key)
        return f
    def scalar(self,key):
        if self.metadata is not None: return self.metadata[key]
        f=self.field(key);return f.parts[f.data[0]].item()
    def strings(self,key):
        if self.metadata is not None: return self.metadata[key]
        f=self.field(key);return [bytes(f.parts[i]).decode("utf-8") for i in f.data]
    def numbers(self,key):
        if self.metadata is not None: return self.metadata[key]
        f=self.field(key);return [int(v) for i in f.data for v in np.asarray(f.parts[i]).reshape(-1)]
    def tensor(self,name,ids=None):
        t=self.index[name];shape=tuple(t["shape"])
        if ids is None:
            self.file.seek(t["offset"]);raw=self.file.read(t["bytes"])
            outshape=shape
        else:
            if len(shape)!=2 or any(not 0<=i<shape[0] for i in ids): raise ValueError("embedding range")
            stride=t["bytes"]//shape[0]
            if stride*shape[0]!=t["bytes"]: raise ValueError("embedding row stride")
            pieces=[]
            for i in ids:
                self.file.seek(t["offset"]+int(i)*stride);pieces.append(self.file.read(stride))
            raw=b"".join(pieces);outshape=(len(ids),shape[1])
        fmt=t["dtype"]
        if fmt=="Q8_0":
            b=np.frombuffer(raw,dtype=np.dtype([("s","<f2"),("q","i1",(32,))]))
            v=b["s"].astype(np.float32)[:,None]*b["q"].astype(np.float32)
        elif fmt=="BF16": v=(np.frombuffer(raw,dtype="<u2").astype("<u4")<<16).view("<f4")
        elif fmt in ("F32","F16"): v=np.frombuffer(raw,dtype="<f4" if fmt=="F32" else "<f2").astype(np.float32)
        else: raise ValueError("unsupported tensor "+name+" "+fmt)
        return v.reshape(outshape)
    def plan(self,stack,path,capacity):
        meta=lambda k:self.scalar("qwen3-tts."+stack+"."+k)
        d=int(meta("embedding_length"));ff=int(meta("feed_forward_length"))
        nq=int(meta("attention.head_count"));nk=int(meta("attention.head_count_kv"));hd=int(meta("attention.key_length"))
        layers=int(meta("block_count"));vocab=int(meta("vocab_size"))
        heads=1 if stack=="talker" else int(self.scalar("qwen3-tts.num_code_groups"))-1
        with path.open("wb") as out:
            out.write(struct.pack("<8s9I2f",b"RFQREC1\0",capacity,d,ff,nq,nk,hd,layers,vocab,heads,
                      float(meta("attention.layer_norm_rms_epsilon")),float(meta("rope.freq_base"))))
            def norm(name,n):
                out.write(self.tensor(name).reshape(n).astype("<f4").tobytes())
            def matrix(name,n,k):
                t=self.index[name]
                if tuple(t["shape"])!=(n,k): raise ValueError("matrix geometry "+name)
                out.write(struct.pack("<IQQ",{"F32":0,"F16":1,"Q8_0":8}[t["dtype"]],t["offset"],t["bytes"]))
            for i in range(layers):
                p=f"{stack}.blk.{i}."
                norm(p+"attn_norm.weight",d)
                matrix(p+"attn_q.weight",nq*hd,d);matrix(p+"attn_k.weight",nk*hd,d);matrix(p+"attn_v.weight",nk*hd,d)
                norm(p+"attn_q_norm.weight",hd);norm(p+"attn_k_norm.weight",hd)
                matrix(p+"attn_output.weight",d,nq*hd)
                norm(p+"ffn_norm.weight",d)
                matrix(p+"ffn_gate.weight",ff,d);matrix(p+"ffn_up.weight",ff,d);matrix(p+"ffn_down.weight",d,ff)
            norm(stack+".output_norm.weight",d)
            for i in range(heads):
                matrix("talker.codec_head.weight" if stack=="talker" else f"code_pred.lm_head.{i}.weight",vocab,d)
        return d,vocab

def read_exact(pipe,n):
    b=bytearray()
    while len(b)<n:
        x=pipe.read(n-len(b))
        if not x: raise RuntimeError("native worker closed its binary channel")
        b.extend(x)
    return bytes(b)

def child_env(defer,storage_workers):
    env=dict(os.environ)
    env.pop("ROOTS_AUDIO_DEFER_WARMUP",None)
    if defer: env["ROOTS_AUDIO_DEFER_WARMUP"]="1"
    if storage_workers is not None: env["ROOTS_AUDIO_STORAGE_THREADS"]=str(storage_workers)
    return env

class Recurrent:
    def __init__(self,exe,model,stack,work,capacity,defer=False,storage_workers=None):
        plan=work/(stack+".plan");self.d,self.vocab=model.plan(stack,plan,capacity)
        self.log=(work/(stack+".log")).open("wb")
        self.magic=b"RQT1";self.deferred=defer;self.name=stack;self.started=time.perf_counter()
        env=child_env(defer,storage_workers)
        # The same content identity policy as the existing audio plan cache.
        digest=model.fingerprints.digest if model.fingerprints is not None else file_digest
        env["ROOTS_RAX_AUDIO_IDENTITY"]=hashlib.sha256(("RAX_AUDIO_PROJECTION_V2|"+digest(model.path)+"|"+
            digest(plan)+"|"+digest(exe)).encode("ascii")).hexdigest()
        try:
            self.proc=subprocess.Popen([str(exe),str(model.path),str(plan)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,env=env)
        except BaseException:
            self.log.close();raise
        if not defer:
            try: self.await_ready()
            except BaseException:
                self.close();raise
    def startup_handshake(self,expected,phase,release=False):
        try:
            if release:
                self.proc.stdin.write(b"G");self.proc.stdin.flush()
            actual=read_exact(self.proc.stdout,len(expected))
            if actual!=expected:
                raise RuntimeError(f"expected {expected!r}, received {actual!r}")
        except (RuntimeError,OSError) as exc:
            code=self.proc.poll()
            if code is None:
                try: code=self.proc.wait(timeout=.25)
                except subprocess.TimeoutExpired: pass
            status="running" if code is None else f"{code} (0x{code & 0xffffffff:08X})"
            try:
                with pathlib.Path(self.log.name).open("rb") as log:
                    log.seek(0,os.SEEK_END)
                    log.seek(max(0,log.tell()-4096))
                    tail=log.read().decode("utf-8",errors="replace").strip()
            except OSError: tail=""
            raise RuntimeError(f"{self.name} {phase} readiness failed; exit={status}; log={self.log.name}"+("\n"+tail if tail else "")) from exc
    def await_loaded(self):
        if not self.deferred: return
        self.startup_handshake(b"RQL1","load")
        print(f"qwen_startup_loaded={self.name} elapsed_ms={(time.perf_counter()-self.started)*1000:.3f}",flush=True)
    def await_ready(self):
        start=time.perf_counter()
        self.startup_handshake(self.magic,"graph",release=self.deferred)
        if self.deferred: print(f"qwen_startup_warmed={self.name} elapsed_ms={(time.perf_counter()-start)*1000:.3f}",flush=True)
        self.deferred=False
    def command(self,value):
        self.proc.stdin.write(value);self.proc.stdin.flush()
        if read_exact(self.proc.stdout,1)!=b"K": raise RuntimeError("native session command")
    def operation_snapshot(self):
        # Capability marker keeps existing worker binaries usable with this
        # controller. stdout is a private binary channel, not a log stream.
        if not hasattr(self,"operation_telemetry"):
            log=pathlib.Path(self.log.name).read_bytes()
            self.operation_telemetry=2 if b"qwen_operation_telemetry=v2" in log else 1 if b"qwen_operation_telemetry=v1" in log else 0
        if not self.operation_telemetry: return None
        self.command(b"I")
        keys=("compiled","budget","bytes","tensors","lookups","hits","projections","memo_projections","fallbacks")
        if self.operation_telemetry==2: keys+=("slots","restored","saved")
        return dict(zip(keys,struct.unpack("<"+str(len(keys))+"Q",read_exact(self.proc.stdout,len(keys)*8))))
    def reset(self): self.command(b"R")
    def mark_prefix(self): self.command(b"M")
    def restore_prefix(self): self.command(b"B")
    def _step(self,x,head,command):
        x=np.asarray(x,dtype="<f4").reshape(self.d)
        self.proc.stdin.write(command+struct.pack("<I",head)+x.tobytes());self.proc.stdin.flush()
        if read_exact(self.proc.stdout,1)!=b"K": raise RuntimeError("native step")
        if command==b"P": return None
        h=np.frombuffer(read_exact(self.proc.stdout,self.d*4),dtype="<f4").copy() if command==b"S" else None
        scores=np.frombuffer(read_exact(self.proc.stdout,self.vocab*4),dtype="<f4").copy()
        return h,scores
    def step(self,x,head=0): return self._step(x,head,b"S")
    def prefill(self,x): self._step(x,0,b"P")
    def logits(self,x,head=0): return self._step(x,head,b"L")[1]
    def prefill_batch(self,rows,final=False):
        x=np.asarray(rows,dtype="<f4").reshape(-1,self.d)
        if not len(x): raise ValueError("empty prefill batch")
        self.proc.stdin.write((b"F" if final else b"A")+struct.pack("<I",len(x))+x.tobytes());self.proc.stdin.flush()
        if read_exact(self.proc.stdout,1)!=b"K": raise RuntimeError("native batch prefill")
        if final:
            h=np.frombuffer(read_exact(self.proc.stdout,self.d*4),dtype="<f4").copy()
            scores=np.frombuffer(read_exact(self.proc.stdout,self.vocab*4),dtype="<f4").copy()
            return h,scores
    def configure_predictor(self,tables):
        x=np.asarray(tables,dtype="<f4").reshape(15,self.vocab,self.d)
        self.proc.stdin.write(b"T");self.proc.stdin.write(x.tobytes());self.proc.stdin.flush()
        if read_exact(self.proc.stdout,1)!=b"K": raise RuntimeError("native predictor tables")
    def predictor_frame(self,h,first,uniforms,temp=.9):
        h=np.asarray(h,dtype="<f4").reshape(self.d)
        u=np.asarray(uniforms,dtype="<f8").reshape(15)
        self.proc.stdin.write(b"C"+struct.pack("<Id",first,temp)+u.tobytes()+h.tobytes());self.proc.stdin.flush()
        if read_exact(self.proc.stdout,1)!=b"K": raise RuntimeError("native predictor frame")
        result=np.frombuffer(read_exact(self.proc.stdout,15*4),dtype="<u4").tolist()
        if any(c>=self.vocab for c in result): raise RuntimeError("native predictor code range")
        return result
    def close(self):
        try:
            if self.proc.poll() is None:
                self.proc.stdin.write(b"Q");self.proc.stdin.flush();self.proc.wait(timeout=60)
        except (OSError,subprocess.TimeoutExpired):
            self.proc.kill();self.proc.wait()
        finally:
            self.proc.stdin.close();self.proc.stdout.close();self.log.close()
    def __enter__(self): return self
    def __exit__(self,*args): self.close()

class BPE:
    pattern=regex.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|\s?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
    def __init__(self,model):
        self.vocab={t:i for i,t in enumerate(model.strings("tokenizer.ggml.tokens"))}
        self.merges={tuple(m.split(" ",1)):i for i,m in enumerate(model.strings("tokenizer.ggml.merges"))}
        keep=list(range(33,127))+list(range(161,173))+list(range(174,256))
        rem=[b for b in range(256) if b not in keep]
        self.bytes={b:chr(b) for b in keep};self.bytes.update({b:chr(256+i) for i,b in enumerate(rem)})
    def encode(self,text):
        ids=[]
        for chunk in self.pattern.findall(text):
            parts=[self.bytes[b] for b in chunk.encode("utf-8")]
            while len(parts)>1:
                candidates=[(self.merges.get((parts[i],parts[i+1]),10**12),i) for i in range(len(parts)-1)]
                rank,i=min(candidates)
                if rank==10**12: break
                parts[i:i+2]=[parts[i]+parts[i+1]]
            ids.extend(self.vocab[p] for p in parts)
        return ids

class Acoustic:
    def __init__(self,exe,model,voice,work,capacity=512,native_predictor=False,defer=False,storage_workers=None,text_memo=None):
        self.model=model;self.text_memo=text_memo;self.voice=np.asarray(voice,dtype=np.float32).reshape(-1)
        self.stack=contextlib.ExitStack()
        try:
            self.talker=self.stack.enter_context(Recurrent(exe,model,"talker",work,capacity,defer,storage_workers))
            self.pred=self.stack.enter_context(Recurrent(exe,model,"code_pred",work,16,defer,storage_workers))
            if self.voice.size!=self.talker.d or not np.isfinite(self.voice).all(): raise ValueError("voice embedding width")
            print("qwen_tts_startup_stage=tokenizer",flush=True)
            self.bpe=BPE(model)
            print("qwen_tts_startup_stage=conditioning_weights",flush=True)
            self.text1=model.tensor("talker.text_proj.fc1.weight");self.text1b=model.tensor("talker.text_proj.fc1.bias")
            self.text2=model.tensor("talker.text_proj.fc2.weight");self.text2b=model.tensor("talker.text_proj.fc2.bias")
            self.tables=[model.tensor("talker.codec_embd.weight")]+[model.tensor(f"code_pred.codec_embd.{g}.weight") for g in range(15)]
            self.mtp=model.tensor("code_pred.mtp_proj.weight") if "code_pred.mtp_proj.weight" in model.index else None
            self.mtpb=model.tensor("code_pred.mtp_proj.bias") if "code_pred.mtp_proj.bias" in model.index else 0
            self.cs={k:int(model.scalar("qwen3-tts.codec."+k+"_id")) for k in ("pad","bos","eos","think","nothink","think_bos","think_eos")}
            self.ts={k:int(model.scalar("qwen3-tts.text.tts_"+k+"_id")) for k in ("pad","bos","eos")}
            self.special={k:self.project([v])[0] for k,v in self.ts.items()}
            names=model.strings("qwen3-tts.codec.language_names")
            ids=model.numbers("qwen3-tts.codec.language_ids")
            if len(names)!=len(ids): raise ValueError("language table extent")
            self.languages=dict(zip((name.lower() for name in names),ids))
            self.capacity=capacity
            self.prefix_language=None;self.prefix_count=0
            self.prefix_embeddings={}
            # Session-only bounded cache of immutable projected text tails.
            self.prompt_cache=OrderedDict();self.prompt_cache_bytes=0
            self.projected_role=self.project([int(model.scalar("qwen3-tts.text.im_start_id"))]+self.bpe.encode("assistant\n"))
            if self.projected_role.shape[0]!=3: raise ValueError("unexpected Qwen role tokenization")
            self.native_predictor=native_predictor
            if not defer: self.finish_startup()
        except BaseException:
            self.stack.close();raise
    def finish_startup(self):
        if self.native_predictor:
            tables=[self.bridge(table[:self.pred.vocab]) for table in self.tables[:15]]
            self.pred.configure_predictor(tables)
            self.validate_predictor()
    def project(self,ids):
        def execute():
            x=self.model.tensor("talker.text_embd.weight",ids)
            h=x@self.text1.T+self.text1b
            h=h/(1+np.exp(-np.clip(h,-80,80)))
            return (h@self.text2.T+self.text2b).astype(np.float32)
        if self.text_memo is None: return execute()
        return self.text_memo.compute(np.asarray(ids,dtype="<u4"),(len(ids),self.text2.shape[0]),execute)
    def prompt(self,text,language):
        ids=self.bpe.encode(text)
        if not ids: raise ValueError("empty text")
        c=self.cs;t=self.special;table=self.tables[0]
        if language not in self.prefix_embeddings:
            prefix=[c["nothink"],c["think_bos"],c["think_eos"]] if language=="auto" else [c["think"],c["think_bos"],self.languages[language],c["think_eos"]]
            rows=list(self.projected_role)
            rows.extend(t["pad"]+table[i] for i in prefix)
            rows.extend((t["pad"]+self.voice,t["bos"]+table[c["pad"]]))
            self.prefix_embeddings[language]=tuple(rows)
        rows=self.prefix_embeddings[language]
        key=tuple(ids)
        self.prompt_cache_hit=key in self.prompt_cache
        if self.prompt_cache_hit:
            tail=self.prompt_cache[key];self.prompt_cache.move_to_end(key)
        else:
            tail=list(self.project(ids)+table[c["pad"]])
            tail.extend((t["eos"]+table[c["pad"]],t["pad"]+table[c["bos"]]))
            tail=np.asarray(tail,dtype=np.float32);tail.flags.writeable=False
            size=tail.nbytes+len(key)*40
            if size<=8*1024*1024:
                while self.prompt_cache and (len(self.prompt_cache)>=128 or self.prompt_cache_bytes+size>8*1024*1024):
                    old_key,old=self.prompt_cache.popitem(last=False)
                    self.prompt_cache_bytes-=old.nbytes+len(old_key)*40
                self.prompt_cache[key]=tail;self.prompt_cache_bytes+=size
        return rows,tail
    def bridge(self,x):
        return x if self.mtp is None else (x@self.mtp.T+self.mtpb).astype(np.float32)
    @staticmethod
    def sample(scores,rng,temp=.9,topk=50,repeat=None):
        z=scores.astype(np.float64).copy()
        if repeat:
            for k in set(repeat):
                z[k]=z[k]/1.05 if z[k]>0 else z[k]*1.05
        if temp<=0: return int(z.argmax())
        indices=np.argpartition(z,-min(topk,len(z)))[-min(topk,len(z)):]
        p=np.exp((z[indices]-z[indices].max())/temp);p/=p.sum()
        return int(rng.choice(indices,p=p))
    def validate_predictor(self):
        # Compare the native controller against independent host orchestration
        # with the same stable top-k ordering and supplied uniform draws.
        h=np.sin(np.arange(self.talker.d,dtype=np.float32)*.017)*.15
        for temp in (0.,.9):
            uniforms=np.random.default_rng(5080).random(15)
            first=19
            self.pred.reset();self.pred.prefill(self.bridge(h));code=first
            expected=[]
            for g in range(15):
                logits=self.pred.logits(self.bridge(self.tables[g][code]),g).astype(np.float64)
                ids=np.lexsort((np.arange(len(logits)),-logits))[:50]
                if temp==0: code=int(ids[0])
                else:
                    p=np.exp((logits[ids]-logits[ids[0]])/temp)
                    j=min(int(np.searchsorted(np.cumsum(p),uniforms[g]*p.sum(),side="right")),len(ids)-1)
                    code=int(ids[j])
                expected.append(code)
            actual=self.pred.predictor_frame(self.bridge(h),first,uniforms,temp)
            if actual!=expected: raise RuntimeError("native predictor frame sampling parity")
        print("qwen_native_predictor_validated=yes greedy_and_topk=yes",flush=True)
    def generate(self,text,language="english",max_frames=128,seed=42,min_frames=0,on_frame=None):
        if not 0<=min_frames<=max_frames: raise ValueError("generation frame bounds")
        start=time.perf_counter();prefix,prompt=self.prompt(text,language)
        prompt_build_ms=(time.perf_counter()-start)*1000
        prefill_start=time.perf_counter();predictor_ms=talker_ms=delivery_ms=0.
        if len(prefix)+len(prompt)+max_frames>self.capacity: raise ValueError("talker context capacity")
        first=None;stop="limit"
        if self.prefix_language!=language:
            self.talker.reset()
            self.talker.prefill_batch(prefix)
            self.talker.mark_prefix();self.prefix_language=language;self.prefix_count=len(prefix)
        else: self.talker.restore_prefix()
        rng=np.random.default_rng(seed);frames=[];seen=[]
        h,scores=self.talker.prefill_batch(prompt,final=True)
        prefill_ms=(time.perf_counter()-prefill_start)*1000
        for i in range(max_frames):
            eos=self.cs["eos"];eos_score=float(scores[eos]);scores[2048:]=-np.inf;scores[eos]=eos_score if i>=min_frames else -np.inf
            c0=self.sample(scores,rng,repeat=seen)
            if c0==eos:
                stop="eos";break
            if not 0<=c0<2048: raise RuntimeError("reserved acoustic code selected")
            seen.append(c0);codes=[c0]
            predictor_start=time.perf_counter()
            if self.native_predictor:
                codes.extend(self.pred.predictor_frame(self.bridge(h),c0,rng.random(15)))
            else:
                self.pred.reset()
                self.pred.prefill(self.bridge(h))
                p=self.pred.logits(self.bridge(self.tables[0][c0]),0)
                for g in range(15):
                    code=self.sample(p,rng);codes.append(code)
                    if g<14: p=self.pred.logits(self.bridge(self.tables[g+1][code]),g+1)
            predictor_ms+=(time.perf_counter()-predictor_start)*1000
            frames.append(codes)
            if first is None: first=(time.perf_counter()-start)*1000
            if on_frame is not None:
                delivery_start=time.perf_counter();on_frame(frames)
                delivery_ms+=(time.perf_counter()-delivery_start)*1000
            talker_start=time.perf_counter()
            next_x=self.special["pad"].copy()
            for g,code in enumerate(codes): next_x+=self.tables[g][code]
            h,scores=self.talker.step(next_x)
            talker_ms+=(time.perf_counter()-talker_start)*1000
        return np.asarray(frames,dtype=np.int32).reshape(-1,16),dict(first_code_ms=first or 0,
            acoustic_ms=(time.perf_counter()-start)*1000,prompt_build_ms=prompt_build_ms,prompt_cache_hit=self.prompt_cache_hit,
            prefill_ms=prefill_ms,predictor_ms=predictor_ms,talker_ms=talker_ms,delivery_ms=delivery_ms,stop=stop)
    def close(self): self.stack.close()
    def __enter__(self): return self
    def __exit__(self,*args): self.close()


class CodecProcess:
    def __init__(self,command,magic,input_count,output_count,log,defer=False,storage_workers=None,dac_profile=None,fingerprints=None):
        self.input_count=input_count;self.output_count=output_count
        self.log=log.open("wb")
        self.magic=magic;self.deferred=defer;self.name=log.stem;self.started=time.perf_counter()
        try:
            env=child_env(defer,storage_workers)
            env.pop("ROOTS_AUDIO_DAC_PROFILE",None)
            digest=fingerprints.digest if fingerprints is not None else file_digest
            parts=[digest(pathlib.Path(x)) if isinstance(x,pathlib.Path) and x.is_file() else str(x) for x in command]
            env["ROOTS_RAX_AUDIO_IDENTITY"]=hashlib.sha256(json.dumps(["RAX_AUDIO_GRAPH_V1",parts],sort_keys=True).encode()).hexdigest()
            if dac_profile is not None: env["ROOTS_AUDIO_DAC_PROFILE"]=str(dac_profile.resolve())
            self.proc=subprocess.Popen([str(x) for x in command],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,env=env)
        except BaseException:
            self.log.close();raise
        if not defer:
            try: self.await_ready()
            except BaseException:
                self.close();raise
    startup_handshake=Recurrent.startup_handshake
    await_loaded=Recurrent.await_loaded
    await_ready=Recurrent.await_ready
    def operation_snapshot(self):
        if not hasattr(self,"operation_telemetry"):
            self.operation_telemetry=b"qwen_host_operation_telemetry=v1" in pathlib.Path(self.log.name).read_bytes()
        if not self.operation_telemetry: return None
        self.proc.stdin.write(b"I");self.proc.stdin.flush()
        if read_exact(self.proc.stdout,1)!=b"K": raise RuntimeError("native codec operation telemetry")
        return host_operation_stats(read_exact(self.proc.stdout,64))
    def run_shared(self,values,valid):
        if self.magic!=b"RQS1" or not 1<=valid<=self.input_count//16: raise ValueError("shared audio extent")
        x=np.asarray(values,dtype="<f4").reshape(self.input_count)
        self.proc.stdin.write(b"S"+struct.pack("<I",valid)+x.tobytes());self.proc.stdin.flush()
        if read_exact(self.proc.stdout,1)!=b"K": raise RuntimeError("shared codec response")
        rows,codec_ms,dac_ms=struct.unpack("<Idd",read_exact(self.proc.stdout,20))
        if not valid<=rows<=self.input_count//16: raise RuntimeError("shared DAC response shape")
        pcm=np.frombuffer(read_exact(self.proc.stdout,valid*1920*4),dtype="<f4").copy()
        return pcm,dict(codec_graph_ms=codec_ms,dac_graph_ms=dac_ms,codec_calls=1,dac_rows=rows)
    def run(self,values):
        x=np.asarray(values,dtype="<f4").reshape(self.input_count)
        self.proc.stdin.write(b"S"+x.tobytes());self.proc.stdin.flush()
        if read_exact(self.proc.stdout,1)!=b"K": raise RuntimeError("codec session response")
        return np.frombuffer(read_exact(self.proc.stdout,self.output_count*4),dtype="<f4").copy()
    close=Recurrent.close
    __enter__=Recurrent.__enter__
    __exit__=Recurrent.__exit__

def file_digest(path):
    h=hashlib.sha256()
    with pathlib.Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def host_operation_stats(raw):
    keys=("lookups","hits","bytes","slots","restored","saved","tensors","budget")
    return dict(zip(keys,struct.unpack("<8Q",raw)),compiled=1,projections=0,memo_projections=0,fallbacks=0,route="exact_host_operation")

class NativeTextOperationCache:
    # Same native RAX operation record store as the codec/DAC adapter; only
    # the existing CPU text projection callback differs.
    def __init__(self,exe,model,work,budget):
        digest=model.fingerprints.digest if model.fingerprints is not None else file_digest
        config=getattr(np.__config__,"CONFIG",None)
        if config is None:
            config={k:v for k,v in vars(np.__config__).items() if k.endswith("_info")}
        try:
            features=np._core._multiarray_umath.__cpu_features__
        except AttributeError:
            features=getattr(np.core._multiarray_umath,"__cpu_features__",{})
        identity=hashlib.sha256(json.dumps(["RAX_TEXT_PROJECTION_V1",digest(model.path),digest(pathlib.Path(__file__)),
            digest(exe),np.__version__,config,features,platform.machine(),platform.processor(),
            [os.environ.get(k) for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","MKL_CBWR")]],
            sort_keys=True,default=str).encode()).hexdigest()
        root=os.environ.get("ROOTS_RAX_PERSIST_DIR")
        if not root or root=="0":
            local=os.environ.get("LOCALAPPDATA")
            root=pathlib.Path(local)/"Roots"/"RaxModelCache"/"v1" if local else work/"rax-operation-cache"
        directory=pathlib.Path(root)/"audio-text-v1"/identity
        self.log=(work/"text-operation.log").open("wb")
        try:
            self.proc=subprocess.Popen([str(exe),str(directory),identity,str(budget)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log)
        except BaseException:
            self.log.close();raise
        try:
            if read_exact(self.proc.stdout,4)!=b"ROM1": raise RuntimeError("native text cache readiness")
        except BaseException:
            self.close();raise
    def compute(self,values,shape,execute):
        x=np.asarray(values,dtype="<u4").reshape(-1);ny=int(np.prod(shape))
        if not len(x) or not ny: return execute()
        self.proc.stdin.write(b"L"+struct.pack("<II",len(x),ny)+x.tobytes());self.proc.stdin.flush()
        reply=read_exact(self.proc.stdout,1)
        if reply==b"H":
            y=np.frombuffer(read_exact(self.proc.stdout,ny*4),dtype="<f4").copy().reshape(shape)
            if not np.isfinite(y).all(): raise RuntimeError("invalid text projection cache result")
            return y
        if reply!=b"M": raise RuntimeError("native text cache lookup")
        y=np.asarray(execute(),dtype="<f4").reshape(shape)
        if not np.isfinite(y).all(): raise RuntimeError("invalid text projection")
        self.proc.stdin.write(b"S"+y.tobytes());self.proc.stdin.flush()
        if read_exact(self.proc.stdout,1)!=b"K": raise RuntimeError("native text cache save")
        return y
    def operation_snapshot(self):
        self.proc.stdin.write(b"I");self.proc.stdin.flush()
        if read_exact(self.proc.stdout,1)!=b"K": raise RuntimeError("native text cache telemetry")
        return host_operation_stats(read_exact(self.proc.stdout,64))
    close=Recurrent.close
    __enter__=Recurrent.__enter__
    __exit__=Recurrent.__exit__

def cached_codec_plans(codec,work,frames,fingerprints=None):
    import json
    import concurrent.futures
    # Only deterministic model data and synthetic validation activations are
    # cached here. No reference recording, voice embedding, or request text.
    inputs=[codec,ROOT/"tests/prepare-qwen-native-stack.py",
            ROOT/"tests/prepare-qwen-native-dac.py",ROOT/"native/memory-fabric/audio-model-ranges.py"]
    digest=fingerprints.digest if fingerprints is not None else file_digest
    identity={"version":1,"frames":frames,"numpy":np.__version__,
              "sha256":fingerprints.many(inputs) if fingerprints is not None else [digest(p) for p in inputs]}
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    folder=work/"codec-cache"/key
    folder.mkdir(parents=True,exist_ok=True)
    def prepare_one(name,script,args):
        target=folder/(name+".bin");manifest=folder/(name+".json")
        try:
            saved=json.loads(manifest.read_text(encoding="utf-8"))
            if saved=={"size":target.stat().st_size,"sha256":digest(target)}:
                print("qwen_tts_plan_cache_hit="+name,flush=True)
                return target
        except (OSError,ValueError,KeyError): pass
        print("qwen_tts_plan_started="+name,flush=True)
        with tempfile.TemporaryDirectory(prefix=name+"-",dir=folder) as tmp:
            tmp=pathlib.Path(tmp)
            output=tmp/"fixture.bin"
            env=dict(os.environ,OPENBLAS_NUM_THREADS="4",MKL_NUM_THREADS="4",OMP_NUM_THREADS="4")
            with (work/(name+".log")).open("wb") as log:
                result=subprocess.run([sys.executable,str(ROOT/script),"--model",str(codec),
                    *args,"--rows",str(frames),"--output",str(output)],stdout=log,stderr=subprocess.STDOUT,env=env)
            if result.returncode:
                print(f"qwen_tts_plan_failed={name} exit={result.returncode}",flush=True)
                result.check_returncode()
            saved={"size":output.stat().st_size,"sha256":digest(output)}
            if not saved["size"]: raise RuntimeError("empty codec plan")
            sidecar=tmp/"identity.json";sidecar.write_text(json.dumps(saved),encoding="utf-8")
            os.replace(output,target);os.replace(sidecar,manifest)
        print("qwen_tts_plan_ready="+name,flush=True)
        return target
    # Independent reference programs can prepare simultaneously; limit each
    # NumPy BLAS process to avoid exhausting all host cores.
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        a=pool.submit(prepare_one,"codec-plan","tests/prepare-qwen-native-stack.py",["--stack","codec","--codes"])
        b=pool.submit(prepare_one,"dac-plan","tests/prepare-qwen-native-dac.py",["--upsample"])
        return a.result(),b.result()

class TTS:
    def __init__(self,build,model,codec,voice,work,frames,native_predictor=False,parallel_startup=True,fingerprints=None,recalibrate_dac=False,shared_stream=False,stream_first=1,stream_chunk=8):
        self.work=work;self.frames=frames;self.shared_stream=shared_stream;self.stack=contextlib.ExitStack()
        try:
            total_workers=int(os.environ.get("ROOTS_AUDIO_STORAGE_THREADS") or 4)
            if not 1<=total_workers<=8: raise ValueError("storage thread budget")
            workers=max(1,total_workers//3) if parallel_startup else total_workers
            print(f"qwen_startup_parallel={'yes' if parallel_startup else 'no'} storage_workers_per_model={workers}",flush=True)
            load_start=time.perf_counter()
            def start_acoustic():
                print("qwen_tts_startup_stage=acoustic",flush=True)
                text_memo=None
                memo_exe=build/"roots-rax-operation-cache.exe"
                host_budget=int(os.environ.get("ROOTS_RAX_HOST_OPERATION_MEMO_MIB") or 64)
                if host_budget<0: raise ValueError("host operation memo budget")
                if os.environ.get("ROOTS_RAX_OPERATION_MEMO_MIB")!="0" and host_budget and memo_exe.is_file():
                    text_memo=self.stack.enter_context(NativeTextOperationCache(memo_exe,model,work,host_budget))
                return self.stack.enter_context(Acoustic(build/"roots-qwen-native-recurrent.exe",model,voice,work,
                    native_predictor=native_predictor,defer=parallel_startup,storage_workers=workers,text_memo=text_memo))
            def start_plans():
                print("qwen_tts_startup_stage=codec_plans",flush=True)
                return cached_codec_plans(codec,work,frames,fingerprints)
            if parallel_startup:
                # Preparation owns only its independent codec file and cache.
                # Acoustic workers and host tokenizer load while it runs.
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    plans=pool.submit(start_plans)
                    self.acoustic=start_acoustic()
                    cp,dp=plans.result()
            else:
                self.acoustic=start_acoustic();cp,dp=start_plans()
            print("qwen_tts_startup_stage=codec_graph",flush=True)
            if shared_stream:
                # Right-size the first and subsequent prefix shapes. All
                # shapes are built from the same cached full DAC fixture.
                buckets=sorted({min(frames,stream_first+i*stream_chunk) for i in range(4)}-{frames})
                dac_profile=None
                if not recalibrate_dac:
                    digest=fingerprints.digest if fingerprints is not None else file_digest
                    key=hashlib.sha256((digest(dp)+digest(build/"roots-qwen-native-stack-check.exe")).encode()).hexdigest()
                    dac_profile=dp.parent/("shared-dac-route-"+key+".txt")
                self.codec=self.stack.enter_context(CodecProcess(
                    [build/"roots-qwen-native-stack-check.exe",codec,cp,"2","--serve-shared-dac",dp,*buckets],
                    b"RQS1",frames*16,frames*1920,work/"codec-dac-shared.log",parallel_startup,workers,dac_profile,fingerprints))
                stages=(self.acoustic.talker,self.acoustic.pred,self.codec)
                print(f"qwen_shared_codec_dac=yes prefix_shapes={buckets+[frames]}",flush=True)
            else:
                self.codec=self.stack.enter_context(CodecProcess([build/"roots-qwen-native-stack-check.exe",codec,cp,"2","--serve"],b"RQC1",frames*16,frames*1024,work/"codec.log",parallel_startup,workers,fingerprints=fingerprints))
                print("qwen_tts_startup_stage=dac_graph",flush=True)
                dac_profile=None
                if not recalibrate_dac:
                    digest=fingerprints.digest if fingerprints is not None else file_digest
                    key=hashlib.sha256((digest(dp)+digest(build/"roots-tensor-audio-cuda-check.exe")).encode()).hexdigest()
                    dac_profile=dp.parent/("dac-route-"+key+".txt")
                self.dac=self.stack.enter_context(CodecProcess([build/"roots-tensor-audio-cuda-check.exe","--dac-fixture",dp,"2","--serve"],b"RQD1",frames*1024,frames*1920,work/"dac.log",parallel_startup,workers,dac_profile,fingerprints))
                stages=(self.acoustic.talker,self.acoustic.pred,self.codec,self.dac)
            if parallel_startup:
                for stage in stages: stage.await_loaded()
                print(f"qwen_startup_all_loaded=yes elapsed_ms={(time.perf_counter()-load_start)*1000:.3f}",flush=True)
                # Avoid concurrent GPU calibration corrupting route timing.
                for stage in stages: stage.await_ready()
                self.acoustic.finish_startup()
            self.requests=0
            # Real text passes through every component before readiness.
            print("qwen_tts_startup_stage=warm_utterance",flush=True)
            warm,stats=self.synthesize("Hello.",seed=3,warmup=True)
            if not len(warm) or not np.isfinite(warm).all() or np.max(np.abs(warm))<1e-7:
                raise RuntimeError("end-to-end warmup failed")
            self.requests=0
        except BaseException:
            self.stack.close();raise
    def synthesize(self,text,seed=42,warmup=False,language="english"):
        start=time.perf_counter()
        # Force two acoustic frames only for startup qualification. Every
        # predictor head and a subsequent talker decode must execute.
        # Normal requests keep the original EOS policy.
        limit=min(2,self.frames) if warmup else self.frames
        codes,stats=self.acoustic.generate(text,max_frames=limit,seed=seed,min_frames=limit if warmup else 0,language=language)
        if not len(codes): raise RuntimeError("no acoustic frames generated")
        mid=time.perf_counter()
        timing=dict(codec_graph_ms=0.,dac_graph_ms=0.,codec_calls=0,dac_rows=0)
        pcm=self.decode_prefix(codes,timing)
        stats.update(timing)
        if not np.isfinite(pcm).all() or not len(pcm) or np.max(np.abs(pcm))<1e-7:
            raise RuntimeError("invalid synthesized waveform")
        self.requests+=1
        stats.update(frames=len(codes),codec_ms=(time.perf_counter()-mid)*1000,
                     total_ms=(time.perf_counter()-start)*1000,
                     audio_seconds=len(pcm)/24000)
        return pcm,stats
    def decode_prefix(self,codes,timing=None):
        n=len(codes)
        if not 1<=n<=self.frames: raise ValueError("codec prefix frame bounds")
        padded=np.zeros((self.frames,16),dtype=np.float32)
        padded[:n]=codes
        if self.shared_stream:
            pcm,measured=self.codec.run_shared(padded,n)
        else:
            codec_start=time.perf_counter();latent=self.codec.run(padded)
            dac_start=time.perf_counter();pcm=self.dac.run(latent)[:n*1920].copy()
            measured=dict(codec_graph_ms=(dac_start-codec_start)*1000,
                          dac_graph_ms=(time.perf_counter()-dac_start)*1000,codec_calls=1,dac_rows=self.frames)
        if timing is not None:
            for key,value in measured.items(): timing[key]=timing.get(key,0)+value
        if not np.isfinite(pcm).all(): raise RuntimeError("nonfinite PCM")
        return pcm
    def qualify_stream(self,chunk_frames=4,first_frames=None,overlap=False):
        first_frames=chunk_frames if first_frames is None else first_frames
        if not 1<=chunk_frames<=self.frames or not 1<=first_frames<=self.frames: raise ValueError("stream chunk frame bounds")
        # Qualify prefix causality of the actual resident codec/DAC route.
        # This bounded replay route is deliberately not a stateful codec.
        rng=np.random.default_rng(5080)
        max_error=0.
        for _ in range(2):
            codes=rng.integers(0,2048,(self.frames,16),dtype=np.int32)
            full=self.decode_prefix(codes)
            boundaries=set(range(first_frames,self.frames,chunk_frames))
            if self.shared_stream:
                boundaries.update(min(self.frames,n+1) for n in tuple(boundaries))
                boundaries.add(max(1,self.frames-1))
            for n in sorted(boundaries):
                partial=self.decode_prefix(codes[:n])
                error=float(np.max(np.abs(partial-full[:len(partial)])))
                max_error=max(max_error,error)
                if not np.allclose(partial,full[:len(partial)],rtol=2e-4,atol=2e-4):
                    raise RuntimeError("codec prefix causality qualification failed")
        self.stream_chunk=chunk_frames;self.stream_first=first_frames;self.stream_overlap=overlap
        print(f"qwen_stream_prefix_validated=yes chunk_frames={chunk_frames} max_abs={max_error:.8g}",flush=True)
        print(f"qwen_stream_schedule first_frames={first_frames} steady_frames={chunk_frames} overlap={'yes' if overlap else 'no'}",flush=True)
    def synthesize_stream(self,text,sink,seed=42,language="english"):
        if not hasattr(self,"stream_chunk"): raise RuntimeError("stream route not qualified")
        start=time.perf_counter();first_pcm=None;submitted=0;codec_ms=0.;parts=[]
        pending=None
        decode_timing=dict(codec_graph_ms=0.,dac_graph_ms=0.,codec_calls=0,dac_rows=0)
        # Keep a single in-flight codec/DAC job. Separate native processes
        # own their graphs; only this worker touches the codec pipes. The
        # talker can progress while it runs, but the next chunk must retire
        # the previous job before reusing the decoder.
        with contextlib.ExitStack() as stack:
            pool=stack.enter_context(concurrent.futures.ThreadPoolExecutor(max_workers=1)) if self.stream_overlap else None
            def decode_and_send(snapshot,previous):
                nonlocal first_pcm,codec_ms
                t=time.perf_counter()
                pcm=self.decode_prefix(snapshot,decode_timing)[previous*1920:]
                codec_ms+=(time.perf_counter()-t)*1000
                if first_pcm is None: first_pcm=(time.perf_counter()-start)*1000
                sink(pcm);parts.append(pcm)
            def deliver(frames,final=False):
                nonlocal submitted,pending
                n=len(frames)
                threshold=self.stream_first if submitted==0 else self.stream_chunk
                if n==submitted or (not final and n-submitted<threshold): return
                if pending is not None: pending.result();pending=None
                snapshot=np.asarray(frames,dtype=np.int32).copy()
                previous=submitted;submitted=n
                if pool is None: decode_and_send(snapshot,previous)
                else: pending=pool.submit(decode_and_send,snapshot,previous)
            codes,stats=self.acoustic.generate(text,max_frames=self.frames,seed=seed,on_frame=deliver,language=language)
            if not len(codes): raise RuntimeError("no acoustic frames generated")
            deliver(codes,final=True)
            if pending is not None: pending.result()
        pcm=np.concatenate(parts)
        self.requests+=1
        stats.update(decode_timing)
        stats.update(frames=len(codes),codec_ms=codec_ms,total_ms=(time.perf_counter()-start)*1000,
                     first_pcm_ms=first_pcm,audio_seconds=len(pcm)/24000,chunks=len(parts))
        return pcm,stats
    def close(self): self.stack.close()
    __enter__=Recurrent.__enter__
    __exit__=Recurrent.__exit__

def write_wav(path,pcm):
    import wave
    path.parent.mkdir(parents=True,exist_ok=True)
    with wave.open(str(path),"wb") as out:
        out.setnchannels(1);out.setsampwidth(2);out.setframerate(24000)
        out.writeframes(np.round(np.clip(pcm,-1,1)*32767).astype("<i2").tobytes())

def cached_voice(a,fingerprints=None):
    if a.voice:
        return np.fromfile(a.voice,dtype="<f4")
    # A content-addressed local cache. Include the checkpoint and the
    # native extractor build so model or implementation changes invalidate it.
    paths=(a.model,a.reference,a.build/"roots-tensor-audio-cuda-check.exe",
           ROOT/"tests/prepare-qwen-native-speaker.py")
    hashes=fingerprints.many(paths) if fingerprints is not None else [file_digest(p) for p in paths]
    h=hashlib.sha256(("roots-qwen-speaker-v2:"+":".join(hashes)).encode())
    cache=a.work/"voice-cache";cache.mkdir(exist_ok=True)
    target=cache/(h.hexdigest()+".f32")
    if target.is_file():
        v=np.fromfile(target,dtype="<f4")
        if v.size==1024 and np.isfinite(v).all():
            print("qwen_voice_cache_hit=yes",flush=True)
            return v
    with tempfile.TemporaryDirectory(prefix="voice-",dir=a.work) as name:
        folder=pathlib.Path(name);fixture=folder/"speaker.bin";embedding=folder/"speaker.f32"
        with (a.work/"speaker-preparation.log").open("wb") as log:
            subprocess.run([sys.executable,str(ROOT/"tests/prepare-qwen-native-speaker.py"),
                "--model",str(a.model),"--reference",str(a.reference),"--output",str(fixture)],
                check=True,stdout=log,stderr=subprocess.STDOUT)
        with (a.work/"speaker-extraction.log").open("wb") as log:
            subprocess.run([str(a.build/"roots-tensor-audio-cuda-check.exe"),"--speaker-fixture",str(fixture),"2",str(embedding)],
                check=True,stdout=log,stderr=subprocess.STDOUT)
        v=np.fromfile(embedding,dtype="<f4")
        if v.size!=1024 or not np.isfinite(v).all(): raise RuntimeError("invalid native speaker cache")
        os.replace(embedding,target)
    print("qwen_voice_cache_hit=no extraction_runs=1",flush=True)
    return v

def operation_report(engine,previous=None):
    current={}
    stages=[("talker",engine.acoustic.talker),("code_pred",engine.acoustic.pred),
            ("text_projection",engine.acoustic.text_memo)]
    if engine.shared_stream: stages.append(("codec_dac",engine.codec))
    else: stages.extend((("codec",engine.codec),("dac",engine.dac)))
    for name,worker in stages:
        stats=worker.operation_snapshot() if worker is not None else None
        current[name]=stats
        if stats is None:
            if previous is None:
                status="disabled" if worker is None and (os.environ.get("ROOTS_RAX_OPERATION_MEMO_MIB")=="0" or os.environ.get("ROOTS_RAX_HOST_OPERATION_MEMO_MIB")=="0") else "worker_rebuild_required"
                print(f"roots_audio_rax_cache stage={name} status={status}",flush=True)
            continue
        status=("not_compiled" if not stats["compiled"] else "disabled" if not stats["budget"] else
                "no_eligible_tensors" if not stats["tensors"] and not stats.get("route") else "active")
        base=(previous or {}).get(name)
        delta={k:stats[k]-base[k] if base is not None else 0
               for k in ("lookups","hits","projections","memo_projections","fallbacks")}
        misses=delta["lookups"]-delta["hits"]
        rate=100*delta["hits"]/delta["lookups"] if delta["lookups"] else 0.
        print(f"roots_audio_rax_cache stage={name} status={status} route={stats.get('route','exact_gpu_projection')} phase={'startup' if previous is None else 'request'} "
              f"budget_bytes={stats['budget']} bytes={stats['bytes']} tensors={stats['tensors']} "
              f"rax_projections={delta['projections']} memo_projections={delta['memo_projections']} "
              f"fallbacks={delta['fallbacks']} lookups={delta['lookups']} hits={delta['hits']} "
              f"misses={misses} hit_pct={rate:.2f} total_lookups={stats['lookups']} total_hits={stats['hits']} "
              f"slots={stats.get('slots',0)} restored_records={stats.get('restored',0)} saved_records={stats.get('saved',0)}",flush=True)
    return current

def native_channel(engine,output,shared_pcm=None):
    # Only this private pipe carries audio, never diagnostics. Header:
    # RQA1, then S + <u32 text bytes,u32 language bytes,u32 seed,u8 stream>
    # and UTF-8 payload; replies P + u32 samples + f32le, D, or E.
    operation_previous=operation_report(engine)
    output.write(b"RQA2" if shared_pcm is not None else b"RQA1");output.flush()
    source=sys.stdin.buffer
    while True:
        command=source.read(1)
        if command in (b"",b"Q"): return
        if command!=b"S": raise RuntimeError("invalid native channel command")
        n,l,seed,stream=struct.unpack("<IIIB",read_exact(source,13))
        if not 1<=n<=4096 or l>64 or stream not in (0,1): raise RuntimeError("native channel bounds")
        text=read_exact(source,n).decode("utf-8")
        language=read_exact(source,l).decode("utf-8") if l else "english"
        # Reject unsupported input before mutating any recurrent state.
        acoustic=engine.acoustic
        if not text.strip() or (language!="auto" and language not in acoustic.languages):
            output.write(b"I");output.flush();continue
        tokens=acoustic.bpe.encode(text)
        prefix_count=8 if language=="auto" else 9
        if not tokens or prefix_count+len(tokens)+2+engine.frames>acoustic.capacity:
            output.write(b"I");output.flush();continue
        if shared_pcm is not None: shared_pcm.begin()
        def sink(samples):
            pcm=np.asarray(samples,dtype="<f4").reshape(-1)
            if not len(pcm) or len(pcm)>engine.frames*1920 or not np.isfinite(pcm).all():
                raise RuntimeError("native channel PCM bounds")
            if shared_pcm is not None: shared_pcm.publish(output,pcm.tobytes())
            else:
                output.write(b"P"+struct.pack("<I",len(pcm)));output.write(pcm.tobytes());output.flush()
        try:
            if stream: _,stats=engine.synthesize_stream(text,sink,seed=seed,language=language)
            else:
                pcm,stats=engine.synthesize(text,seed=seed,language=language)
                sink(pcm)
            # Write a single stage record before releasing the request to the HTTP host.
            # Timings include native channel waits; overlapping stages are not additive.
            fields=' '.join(f'{k}={v:.3f}' for k,v in stats.items() if k.endswith('_ms'))
            print(f"roots_native_channel_complete=yes format={'pcm' if stream else 'wav'} frames={stats['frames']} codec_calls={stats['codec_calls']} prompt_cache_hit={'yes' if stats['prompt_cache_hit'] else 'no'} dac_rows={stats['dac_rows']} elapsed_ms={stats['total_ms']:.3f} {fields} stop={stats['stop']}",flush=True)
            operation_previous=operation_report(engine,operation_previous)
            output.write(b"D");output.flush()
        except (BrokenPipeError,EOFError): return
        except Exception as exc:
            print("roots_native_channel_error="+type(exc).__name__,flush=True)
            output.write(b"E");output.flush()
            # Fail closed on an inference error; restarting is explicit.
            return

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build",type=pathlib.Path,required=True,help="directory containing native Release executables")
    p.add_argument("--model",type=pathlib.Path,required=True)
    p.add_argument("--codec",type=pathlib.Path,required=True)
    voice=p.add_mutually_exclusive_group(required=True)
    voice.add_argument("--voice",type=pathlib.Path,help="private native speaker embedding F32")
    voice.add_argument("--reference",type=pathlib.Path,help="local 24 kHz reference WAV; extract and cache at startup")
    p.add_argument("--work",type=pathlib.Path,required=True)
    p.add_argument("--text",default="Hello, welcome to the light.")
    p.add_argument("--frames",type=int,default=16)
    p.add_argument("--output",type=pathlib.Path,help="private WAV output (required outside server mode)")
    p.add_argument("--repeat",type=int,default=2)
    p.add_argument("--native-channel",action="store_true",help=argparse.SUPPRESS)
    p.add_argument("--pcm-map-handle",type=int,help=argparse.SUPPRESS)
    p.add_argument("--serve",action="store_true",help="persistent local HTTP and WebSocket speech server")
    p.add_argument("--port",type=int,default=8086)
    p.add_argument("--stream-chunk-frames",type=int,default=4)
    p.add_argument("--stream-first-frames",type=int,help="independent initial PCM chunk size; defaults to steady chunk size")
    p.add_argument("--stream-overlap",action="store_true",help="experimental bounded codec/acoustic overlap; compare latency and parity")
    p.add_argument("--shared-stream",action="store_true",help="share resident codec/DAC storage and qualify right-sized DAC graphs")
    p.add_argument("--stream-test",action="store_true",help="compare incrementally delivered PCM with full decode")
    p.add_argument("--interactive",action="store_true",help="after warmup, accept one UTF-8 text line per request on stdin")
    p.add_argument("--strict-cache",action="store_true",help="rehash trusted local cache inputs on every launch")
    p.add_argument("--recalibrate-dac",action="store_true",help="benchmark both DAC routes without using saved calibration")
    p.add_argument("--serial-startup",action="store_true",help="disable overlapping model loading for comparison")
    p.add_argument("--native-predictor",action="store_true",help="one native top-k predictor request per frame; alternate deterministic sampling order")
    p.add_argument("--map-read-mib",type=int,choices=range(8,129),default=None,metavar="N")
    p.add_argument("--map-queue-depth",type=int,choices=range(1,33),default=None,metavar="N")
    p.add_argument("--map-io-chunk-kib",type=int,choices=range(4,65537,4),default=None,metavar="N")
    p.add_argument("--storage-threads",type=int,choices=range(1,9),default=None,help="parallel checkpoint read and DMA workers")
    p.add_argument("--stripe-dir",type=pathlib.Path,action="append",default=[],help="existing storage directory; specify 2..8 for reusable RootsMap")
    p.add_argument("--stripe-cache",type=pathlib.Path,help="persistent local map inventory directory")
    a=p.parse_args()
    if a.native_channel and (a.serve or a.stream_test or a.interactive): p.error("native channel is exclusive")
    if a.pcm_map_handle is not None and (not a.native_channel or os.name!="nt" or a.pcm_map_handle<=0): p.error("shared PCM requires private Windows native channel")
    channel_output=None
    if a.native_channel:
        channel_output=sys.stdout.buffer
        sys.stdout=sys.stderr
    if not (a.serve or a.native_channel) and a.output is None: p.error("--output required outside server mode")
    if not 1<=a.port<=65535 or ((a.serve or a.stream_test or a.native_channel) and (not 1<=a.stream_chunk_frames<=a.frames or (a.stream_first_frames is not None and not 1<=a.stream_first_frames<=a.frames))): p.error("port or stream chunk bounds")
    if not 1<=a.frames<=32 or not 1<=a.repeat<=20: p.error("frames 1..32 and repeat 1..20")
    a.work.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    fingerprints=audio_identity.Fingerprints(a.work/"fingerprints",strict=a.strict_cache)
    if a.storage_threads is not None: os.environ["ROOTS_AUDIO_STORAGE_THREADS"]=str(a.storage_threads)
    for option,key in ((a.map_read_mib,"ROOTS_AUDIO_MAP_READ_MIB"),(a.map_queue_depth,"ROOTS_AUDIO_MAP_QUEUE_DEPTH"),(a.map_io_chunk_kib,"ROOTS_AUDIO_MAP_IO_CHUNK_KIB")):
        if option is not None: os.environ[key]=str(option)
    if a.stripe_dir:
        stripe_start=time.perf_counter()
        spec=importlib.util.spec_from_file_location("audio_storage",ROOT/"tests/prepare-audio-storage.py")
        storage=importlib.util.module_from_spec(spec);spec.loader.exec_module(storage)
        prepared=storage.prepare(a.build/"roots-striped-hello.exe",a.stripe_cache or a.work/"storage-cache",
                                 [a.model,a.codec],a.stripe_dir,fingerprints=fingerprints)
        os.environ["ROOTS_AUDIO_ROOTSMAP_DIR"]=str(prepared)
        print(f"qwen_startup_rootsmap_ms={(time.perf_counter()-stripe_start)*1000:.3f}",flush=True)
    stage=time.perf_counter()
    model=Model(a.model,fingerprints,a.work/"metadata-cache")
    print(f"qwen_startup_metadata_ms={(time.perf_counter()-stage)*1000:.3f}",flush=True)
    stage=time.perf_counter()
    voice=cached_voice(a,fingerprints)
    print(f"qwen_startup_voice_ms={(time.perf_counter()-stage)*1000:.3f}",flush=True)
    with TTS(a.build,model,a.codec,voice,a.work,a.frames,native_predictor=a.native_predictor,parallel_startup=not a.serial_startup,
             fingerprints=fingerprints,recalibrate_dac=a.recalibrate_dac,shared_stream=a.shared_stream,
             stream_first=a.stream_first_frames or a.stream_chunk_frames,stream_chunk=a.stream_chunk_frames) as engine:
        print(f"qwen_native_tts_ready=yes warmup_utterances=1 prefix_cached=yes cold_ms={(time.perf_counter()-start)*1000:.3f}",flush=True)
        if a.serve or a.stream_test or a.native_channel:
            engine.qualify_stream(a.stream_chunk_frames,a.stream_first_frames,a.stream_overlap)
        if a.native_channel:
            if a.pcm_map_handle is not None:
                from roots_pcm_channel import SharedPCM
                with SharedPCM(a.pcm_map_handle) as shared_pcm:
                    native_channel(engine,channel_output,shared_pcm)
            else: native_channel(engine,channel_output)
            return
        if a.serve:
            import roots_audio_server
            roots_audio_server.serve(engine,a.port)
            return
        def request(text,number):
            if a.stream_test:
                parts=[]
                pcm,stats=engine.synthesize_stream(text,lambda x:parts.append(x.copy()),seed=42)
                reference,_=engine.synthesize(text,seed=42)
                if pcm.shape!=reference.shape or not np.allclose(pcm,reference,rtol=2e-4,atol=2e-4):
                    raise RuntimeError("streamed request waveform parity")
                print(f"qwen_stream_request_validated=yes chunks={stats['chunks']} first_pcm_ms={stats['first_pcm_ms']:.3f} max_abs={np.max(np.abs(pcm-reference)):.8g}",flush=True)
            else:
                pcm,stats=engine.synthesize(text,seed=42)
            path=a.output if number==1 else a.output.with_name(a.output.stem+f"-{number}"+a.output.suffix)
            write_wav(path,pcm)
            rtf=stats["total_ms"]/1000/stats["audio_seconds"]
            print(f"qwen_native_tts_request=yes index={number} frames={stats['frames']} samples={len(pcm)} "
                  f"rate=24000 elapsed_ms={stats['total_ms']:.3f} first_code_ms={stats['first_code_ms']:.3f} "
                  f"codec_ms={stats['codec_ms']:.3f} rtf={rtf:.4f} stop={stats['stop']}",flush=True)
        if a.interactive:
            for i,line in enumerate(sys.stdin,1):
                if line.strip(): request(line.strip(),i)
        else:
            for i in range(1,a.repeat+1):
                request(a.text if i%2 else "Peace be with you.",i)
        print("qwen_native_tts_session_complete=yes",flush=True)

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print("qwen_tts_error_type="+type(exc).__name__,flush=True)
        raise
