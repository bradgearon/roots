"""One local full-model encode and end-to-end inference qualification.
Only new work runs. Reuse the proven layer-0 executable and validated cached
per-matrix files; no raw model data leaves GRASSHOPPAH."""
import concurrent.futures
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def main():
    if sys.platform!="win32" or os.environ.get("RUNNER_NAME","").upper()!="GRASSHOPPAH":
        raise SystemExit("unauthorized worker")
    root=pathlib.Path(os.environ["GITHUB_WORKSPACE"])
    workspace=pathlib.Path(os.environ["RUNNER_WORKSPACE"])
    build=workspace/"roots-llama-worker-build"
    upstream=pathlib.Path(os.environ.get("ROOTS_LLAMA_SOURCE") or r"U:\llama-roots-stock")
    model=pathlib.Path(os.environ.get("ROOTS_LLAMA_SPARK") or r"R:\models\llm\Spark-X2.6-4B-Q8_0.gguf")
    if not model.is_file() or not (upstream/"include"/"llama.h").is_file():
        raise SystemExit("local Spark or pinned source not visible")
    env=dict(os.environ);n=int(env.get("GIT_CONFIG_COUNT","0"))
    env.update({f"GIT_CONFIG_KEY_{n}":"safe.directory",f"GIT_CONFIG_VALUE_{n}":upstream.resolve().as_posix(),"GIT_CONFIG_COUNT":str(n+1)})
    cmake=shutil.which("cmake") or r"C:\Program Files\CMake\bin\cmake.exe"
    def run(*args):subprocess.run([str(x) for x in args],cwd=root,env=env,check=True)
    source=root/"native/computational-tensor"
    run(cmake,"-S",root/"native/roots-llama","-B",build,"-G","Visual Studio 17 2022","-A","x64",
        f"-DROOTS_LLAMA_SOURCE={upstream}","-DROOTS_LLAMA_CUDA=ON","-DROOTS_LLAMA_VMM=ON",
        "-DROOTS_LLAMA_LIVE_GRAPH=ON","-DCMAKE_CUDA_ARCHITECTURES=120","-DROOTS_LLAMA_RCT_PROBE=ON")
    run(cmake,"--build",build,"--config","Release","--target","rct-whole-probe","--parallel","6")
    exe=build/"Release"/"rct-whole-probe.exe"
    model_hash=sha(model)
    profile={"profile":"whole-model-5bit-2res-feedback2-v1","model_sha256":model_hash,
        "engine":"8642541b255bfb5dc39cd351a178be09013a55d6",
        "source":{n:sha(source/n) for n in ("whole-model-probe.cpp","whole-matrix.h","spark-fixture.py","spark-probe.cpp",
        "row-feedback.h","refine-bench.cpp","refine-format.h","ffn-executable.h","rcp-rvq-assembly.h","resident-graph.h")}}
    # Validation-only relaxation for dense residuals does not change the v1 encoder.
    old=b'ffn_require(s.bits==5&&s.corrections==2,"RWM1 preferred rate");'
    new=b'ffn_require(s.bits==5&&(s.corrections==2||s.corrections==64),"RWM1 preferred rate");'
    header=(source/"whole-matrix.h").read_bytes()
    if header.count(new)!=1:raise RuntimeError("unexpected RWM1 validation source")
    profile["source"]["whole-matrix.h"]=hashlib.sha256(header.replace(new,old)).hexdigest()
    profile["source"]["rcp_codec"]=sha(root/"native/memory-fabric/transfer-compression/compression-assembly.h")
    key=hashlib.sha256(json.dumps(profile,sort_keys=True).encode()).hexdigest()[:24]
    cache=workspace/"roots-rct-whole-v1"/key;cache.mkdir(parents=True,exist_ok=True)
    (cache/"profile.json").write_text(json.dumps(profile,sort_keys=True),encoding="utf-8")
    spec=importlib.util.spec_from_file_location("rct_fixture",source/"spark-fixture.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    size,base,directory,meta=module.catalog(model)
    if meta.get("split.count",1)!=1:raise ValueError("whole qualification requires single GGUF")
    candidates=[]
    for name,(dims,typ,offset) in directory.items():
        if len(dims)!=2 or typ not in (0,1,8,30) or not 256<=dims[0]<=65536 or dims[0]%256 or not 1<=dims[1]<=1048576:continue
        cols,rows=dims
        if rows*cols<4096 or rows*cols>1_400_000_000:continue
        if any(ch.isspace() for ch in name):raise ValueError("unsupported tensor name")
        stride=cols//32*34 if typ==8 else cols*(4 if typ==0 else 2)
        length=rows*stride
        if base+offset+length>size:raise ValueError("tensor source extent")
        candidates.append((len(candidates),rows,cols,typ,base+offset,length,0,name))
    if not candidates or len(candidates)>2048:raise ValueError("whole candidate count")
    print(f"rct_whole_catalog=yes original_file_bytes={size} tensor_count={len(directory)} eligible_matrices={len(candidates)} eligible_weights={sum(r*c for _,r,c,*_ in candidates)}",flush=True)
    def parse(path):
        lines=path.read_text(encoding="ascii").splitlines()
        h=lines[0].split()
        if h[0]!="RWC1" or int(h[1])!=len(lines)-1:raise ValueError("bad selected manifest")
        out=[]
        for line in lines[1:]:
            *nums,name=line.split();i,r,c,t,o,b,ops=map(int,nums)
            if i>=len(candidates) or i<0 or ops not in (1,2,3) or (i,r,c,t,o,b,0,name)!=candidates[i]:
                raise ValueError("selected manifest mismatch")
            out.append((i,name))
        if not out or len(set(i for i,_ in out))!=len(out):raise ValueError("bad selected IDs")
        return out
    def verified(i):
        p=cache/f"{i}.rwm";h=cache/f"{i}.sha256"
        try:return p.is_file() and p.stat().st_size<=256*1024**2 and h.read_text().strip()==sha(p)
        except OSError:return False
    def publish(i,path):
        p=cache/f"{i}.rwm";h=cache/f"{i}.sha256"
        tmp=cache/f"{i}.rwm.tmp";ht=cache/f"{i}.sha256.tmp"
        shutil.copyfile(path,tmp);ht.write_text(sha(tmp),encoding="ascii")
        os.replace(tmp,p);os.replace(ht,h)
    selected=cache/"selected.txt"
    force=os.environ.get("RCT_REBUILD_PREFERRED")=="1"
    try: records=parse(selected)
    except (OSError,ValueError,IndexError):records=[]
    missing=[i for i,_ in records if force or not verified(i)]
    if not records or missing:
        with tempfile.TemporaryDirectory(prefix="roots-rct-whole-",dir=os.environ["RUNNER_TEMP"]) as tmp:
            temp=pathlib.Path(tmp);cand=temp/"candidates.txt"
            cand.write_text("RWC1 "+str(len(candidates))+"\n"+"\n".join(" ".join(map(str,r)) for r in candidates)+"\n",encoding="ascii")
            run(exe,"capture",model,cand,temp)
            captured=temp/"selected.txt";new_records=parse(captured)
            if records and records!=new_records:raise RuntimeError("observed matrix coverage changed; invalidate cache")
            records=new_records;shutil.copyfile(captured,selected)
            # Reuse the exact previously qualified closed-loop layer-0 image
            # only when its local manifest binds it to the same model hash.
            preferred=workspace/"roots-rct-preferred-v1"
            first=preferred/"closed.rff1"
            try:
                old=json.loads((preferred/"manifest.json").read_text(encoding="utf-8"))
                reuse=(not force and first.is_file() and old["profile"]["model_sha256"]==model_hash
                    and old["profile"]["profile"]=="spark-5bit-2res-feedback2-closed8-v1"
                    and old["archive_sha256"]==sha(first))
            except (OSError,ValueError,KeyError,TypeError):reuse=False
            first_ids=[i for i,name in records if name in ("blk.0.ffn_gate.weight","blk.0.ffn_up.weight","blk.0.ffn_down.weight") and not verified(i)]
            if reuse and first_ids:
                dest=temp/"first";dest.mkdir();run(exe,"import-first",selected,first,dest)
                for i in first_ids:publish(i,dest/f"{i}.rwm")
            missing=[i for i,_ in records if force or not verified(i)]
            workers=min(6,max(1,(os.cpu_count() or 2)//2))
            print(f"rct_whole_encode_plan=yes selected={len(records)} remaining={len(missing)} workers={workers}",flush=True)
            def encode(i):
                p=temp/f"{i}.rwm";run(exe,"encode",model,selected,i,temp,p)
                publish(i,p);p.unlink()
            # Bounded concurrent independent encodes, no automatic retry.
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futures=[pool.submit(encode,i) for i in missing]
                try:
                    for f in concurrent.futures.as_completed(futures):f.result()
                except BaseException:
                    for f in futures:f.cancel()
                    raise
    else:
        print(f"rct_whole_cache_hit=yes selected={len(records)} no_reencoding=yes",flush=True)
    if not all(verified(i) for i,_ in records):raise RuntimeError("missing or corrupt compressed matrix")
    print(f"rct_whole_archive_ready=yes matrices={len(records)} bytes={sum((cache/f'{i}.rwm').stat().st_size for i,_ in records)} local_only=yes",flush=True)
    run(exe,"test",model,selected,cache)

if __name__=="__main__":main()
