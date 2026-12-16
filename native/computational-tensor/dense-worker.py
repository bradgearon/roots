"""Targeted dense residual experiment using the qualified four-matrix hybrid.
No full model re-encode, no new quantized GGUF, no automated retries."""
import concurrent.futures
import hashlib
import json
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

def link_or_copy(src,dst):
    try:os.link(src,dst)
    except OSError:shutil.copyfile(src,dst)

def manifest(path,lines):
    path.write_text("RWC1 "+str(len(lines))+"\n"+"\n".join(lines)+"\n",encoding="ascii")

def main():
    if sys.platform!="win32" or os.environ.get("RUNNER_NAME","").upper()!="GRASSHOPPAH":
        raise SystemExit("unauthorized worker")
    root=pathlib.Path(os.environ["GITHUB_WORKSPACE"]);workspace=pathlib.Path(os.environ["RUNNER_WORKSPACE"])
    build=workspace/"roots-llama-worker-build";source=root/"native/computational-tensor"
    upstream=pathlib.Path(os.environ.get("ROOTS_LLAMA_SOURCE") or r"U:\llama-roots-stock")
    model=pathlib.Path(os.environ.get("ROOTS_LLAMA_SPARK") or r"R:\models\llm\Spark-X2.6-4B-Q8_0.gguf")
    if not model.is_file() or not (upstream/"include"/"llama.h").is_file():raise SystemExit("local model or pinned source missing")
    env=dict(os.environ);n=int(env.get("GIT_CONFIG_COUNT","0"))
    env.update({f"GIT_CONFIG_KEY_{n}":"safe.directory",f"GIT_CONFIG_VALUE_{n}":upstream.resolve().as_posix(),"GIT_CONFIG_COUNT":str(n+1)})
    cmake=shutil.which("cmake") or r"C:\Program Files\CMake\bin\cmake.exe"
    def run(*args):subprocess.run([str(x) for x in args],cwd=root,env=env,check=True)
    profile={"profile":"whole-model-5bit-2res-feedback2-v1","model_sha256":sha(model),
        "engine":"8642541b255bfb5dc39cd351a178be09013a55d6",
        "source":{n:sha(source/n) for n in ("whole-model-probe.cpp","whole-matrix.h","spark-fixture.py","spark-probe.cpp",
        "row-feedback.h","refine-bench.cpp","refine-format.h","ffn-executable.h","rcp-rvq-assembly.h","resident-graph.h")}}
    # Hash the exact v1 header by undoing the single validation-only change.
    old=b'ffn_require(s.bits==5&&s.corrections==2,"RWM1 preferred rate");'
    new=b'ffn_require(s.bits==5&&(s.corrections==2||s.corrections==64),"RWM1 preferred rate");'
    header=(source/"whole-matrix.h").read_bytes()
    if header.count(new)!=1:raise RuntimeError("unexpected RWM1 validation source")
    profile["source"]["whole-matrix.h"]=hashlib.sha256(header.replace(new,old)).hexdigest()
    profile["source"]["rcp_codec"]=sha(root/"native/memory-fabric/transfer-compression/compression-assembly.h")
    key=hashlib.sha256(json.dumps(profile,sort_keys=True).encode()).hexdigest()[:24]
    cache=workspace/"roots-rct-whole-v1"/key
    quality=workspace/"roots-rct-quality-v1"/key
    if json.loads((cache/"profile.json").read_text())!=profile:raise RuntimeError("v1 cache binding")
    q4=quality/"spark-q4-k-m-q6-ends.gguf"
    qualified=quality/"selected-hybrid.txt";qualified_meta=json.loads((quality/"selected-hybrid.json").read_text())
    rank=source/"spark-quality-rank.txt"
    if qualified_meta["rwm_profile"]!=profile or qualified_meta["q4_sha256"]!=sha(q4) or qualified_meta["rank_sha256"]!=sha(rank) or qualified_meta["manifest_sha256"]!=sha(qualified):
        raise RuntimeError("qualified hybrid binding failed")
    fixed_lines=qualified.read_text().splitlines()
    if fixed_lines[0]!="RQH1 4" or len(fixed_lines)!=5:raise RuntimeError("expected qualified four-matrix hybrid")
    lines=(cache/"selected.txt").read_text().splitlines()
    if lines[0]!="RWC1 217" or len(lines)!=218:raise RuntimeError("v1 selected catalog")
    records={line.split()[-1]:line for line in lines[1:]}
    fixed=[line.split()[1] for line in fixed_lines[1:]]
    ordered=[line.split()[0] for line in rank.read_text().splitlines()]
    if fixed!=ordered[:4]:raise RuntimeError("qualified rank changed")
    upgrades=[name for name in ordered if name not in fixed][:8]
    if len(upgrades)!=8 or len(set(fixed+upgrades))!=12:raise RuntimeError("dense candidate rank")
    for name in fixed+upgrades:
        i=int(records[name].split()[0]);p=cache/f"{i}.rwm"
        if (cache/f"{i}.sha256").read_text().strip()!=sha(p):raise RuntimeError("source archive corrupted")
    run(cmake,"-S",root/"native/roots-llama","-B",build,"-G","Visual Studio 17 2022","-A","x64",
        f"-DROOTS_LLAMA_SOURCE={upstream}","-DROOTS_LLAMA_CUDA=ON","-DROOTS_LLAMA_VMM=ON",
        "-DROOTS_LLAMA_LIVE_GRAPH=ON","-DCMAKE_CUDA_ARCHITECTURES=120","-DROOTS_LLAMA_RCT_PROBE=ON")
    run(cmake,"--build",build,"--config","Release","--target","rct-quality-probe","--parallel","6")
    exe=build/"Release"/"rct-quality-probe.exe"
    dense_profile={"v1":profile,"hybrid_sha256":sha(qualified),"rank_sha256":sha(rank),
        "q4_sha256":qualified_meta["q4_sha256"],"encoder":sha(source/"dense-residual.h"),"format":"RWM1-5bit-dense64-v1"}
    dense_key=hashlib.sha256(json.dumps(dense_profile,sort_keys=True).encode()).hexdigest()[:24]
    dest=workspace/"roots-rct-dense-v1"/dense_key;dest.mkdir(parents=True,exist_ok=True)
    (dest/"profile.json").write_text(json.dumps(dense_profile,sort_keys=True))
    def verified(i):
        try:return (dest/f"{i}.sha256").read_text().strip()==sha(dest/f"{i}.rwm")
        except OSError:return False
    def publish(i,src):
        target=dest/f"{i}.rwm";tmp=dest/f"{i}.rwm.tmp";ht=dest/f"{i}.sha256.tmp"
        shutil.copyfile(src,tmp);ht.write_text(sha(tmp),encoding="ascii")
        os.replace(tmp,target);os.replace(ht,dest/f"{i}.sha256")
    with tempfile.TemporaryDirectory(prefix="roots-rct-dense-",dir=os.environ["RUNNER_TEMP"]) as t:
        temp=pathlib.Path(t);candidate_file=temp/"candidates.txt"
        missing=[name for name in upgrades if not verified(int(records[name].split()[0]))]
        print(f"rct_dense_plan=yes fixed_sparse=4 upgrades=8 reencode_count={len(missing)} q4_cache=reused",flush=True)
        if missing:
            manifest(candidate_file,[records[name] for name in missing])
            run(exe,"dense-capture",model,candidate_file,temp)
            captured=(temp/"selected.txt").read_text().splitlines()
            if captured[0]!=f"RWC1 {len(missing)}" or set(captured[1:])!={records[name] for name in missing}:
                raise RuntimeError("dense calibration coverage")
            def encode(name):
                i=int(records[name].split()[0]);out=temp/f"{i}.rwm"
                run(exe,"dense-encode",model,temp/"selected.txt",i,temp,cache/f"{i}.rwm",out)
                publish(i,out)
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(4,len(missing))) as pool:
                futures=[pool.submit(encode,name) for name in missing]
                try:
                    for f in concurrent.futures.as_completed(futures):f.result()
                except BaseException:
                    for f in futures:f.cancel()
                    raise
        mixed=temp/"mixed";mixed.mkdir()
        for name in fixed+upgrades:
            i=int(records[name].split()[0])
            if name in upgrades and not verified(i):raise RuntimeError("dense archive corrupted")
            link_or_copy((cache if name in fixed else dest)/f"{i}.rwm",mixed/f"{i}.rwm")
        selection=temp/"hybrid.txt";manifest(selection,[records[name] for name in fixed+upgrades])
        result=temp/"result.txt"
        run(exe,"dense-test",model,q4,selection,mixed,result)
        if result.is_file():
            out=result.read_text().splitlines();h=out[0].split();n=int(h[1])
            if h[0]!="RQD1" or int(h[2])!=4 or not 5<=n<=12 or len(out)!=n+1:raise RuntimeError("dense qualification result")
            chosen=[]
            for k,line in enumerate(out[1:]):
                id_,name,quota=line.split();i=int(id_)
                expected_name=(fixed+upgrades)[k]
                if name!=expected_name or i!=int(records[name].split()[0]) or int(quota)!=(2 if k<4 else 64):
                    raise RuntimeError("dense qualification binding")
                p=(cache if k<4 else dest)/f"{i}.rwm"
                chosen.append({"id":i,"name":name,"quota":int(quota),"sha256":sha(p)})
            payload={"profile":dense_profile,"matrices":chosen,"qualified":True}
            tmp=dest/"qualified.tmp";tmp.write_text(json.dumps(payload,sort_keys=True))
            os.replace(tmp,dest/"qualified.json")
            print(f"rct_dense_profile_published=yes matrices={n} fixed=4 dense={n-4} original_hybrid_preserved=yes",flush=True)
        else:print("rct_dense_profile_published=no original_hybrid_preserved=yes",flush=True)

if __name__=="__main__":main()
