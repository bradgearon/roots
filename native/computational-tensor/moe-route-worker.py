"""Focused owner-only local MoE route capture. No model download/upload."""
import argparse
import ctypes
import os
import pathlib
import runpy
import shutil
import subprocess
import sys
import tempfile

def free_ram():
    class Status(ctypes.Structure):
        _fields_=[("length",ctypes.c_ulong),("load",ctypes.c_ulong)]+[(x,ctypes.c_ulonglong) for x in ("total","available","page_total","page_available","virtual_total","virtual_available","extended")]
    s=Status();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
        raise RuntimeError("physical memory query failed")
    return s.available

def discover(catalog, limit, explicit=None):
    explicit=explicit or os.environ.get("ROOTS_LLAMA_MOE")
    paths=[]
    if explicit:
        paths=[pathlib.Path(explicit)]
    else:
        # Bounded traversal of local model directories first, then R:.
        # Never follow directory links/junctions or inspect non-GGUF contents.
        seen=set();visits=0
        for start in (pathlib.Path(r"R:\models\llm"),pathlib.Path(r"R:\models"),pathlib.Path("R:/")):
            if not start.is_dir():continue
            for parent, dirs, files in os.walk(start,followlinks=False):
                visits+=1
                if visits>2000 or len(paths)>=256:break
                p=pathlib.Path(parent)
                dirs[:]=sorted(d for d in dirs if not d.startswith((".","$")) and not (p/d).is_symlink() and not getattr(p/d,"is_junction",lambda:False)())
                if len(p.relative_to(start).parts)>=5:dirs[:]=[]
                for name in sorted(files):
                    if len(paths)>=256:break
                    f=p/name
                    if f.suffix.lower()!=".gguf" or f.is_symlink():continue
                    key=os.path.normcase(str(f))
                    if key not in seen:seen.add(key);paths.append(f)
            if visits>2000 or len(paths)>=256:break
    eligible=[];oversize=split=moe=0
    for p in paths:
        try:
            if not p.is_file():continue
            size,_,_,meta=catalog(p)
            arch=meta.get("general.architecture","")
            experts=meta.get(arch+".expert_count",0)
            if experts<=1:continue
            moe+=1
            if meta.get("split.count",1)!=1:
                split+=1;continue
            if size>limit:
                oversize+=1;continue
            eligible.append((size,str(p),arch,experts))
        except (OSError,ValueError,UnicodeError,OverflowError):
            if explicit:raise
    print(f"moe_discovery=yes gguf_candidates={len(paths)} moe_candidates={moe} eligible={len(eligible)} split_skipped={split} memory_limit_skipped={oversize} admitted_model_bytes={limit}",flush=True)
    if not eligible:
        raise RuntimeError("no eligible local single-file MoE within conservative RAM budget; set ROOTS_LLAMA_MOE to an eligible model")
    return min(eligible)

def main():
    if sys.platform!="win32" or os.environ.get("RUNNER_NAME","").upper()!="GRASSHOPPAH":
        raise SystemExit("unauthorized worker")
    ap=argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--sample-experts",action="store_true")
    args=ap.parse_args()
    root=pathlib.Path(os.environ["GITHUB_WORKSPACE"])
    source=root/"native/computational-tensor"
    catalog=runpy.run_path(str(source/"spark-fixture.py"))["catalog"]
    # Use CPU-only mmap/stock load for route capture. Keep headroom for
    # context, current applications and model-loader allocations.
    available=free_ram()
    limit=min(64*2**30,max(0,int(available*.60)-2*2**30))
    size,path,arch,experts=discover(catalog,limit,args.model)
    print(f"moe_selected=yes filename={pathlib.Path(path).name} architecture={arch} experts={experts} file_bytes={size} capture_backend=cpu stock_model=yes",flush=True)
    upstream=pathlib.Path(os.environ.get("ROOTS_LLAMA_SOURCE") or r"U:\llama-roots-stock")
    if not (upstream/"include"/"llama.h").is_file():raise RuntimeError("pinned llama source not visible")
    build=pathlib.Path(os.environ["RUNNER_WORKSPACE"])/"roots-llama-worker-build"
    env=dict(os.environ,ROOTS_MOE_GPU_LAYERS="0")
    n=int(env.get("GIT_CONFIG_COUNT","0"))
    env.update({f"GIT_CONFIG_KEY_{n}":"safe.directory",f"GIT_CONFIG_VALUE_{n}":upstream.resolve().as_posix(),"GIT_CONFIG_COUNT":str(n+1)})
    cmake=shutil.which("cmake") or r"C:\Program Files\CMake\bin\cmake.exe"
    def run(*args,timeout=600):subprocess.run([str(x) for x in args],cwd=root,env=env,check=True,timeout=timeout)
    run(cmake,"-S",root/"native/roots-llama","-B",build,"-G","Visual Studio 17 2022","-A","x64",
        f"-DROOTS_LLAMA_SOURCE={upstream}","-DROOTS_LLAMA_CUDA=ON","-DROOTS_LLAMA_VMM=ON",
        "-DROOTS_LLAMA_LIVE_GRAPH=ON","-DCMAKE_CUDA_ARCHITECTURES=120","-DROOTS_LLAMA_RCT_PROBE=ON")
    targets=["rct-layer-probe"]
    if args.sample_experts:targets.append("roots-quant-tile")
    run(cmake,"--build",build,"--config","Release","--target",*targets,"--parallel","4")
    rix_build=None
    if args.sample_experts:
        env["CUDA_VISIBLE_DEVICES"]=""
        rix_build=pathlib.Path(os.environ["RUNNER_TEMP"])/("roots-routed-rix-"+os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"])
        run(cmake,"-S",root/"native/compressed-interleave","-B",rix_build,"-G","Visual Studio 17 2022","-A","x64","-DCMAKE_CUDA_ARCHITECTURES=120")
        run(cmake,"--build",rix_build,"--config","Release","--target","roots-rix-quant-check","--parallel","4")
    # Recheck admission immediately before load.
    if size>max(0,int(free_ram()*.60)-2*2**30):raise RuntimeError("available RAM fell below capture admission")
    with tempfile.TemporaryDirectory(prefix="roots-moe-",dir=os.environ["RUNNER_TEMP"]) as tmp:
        trace=pathlib.Path(tmp)/"routes.txt"
        run(build/"Release"/"rct-layer-probe.exe","routes",path,trace,timeout=900)
        run(sys.executable,source/"route-policy.py",trace)
        for capacity in (2,4,8):
            run(sys.executable,source/"moe-byte-route.py",trace,"--gpu-gib",capacity)
        if args.sample_experts:
            sampler=runpy.run_path(str(source/"moe-routed-samples.py"))
            sampler["qualify"](pathlib.Path(path),trace,build/"Release"/"roots-quant-tile.exe",
                rix_build/"Release"/"roots-rix-quant-check.exe",pathlib.Path(tmp),env)
    print("moe_actual_router_qualification=yes raw_trace_removed=yes",flush=True)
if __name__=="__main__":main()
