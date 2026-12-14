"""Owner-only live expert projection qualification on a read-only local GGUF."""
import os
import pathlib
import runpy
import shutil
import subprocess
import sys

def main():
    if sys.platform!="win32" or os.environ.get("RUNNER_NAME","").upper()!="GRASSHOPPAH":
        raise SystemExit("unauthorized worker")
    root=pathlib.Path(os.environ["GITHUB_WORKSPACE"])
    source=root/"native/computational-tensor"
    route=runpy.run_path(str(source/"moe-route-worker.py"))
    catalog=runpy.run_path(str(source/"spark-fixture.py"))["catalog"]
    limit=min(64*2**30,max(0,int(route["free_ram"]()*.60)-2*2**30))
    path=os.environ.get("ROOTS_LLAMA_MOE") or r"R:\models\llm\google_gemma-4-26B-A4B-it-Q4_K_M.gguf"
    size,path,arch,experts=route["discover"](catalog,limit,path)
    if arch!="gemma4" or experts!=128:
        raise RuntimeError("live qualification requires Gemma 128-expert model")
    print(f"moe_live_selected=yes filename={pathlib.Path(path).name} file_bytes={size} experts={experts}",flush=True)
    upstream=pathlib.Path(os.environ.get("ROOTS_LLAMA_SOURCE") or r"U:\llama-roots-stock")
    if not (upstream/"include"/"llama.h").is_file():raise RuntimeError("pinned llama source not visible")
    build=pathlib.Path(os.environ["RUNNER_WORKSPACE"])/"roots-llama-worker-build"
    env=dict(os.environ);env.pop("CUDA_VISIBLE_DEVICES",None)
    n=int(env.get("GIT_CONFIG_COUNT","0"))
    env.update({f"GIT_CONFIG_KEY_{n}":"safe.directory",f"GIT_CONFIG_VALUE_{n}":upstream.resolve().as_posix(),"GIT_CONFIG_COUNT":str(n+1)})
    cmake=shutil.which("cmake") or r"C:\Program Files\CMake\bin\cmake.exe"
    def run(*args,timeout=600):
        subprocess.run([str(x) for x in args],cwd=root,env=env,check=True,timeout=timeout)
    run(cmake,"-S",root/"native/roots-llama","-B",build,"-G","Visual Studio 17 2022","-A","x64",
        f"-DROOTS_LLAMA_SOURCE={upstream}","-DROOTS_LLAMA_CUDA=ON","-DROOTS_LLAMA_VMM=ON",
        "-DROOTS_LLAMA_LIVE_GRAPH=ON","-DCMAKE_CUDA_ARCHITECTURES=120","-DROOTS_LLAMA_RCT_PROBE=ON")
    run(cmake,"--build",build,"--config","Release","--target","rct-moe-selective-probe","--parallel","4")
    if size>max(0,int(route["free_ram"]()*.60)-2*2**30):
        raise RuntimeError("physical RAM fell below model admission")
    exe=build/"Release"/"rct-moe-selective-probe.exe"
    print(f"moe_selective_worker_target=yes executable={exe.name}",flush=True)
    result=subprocess.run([str(exe),str(path)],cwd=root,env=env,stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT,text=True,errors="replace",timeout=900)
    print(result.stdout,end="",flush=True)
    result.check_returncode()
    for marker in ("moe_selective_entrypoint=yes","selective_mask_audit=yes",
                   "selective_rix_gpu_real_activation=yes","selective_q8_order_calibration=yes",
                   "rax_q8_field_check=yes kind=constant","rax_q8_field_check=yes kind=five_values",
                   "rax_q8_real_activation=yes","rax_q8_route_decision=yes",
                   "mode=stock_repeat","mode=segmented_passthrough","mode=original_republish",
                   "selective_worker_control=yes","moe_selective_observed=yes","moe_selective_validated=yes"):
        if marker not in result.stdout:
            raise RuntimeError("selective qualification missing required marker: "+marker)
if __name__=="__main__":main()
