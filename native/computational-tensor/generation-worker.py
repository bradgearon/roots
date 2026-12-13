"""Compare actual chat on stock controls, then build/qualify/publish the hybrid executable."""
import os
import pathlib
import re
import shutil
import subprocess
import sys

def main():
    if sys.platform!="win32" or os.environ.get("RUNNER_NAME","").upper()!="GRASSHOPPAH":
        raise SystemExit("unauthorized worker")
    root=pathlib.Path(os.environ["GITHUB_WORKSPACE"])
    build=pathlib.Path(os.environ["RUNNER_WORKSPACE"])/"roots-llama-worker-build"
    upstream=pathlib.Path(os.environ.get("ROOTS_LLAMA_SOURCE") or r"U:\llama-roots-stock")
    model=pathlib.Path(os.environ.get("ROOTS_LLAMA_SPARK") or r"R:\models\llm\Spark-X2.6-4B-Q8_0.gguf")
    package_root=model.parent/"roots-rct"/"Spark-X2.6-4B-hybrid"
    launcher=(package_root/"run-current.cmd").read_text(encoding="ascii")
    match=re.search(r'call "%~dp0([0-9a-f]{20})\\run\.cmd" %\*',launcher,re.I)
    if not match:raise RuntimeError("published package launcher invalid")
    package=package_root/match.group(1)
    if not (package/"package.rct").is_file() or not model.is_file():raise RuntimeError("published package or original diagnostic control unavailable")
    env=dict(os.environ);n=int(env.get("GIT_CONFIG_COUNT","0"))
    env.update({f"GIT_CONFIG_KEY_{n}":"safe.directory",f"GIT_CONFIG_VALUE_{n}":upstream.resolve().as_posix(),"GIT_CONFIG_COUNT":str(n+1)})
    cuda=env.get("CUDA_PATH")
    if cuda:env["PATH"]=str(pathlib.Path(cuda)/"bin")+os.pathsep+str(pathlib.Path(cuda)/"bin"/"x64")+os.pathsep+env.get("PATH","")
    cmake=shutil.which("cmake") or r"C:\Program Files\CMake\bin\cmake.exe"
    def run(*args):subprocess.run([str(x) for x in args],cwd=root,env=env,check=True)
    run(cmake,"-S",root/"native/roots-llama","-B",build,"-G","Visual Studio 17 2022","-A","x64",
        f"-DROOTS_LLAMA_SOURCE={upstream}","-DROOTS_LLAMA_CUDA=ON","-DROOTS_LLAMA_VMM=ON",
        "-DROOTS_LLAMA_LIVE_GRAPH=ON","-DCMAKE_CUDA_ARCHITECTURES=120","-DROOTS_LLAMA_RCT_PROBE=ON")
    run(cmake,"--build",build,"--config","Release","--target","rct-generation-check","--parallel","6")
    run(build/"Release"/"rct-generation-check.exe",model,package)
    run(sys.executable,"-u",root/"native/computational-tensor/executable-worker.py")

if __name__=="__main__":main()
