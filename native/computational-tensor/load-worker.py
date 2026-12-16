"""Upgrade the currently published qualified package to RPK2.
Parallel SHA-256 and verified mapped load; no changes to any model weights.
Measure legacy versus new startup on the same package and preserve launcher
unless faster and the actual three-answer functional gate passes."""
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

from executable_worker_helpers import sha, link_or_copy

BLOCK=8*1024*1024

def block_manifest(path,expected_size,expected_sha):
    whole=hashlib.sha256();chunks=[];size=0
    with path.open("rb") as f:
        while data:=f.read(BLOCK):
            size+=len(data);whole.update(data);chunks.append(hashlib.sha256(data).hexdigest())
    if size!=expected_size or whole.hexdigest()!=expected_sha:raise RuntimeError("qualified base checksum mismatch")
    return chunks

def main():
    if sys.platform!="win32" or os.environ.get("RUNNER_NAME","").upper()!="GRASSHOPPAH":
        raise SystemExit("unauthorized worker")
    root=pathlib.Path(os.environ["GITHUB_WORKSPACE"])
    workspace=pathlib.Path(os.environ["RUNNER_WORKSPACE"])
    build=workspace/"roots-llama-worker-build"
    upstream=pathlib.Path(os.environ.get("ROOTS_LLAMA_SOURCE") or r"U:\llama-roots-stock")
    model=pathlib.Path(os.environ.get("ROOTS_LLAMA_SPARK") or r"R:\models\llm\Spark-X2.6-4B-Q8_0.gguf")
    package_root=model.parent/"roots-rct"/"Spark-X2.6-4B-hybrid"
    launcher=package_root/"run-current.cmd";old_launcher=launcher.read_bytes()
    match=re.search(r'call "%~dp0([0-9a-f]{20})\\run\.cmd" %\*',old_launcher.decode("ascii"),re.I)
    if not match:raise RuntimeError("current package launcher invalid")
    old=package_root/match.group(1)
    rows=(old/"package.rct").read_text(encoding="ascii").splitlines()
    h=rows[0].split()
    if len(h)!=7 or h[0] not in ("RPK1","RPK2") or h[1] not in ("legacy","fused-graph","fused-direct"):
        raise RuntimeError("current package header")
    count=int(h[6]);base_bytes=int(h[2]);base_hash=h[3]
    if not 1<=count<=217 or not 0<base_bytes<=16*1024**3 or len(rows)<count+1:raise RuntimeError("package extent")
    if (old/"selection.txt").stat().st_size!=int(h[4]) or sha(old/"selection.txt")!=h[5]:
        raise RuntimeError("selection binding")
    files=[]
    for row in rows[1:count+1]:
        i,n,digest=row.split();i=int(i);n=int(n)
        p=old/"weights"/f"{i}.rwm"
        if not 0<n<=256*1024**2 or p.stat().st_size!=n or sha(p)!=digest:raise RuntimeError("archive binding")
        files.append((i,p,n,digest))
    if len(set(i for i,_,_,_ in files))!=count:raise RuntimeError("duplicate package matrix ID")
    env=dict(os.environ);n=int(env.get("GIT_CONFIG_COUNT","0"))
    env.update({f"GIT_CONFIG_KEY_{n}":"safe.directory",f"GIT_CONFIG_VALUE_{n}":upstream.resolve().as_posix(),"GIT_CONFIG_COUNT":str(n+1)})
    if env.get("CUDA_PATH"):
        cuda=pathlib.Path(env["CUDA_PATH"]);env["PATH"]=str(cuda/"bin")+os.pathsep+str(cuda/"bin"/"x64")+os.pathsep+env.get("PATH","")
    cmake=shutil.which("cmake") or r"C:\Program Files\CMake\bin\cmake.exe"
    def run(*args):
        subprocess.run([str(x) for x in args],cwd=root,env=env,check=True)
    def measure(*args):
        p=subprocess.run([str(x) for x in args],cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding="utf-8",errors="replace")
        print(p.stdout,flush=True);p.check_returncode()
        records=[x for x in p.stdout.splitlines() if x.startswith("rct_exec_startup=yes ")]
        if len(records)!=1:raise RuntimeError("missing startup measurement")
        return dict(x.split("=",1) for x in records[0].split()),p.stdout
    run(cmake,"-S",root/"native/roots-llama","-B",build,"-G","Visual Studio 17 2022","-A","x64",
        f"-DROOTS_LLAMA_SOURCE={upstream}","-DROOTS_LLAMA_CUDA=ON","-DROOTS_LLAMA_VMM=ON",
        "-DROOTS_LLAMA_LIVE_GRAPH=ON","-DCMAKE_CUDA_ARCHITECTURES=120","-DROOTS_LLAMA_RCT_PROBE=ON")
    run(cmake,"--build",build,"--config","Release","--target","roots-rct","--parallel","6")
    exe=build/"Release"/"roots-rct.exe"
    chunks=block_manifest(old/"base.gguf",base_bytes,base_hash)
    print(f"rct_load_plan=yes matrix_count={count} base_bytes={base_bytes} block_bytes={BLOCK} blocks={len(chunks)} reencoding=no",flush=True)
    binding={"format":"RPK2","source_manifest":sha(old/"package.rct"),"executable":sha(exe),
        "block_bytes":BLOCK,"block_hashes":chunks}
    key=hashlib.sha256(json.dumps(binding,sort_keys=True).encode()).hexdigest()[:20]
    package=package_root/key;stage=package_root/(key+".stage-"+os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"])
    try:
        if package.exists():
            if json.loads((package/"binding.json").read_text())!=binding or sha(package/"roots-rct.exe")!=binding["executable"]:
                raise RuntimeError("existing RPK2 binding mismatch")
            trial=package
        else:
            stage.mkdir();(stage/"weights").mkdir()
            link_or_copy(old/"base.gguf",stage/"base.gguf")
            shutil.copyfile(old/"selection.txt",stage/"selection.txt")
            shutil.copyfile(exe,stage/"roots-rct.exe")
            shutil.copyfile(old/"run.cmd",stage/"run.cmd")
            for i,p,_,_ in files:link_or_copy(p,stage/"weights"/f"{i}.rwm")
            h[0]="RPK2"
            manifest=[" ".join(h)]+[f"{i} {n} {digest}" for i,_,n,digest in files]+[f"{BLOCK} {len(chunks)}"]+chunks
            (stage/"package.rct").write_text("\n".join(manifest)+"\n",encoding="ascii")
            (stage/"binding.json").write_text(json.dumps(binding,sort_keys=True),encoding="utf-8")
            (stage/"README.txt").write_text("RPK2 parallel block integrity and verified mapped model load. Run run.cmd --speed. --load-test measures startup; --legacy-load selects prior full-file verification. No weights changed.\n",encoding="utf-8")
            trial=stage
        # Both measurements follow manifest construction, so page-cache state
        # is warm. Do not report this as raw SSD bandwidth.
        before,_=measure(trial/"roots-rct.exe","--load-test","--legacy-load")
        after,output=measure(trial/"roots-rct.exe","--self-test")
        old_ms=float(before["startup_ms"]);new_ms=float(after["startup_ms"])
        if before["verified_reused_bytes"]!="0" or int(after["verified_reused_bytes"])<=0 or before["logical_weight_bytes"]!=after["logical_weight_bytes"]:
            raise RuntimeError("mapped load comparison binding")
        if "rct_exec_functional_gate=yes passed=3 total=3 quality_qualified=yes" not in output:
            raise RuntimeError("actual generation gate missing")
        accepted=new_ms<=old_ms*.90
        print(f"rct_load_comparison=yes legacy_ms={old_ms:.3f} mapped_ms={new_ms:.3f} speedup={old_ms/new_ms:.5f} legacy_GBps={before['effective_GBps']} mapped_GBps={after['effective_GBps']} accepted={'yes' if accepted else 'no'} cache_state=warm physical_io_measured=no",flush=True)
        if not accepted:
            print("rct_load_published=no reason=insufficient_speedup original_launcher_preserved=yes",flush=True);return
        if launcher.read_bytes()!=old_launcher:raise RuntimeError("launcher advanced concurrently")
        if trial==stage:os.replace(stage,package)
        tmp=package_root/("run-current-"+os.environ["GITHUB_RUN_ID"]+".tmp")
        try:
            tmp.write_bytes(('@echo off\r\ncall "%~dp0'+key+'\\run.cmd" %*\r\nexit /b %errorlevel%\r\n').encode("ascii"))
            os.replace(tmp,launcher)
        finally:tmp.unlink(missing_ok=True)
        print(f"rct_load_published=yes launcher={launcher} executable={package/'roots-rct.exe'} matrices={count} integrity=sha256_blocks original_weights_unchanged=yes",flush=True)
    finally:
        if stage.is_dir():shutil.rmtree(stage)

if __name__=="__main__":main()
