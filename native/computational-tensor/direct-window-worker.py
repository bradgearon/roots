"""Qualify global consumer planning and direct pinned window uploads.
Reuse the actual previous published package; no re-encoding or retries."""
import hashlib
import json
import os
import pathlib
import re
import runpy
import shutil
import subprocess
import sys

from executable_worker_helpers import sha, link_or_copy

def main():
    if sys.platform!="win32" or os.environ.get("RUNNER_NAME","").upper()!="GRASSHOPPAH":
        raise SystemExit("unauthorized worker")
    root=pathlib.Path(os.environ["GITHUB_WORKSPACE"])
    workspace=pathlib.Path(os.environ["RUNNER_WORKSPACE"])
    build=workspace/"roots-llama-worker-build"
    upstream=pathlib.Path(os.environ.get("ROOTS_LLAMA_SOURCE") or r"U:\llama-roots-stock")
    model=pathlib.Path(os.environ.get("ROOTS_LLAMA_SPARK") or r"R:\models\llm\Spark-X2.6-4B-Q8_0.gguf")
    package_root=model.parent/"roots-rct"/"Spark-X2.6-4B-hybrid"
    launcher=package_root/"run-current.cmd";original_launcher=launcher.read_bytes()
    match=re.search(r'call "%~dp0([0-9a-f]{20})\\run\.cmd" %\*',original_launcher.decode("ascii"),re.I)
    if not match:raise RuntimeError("current launcher invalid")
    old=package_root/match.group(1)
    rows=(old/"package.rct").read_text(encoding="ascii").splitlines();h=rows[0].split()
    if len(h)!=7 or h[0]!="RPK2":raise RuntimeError("RPK2 package required")
    count=int(h[6]);base_bytes=int(h[2]);base=old/"base.gguf"
    if not 1<=count<=217 or not 0<base_bytes<=16*1024**3 or base.stat().st_size!=base_bytes:
        raise RuntimeError("package bounds")
    if (old/"selection.txt").stat().st_size!=int(h[4]) or sha(old/"selection.txt")!=h[5]:
        raise RuntimeError("selection binding")
    if sha(base)!=h[3]:raise RuntimeError("qualified base binding")
    archive_rows=rows[1:count+1];block_rows=rows[count+1:]
    block,blocks=map(int,block_rows[0].split())
    if block!=8*1024**2 or blocks!=(base_bytes+block-1)//block or len(block_rows)!=blocks+1:
        raise RuntimeError("RPK2 block geometry")
    files=[]
    for row in archive_rows:
        i,n,digest=row.split();i=int(i);n=int(n)
        p=old/"weights"/f"{i}.rwm"
        if not 0<n<=256*1024**2 or p.stat().st_size!=n or sha(p)!=digest:raise RuntimeError("archive binding")
        files.append((i,p))
    if len(set(i for i,_ in files))!=count:raise RuntimeError("archive identity")
    env=dict(os.environ);n=int(env.get("GIT_CONFIG_COUNT","0"))
    env.update({f"GIT_CONFIG_KEY_{n}":"safe.directory",f"GIT_CONFIG_VALUE_{n}":upstream.resolve().as_posix(),"GIT_CONFIG_COUNT":str(n+1)})
    if env.get("CUDA_PATH"):
        cuda=pathlib.Path(env["CUDA_PATH"]);env["PATH"]=str(cuda/"bin")+os.pathsep+str(cuda/"bin"/"x64")+os.pathsep+env.get("PATH","")
    cmake=shutil.which("cmake") or r"C:\Program Files\CMake\bin\cmake.exe"
    def run(*args):
        subprocess.run([str(x) for x in args],cwd=root,env=env,check=True)
    def measured(*args,optional=False):
        p=subprocess.run([str(x) for x in args],cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding="utf-8",errors="replace")
        print(p.stdout,flush=True)
        if optional and p.returncode and "RCT pinned window registration:" in p.stdout:
            print("rct_direct_window_unavailable=yes original_package_preserved=yes",flush=True);return None,p.stdout
        p.check_returncode()
        records=[x for x in p.stdout.splitlines() if x.startswith("rct_exec_startup=yes ")]
        if len(records)!=1:raise RuntimeError("startup timing missing")
        return dict(x.split("=",1) for x in records[0].split()),p.stdout
    run(cmake,"-S",root/"native/roots-llama","-B",build,"-G","Visual Studio 17 2022","-A","x64",
        f"-DROOTS_LLAMA_SOURCE={upstream}","-DROOTS_LLAMA_CUDA=ON","-DROOTS_LLAMA_VMM=ON",
        "-DROOTS_LLAMA_LIVE_GRAPH=ON","-DCMAKE_CUDA_ARCHITECTURES=120","-DROOTS_LLAMA_RCT_PROBE=ON")
    run(cmake,"--build",build,"--config","Release","--target","roots-rct","--parallel","6")
    exe=build/"Release"/"roots-rct.exe"
    # Reuse the prior native optimizer's discovery, weighted-volume plan,
    # and parallel generation, not a separate invented map format.
    optimizer=runpy.run_path(str(root/"scripts/roots-optimize.py"))
    map_dir=package_root/"maps";map_dir.mkdir(exist_ok=True)
    map_path=map_dir/(h[3]+".rootsmap")
    roots=[pathlib.Path(f"{letter}:/models") for letter in ("C","R","U")]
    if map_path.is_file():
        if not optimizer["matching_map"](base,map_path):raise RuntimeError("prepared RootsMap identity mismatch")
    else:
        found=optimizer["discover_map"](base,[map_dir,*roots])
        if found:map_path=found
        else:
            optimizer["prepare_map"](exe,base,map_path)
    map_meta=optimizer["map_identity"](map_path)
    if map_meta["logical_bytes"]!=base_bytes:raise RuntimeError("prepared map size")
    binding={"format":"RPK2-startup-v2","source_manifest":sha(old/"package.rct"),"executable":sha(exe),
        "map":map_meta,"previous_executable":sha(old/"roots-rct.exe"),"settings":{"map_read_mib":192,"lookahead_mib":768,"verify_workers":4,
          "map_parallel":1,"map_workers":1,"map_pipeline":1,"map_queue_depth":8,"map_io_chunk_kib":8192,
          "upload_depth":8,"upload_chunk_mib":16,"threads":20,"threads_batch":24}}
    key=hashlib.sha256(json.dumps(binding,sort_keys=True).encode()).hexdigest()[:20]
    package=package_root/key;stage=package_root/(key+".stage-"+os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"])
    if package.exists():raise RuntimeError("startup package generation already exists")
    try:
        stage.mkdir();(stage/"weights").mkdir()
        link_or_copy(base,stage/"base.gguf")
        for name in ("selection.txt","package.rct","run.cmd"):shutil.copyfile(old/name,stage/name)
        shutil.copyfile(exe,stage/"roots-rct.exe")
        for i,p in files:link_or_copy(p,stage/"weights"/f"{i}.rwm")
        (stage/"binding.json").write_text(json.dumps(binding,sort_keys=True),encoding="utf-8")
        app=stage/"roots-rct.exe"
        # The exact already-published RootsMap executable is the control.
        # All variants run the same three independently generated answers.
        # No whole-model re-encode and no second set of broad speed tests.
        control,control_text=measured(old/"roots-rct.exe","--self-test","--startup-route","rootsmap","--map",str(map_path))
        if "rct_exec_functional_gate=yes passed=3 total=3 quality_qualified=yes" not in control_text:
            raise RuntimeError("prior executable quality control")
        control_rows=[x for x in control_text.splitlines() if x.startswith("rct_startup_pipeline=yes ")]
        if len(control_rows)!=1:raise RuntimeError("prior RootsMap control")
        control_pipe=dict(x.split("=",1) for x in control_rows[0].split())
        eligible=[]
        for direct in (0,1):
            score,out=measured(app,"--self-test","--startup-route","rootsmap","--map",str(map_path),
                "--startup-direct",str(direct),"--overlap-native","1",optional=bool(direct))
            if score is None:continue
            records=[x for x in out.splitlines() if x.startswith("rct_startup_pipeline=yes ")]
            if len(records)!=1:raise RuntimeError("global consumer plan not exercised")
            pipe=dict(x.split("=",1) for x in records[0].split())
            if pipe["complete_integrity"]!="yes" or int(pipe["verified_bytes"])!=base_bytes or int(pipe["planned_ranges"])<=0 or int(pipe["read_ahead_bytes"])<=0:
                raise RuntimeError("global plan integrity coverage")
            if score["logical_weight_bytes"]!=control["logical_weight_bytes"] or score["verified_reused_bytes"]!=control["verified_reused_bytes"]:
                raise RuntimeError("startup comparison model binding")
            if "rct_exec_functional_gate=yes passed=3 total=3 quality_qualified=yes" not in out:
                raise RuntimeError("generation quality gate")
            if "rct_startup_native_prepare=yes mode=overlapped" not in out:
                raise RuntimeError("native preparation did not overlap")
            if int(pipe["queue_requests"])<=0 or int(pipe["rootsmap_read_bytes"])!=base_bytes+int(pipe["repeat_read_bytes"]):
                raise RuntimeError("RootsMap read accounting")
            if int(pipe["host_copy_bytes"])+int(pipe["direct_upload_bytes"])!=int(score["verified_reused_bytes"]):
                raise RuntimeError("upload byte accounting")
            if direct and int(pipe["direct_upload_bytes"])<=0:raise RuntimeError("direct route unused")
            if not direct and int(pipe["direct_upload_bytes"]):raise RuntimeError("staged route unexpectedly direct")
            speed=float(control["startup_ms"])/float(score["startup_ms"])
            reduced=int(pipe["rootsmap_read_bytes"])<int(control_pipe["rootsmap_read_bytes"])
            ok=speed>=1.05 and reduced
            print(f"rct_direct_comparison=yes direct={direct} startup_ms={score['startup_ms']} control_ms={control['startup_ms']} speedup={speed:.5f} effective_GBps={score['effective_GBps']} read_bytes={pipe['rootsmap_read_bytes']} control_read_bytes={control_pipe['rootsmap_read_bytes']} duplicate_bytes={pipe['repeat_read_bytes']} direct_upload_bytes={pipe['direct_upload_bytes']} host_copy_ms={pipe['host_copy_ms']} accepted={'yes' if ok else 'no'}",flush=True)
            if ok:eligible.append((float(score["startup_ms"]),direct))
        if not eligible:
            print("rct_direct_published=no reason=not_faster_or_no_read_reduction previous_launcher_preserved=yes",flush=True);return
        _,chosen=min(eligible)
        (stage/"startup.profile").write_text(f'RSP2 rootsmap "{map_path.as_posix()}" {chosen} 1\n',encoding="utf-8")
        (stage/"README.txt").write_text("Qualified global-plan RPK2 startup. run.cmd --speed; --startup-direct 0|1 selects staged or pinned-window upload; --overlap-native 0|1 controls GPU assembly preparation. All SHA-256 hashes remain mandatory.\n",encoding="utf-8")
        if launcher.read_bytes()!=original_launcher:raise RuntimeError("launcher advanced concurrently")
        os.replace(stage,package)
        tmp=package_root/("run-current-"+os.environ["GITHUB_RUN_ID"]+".tmp")
        try:
            tmp.write_bytes(('@echo off\r\ncall "%~dp0'+key+'\\run.cmd" %*\r\nexit /b %errorlevel%\r\n').encode("ascii"))
            os.replace(tmp,launcher)
        finally:tmp.unlink(missing_ok=True)
        print(f"rct_direct_published=yes route=rootsmap direct={chosen} matrices={count} map={map_path} executable={package/'roots-rct.exe'} original_weights_unchanged=yes",flush=True)
    finally:
        if stage.is_dir():shutil.rmtree(stage)

if __name__=="__main__":main()
