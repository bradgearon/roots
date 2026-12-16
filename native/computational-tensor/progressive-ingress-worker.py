"""Compare verified progressive block ingress against published mode 3.
Same model, window geometry and upload byte accounting. No reencoding."""
import hashlib
import json
import os
import pathlib
import re
import runpy
import shutil
import subprocess
import statistics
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
    binding={"format":"RPK2-progressive-ingress-v5","source_manifest":sha(old/"package.rct"),"executable":sha(exe),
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
        # Explicitly select the *published direct* route for both controls.
        # An explicit --startup-route otherwise bypasses stored RSP flags.
        args=["--startup-route","rootsmap","--map",str(map_path),"--speed",
              "--startup-direct","1","--overlap-native","1",
              "--map-read-mib","192","--lookahead-mib","768","--map-parallel","1",
              "--map-workers","1","--map-pipeline","1","--map-queue-depth","8",
              "--map-io-chunk-kib","8192","--verify-workers","4",
              "--upload-depth","8","--upload-chunk-mib","16","--threads","20","--threads-batch","24"]
        run(app,"--version")
        run(app,"--progressive-check")
        def pipeline(score,out,mode):
            lines=[x for x in out.splitlines() if x.startswith("rct_startup_pipeline=yes ")]
            if len(lines)!=1:raise RuntimeError("startup pipeline missing")
            p=dict(x.split("=",1) for x in lines[0].split())
            if p["complete_integrity"]!="yes" or int(p["verified_bytes"])!=base_bytes or int(p["rootsmap_read_bytes"])!=base_bytes or int(p["repeat_read_bytes"]):
                raise RuntimeError("startup integrity or duplicate read regression")
            if int(p["direct_upload_bytes"])<=0 or int(p["host_copy_bytes"])+int(p["direct_upload_bytes"])!=int(score["verified_reused_bytes"]):
                raise RuntimeError("direct transfer accounting")
            if mode>=0 and p.get("overlap_slots")!=str(mode):
                raise RuntimeError("wrong slot mode")
            if mode>=2 and (p.get("ordered_reads")!="yes" or p["read_tickets_completed"]!=p["loaded_windows"] or float(p["initial_pin_ms"])!=0 or int(p["deferred_retires"])!=0 or int(p["early_windows"])!=4):
                raise RuntimeError("ordered lazy pin route not exercised")
            if mode==4 and (int(p["progressive_windows"])<=0 or int(p["progressive_verified_blocks"])<=0 or int(p["shared_hash_workers"])!=4):
                raise RuntimeError("progressive CPU verification was not exercised")
            return p
        # -1 means exact previously published executable, not a recompiled
        # approximation. Modes 0/2/3 isolate eager setup and early window count.
        modes=(-1,3,4)
        orders=(modes,(4,3,-1),(3,-1,4))
        totals={mode:[] for mode in modes}
        signature=None
        for iteration,order in enumerate(orders,1):
            for mode in order:
                path=old/"roots-rct.exe" if mode==-1 else app
                extra=["--startup-overlap-slots",str(3 if mode==-1 else mode)]
                score,out=measured(path,"--load-test",*args,*extra)
                p=pipeline(score,out,mode)
                sig=(score["logical_weight_bytes"],score["verified_reused_bytes"],p["direct_upload_bytes"])
                if signature is None:signature=sig
                if sig!=signature:raise RuntimeError("different model or upload coverage")
                ms=float(score["startup_ms"]);totals[mode].append(ms)
                print(f"rct_progressive_trial=yes iteration={iteration} mode={mode} startup_ms={ms:.3f} logical_GBps={score['effective_GBps']} wait_ms={p['wait_ms']} event_wait_ms={p['event_wait_ms']} slot_setup_ms={p.get('slot_setup_ms','unavailable')} lazy_pin_ms_sum={p.get('lazy_pin_ms_sum','unavailable')} ordered_read_wait_ms_sum={p.get('ordered_read_wait_ms_sum','unavailable')}",flush=True)
        medians={mode:statistics.median(times) for mode,times in totals.items()}
        control=medians[-1]
        for mode in (3,4):
            speed=control/medians[mode]
            print(f"rct_progressive_comparison=yes mode={mode} runs=3 old_median_ms={control:.3f} candidate_median_ms={medians[mode]:.3f} speedup={speed:.5f} samples={','.join(map(str,totals[mode]))} accepted={'yes' if mode==4 and speed>=1.05 else 'no'} cache_state=warm physical_io_measured=no",flush=True)
        chosen=4
        if control/medians[chosen]<1.05 or medians[3]/medians[chosen]<1.05:
            print("rct_progressive_published=no reason=insufficient_median_speedup previous_launcher_preserved=yes",flush=True);return
        # Exact generated sequence parity with new eager control, plus
        # existing actual functional answers. Same model and GPU placement.
        digests=[]
        for mode in (3,chosen):
            score,out=measured(app,"--self-test",*args,"--startup-overlap-slots",str(mode))
            pipeline(score,out,mode)
            if mode==4 and int(pipeline(score,out,mode)["early_upload_bytes"])<=0:
                raise RuntimeError("no GPU uploads before window completion")
            if "rct_exec_functional_gate=yes passed=3 total=3 quality_qualified=yes" not in out:
                raise RuntimeError("generation quality gate")
            hashes=re.findall(r"^rct_exec_generation=yes .*token_sha256=([0-9a-f]{64})$",out,re.M)
            if len(hashes)!=3:raise RuntimeError("generation token digest missing")
            digests.append(hashes)
        if digests[0]!=digests[1]:raise RuntimeError("ordered loader changed generated token sequence")
        print(f"rct_progressive_quality=yes mode={chosen} exact_token_parity=yes functional_answers=3 duplicate_reads=0",flush=True)
        (stage/"startup.profile").write_text(f'RSP5 rootsmap "{map_path.as_posix()}" 1 1 {chosen}\n',encoding="utf-8")
        (stage/"README.txt").write_text("RPK2-progressive-ingress-v5. Mode 4 publishes authenticated blocks from reused pinned windows with a shared CPU hash pool. Mode 3 retains complete-window publication. Full integrity and 192/768 MiB settings retained.\n",encoding="utf-8")
        if launcher.read_bytes()!=original_launcher:raise RuntimeError("launcher advanced concurrently")
        os.replace(stage,package)
        tmp=package_root/("run-current-"+os.environ["GITHUB_RUN_ID"]+".tmp")
        try:
            tmp.write_bytes(('@echo off\r\ncall "%~dp0'+key+'\\run.cmd" %*\r\nexit /b %errorlevel%\r\n').encode("ascii"))
            os.replace(tmp,launcher)
        finally:tmp.unlink(missing_ok=True)
        print(f"rct_progressive_published=yes route=rootsmap direct=1 overlap_slots={chosen} matrices={count} map={map_path} executable={package/'roots-rct.exe'} original_weights_unchanged=yes",flush=True)
    finally:
        if stage.is_dir():shutil.rmtree(stage)

if __name__=="__main__":main()
