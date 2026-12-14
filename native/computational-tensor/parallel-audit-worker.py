"""Qualify actual asynchronous first-prompt projection audits and cold
launch-to-first-token latency. Compare published and identical serial controls."""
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
    count=int(h[6]);count_matrices=count;base_bytes=int(h[2]);base=old/"base.gguf"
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
    binding={"format":"RPK2-parallel-audit-v7","source_manifest":sha(old/"package.rct"),"executable":sha(exe),
        "map":map_meta,"previous_executable":sha(old/"roots-rct.exe"),"settings":{"map_read_mib":192,"lookahead_mib":768,"verify_workers":6,"audit_workers_candidates":[0,4,6,8],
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
              "--map-io-chunk-kib","8192",
              "--upload-depth","8","--upload-chunk-mib","16","--threads","20","--threads-batch","24"]
        run(app,"--version")
        run(app,"--progressive-check")
        def pipeline(score,out,mode,workers,early_required=False):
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
            if mode>=0 and int(p["verify_workers"])!=workers:
                raise RuntimeError("verification worker count did not take effect")
            if mode==4 and (int(p["progressive_windows"])<=0 or int(p["progressive_verified_blocks"])<=0 or int(p["shared_hash_workers"])!=workers):
                raise RuntimeError("progressive CPU verification was not exercised")
            if early_required and int(p["early_upload_bytes"])<=0:
                raise RuntimeError("no early GPU upload")
            return p
        # Same deterministic first prompt in a new process on each run.
        # Include full startup, context, prefill and first-token sampling.
        # Old binary has no request_ttft counter; use the common startup +
        # context + prefill metric for all routes, and report new TTFT too.
        configs=(-1,0,4,6,8)
        orders=(configs,tuple(reversed(configs)),configs[2:]+configs[:2])
        totals={mode:[] for mode in configs}
        prefill={mode:[] for mode in configs}
        tps={mode:[] for mode in configs}
        reference=None
        prompt="Explain why trees need sunlight in two simple sentences."
        for iteration,order in enumerate(orders,1):
            for workers in order:
                path=old/"roots-rct.exe" if workers==-1 else app
                mode=3 if workers==-1 else 4
                verify_count=4 if workers==-1 else 6
                extra=["--startup-overlap-slots",str(mode),"--verify-workers",str(verify_count)]
                if workers>=0:extra+=["--audit-workers",str(workers)]
                score,out=measured(path,*args,*extra,"--prompt",prompt,"--tokens","96","--ctx","512","--temperature","0")
                p=pipeline(score,out,-1 if workers==-1 else mode,verify_count,early_required=workers>=0)
                gen=[x for x in out.splitlines() if x.startswith("rct_exec_generation=yes ")]
                ctx=[x for x in out.splitlines() if x.startswith("rct_exec_context=yes ")]
                audit=[x for x in out.splitlines() if x.startswith("rct_exec_native_audit=yes ")]
                if len(gen)!=1 or len(ctx)!=1 or len(audit)!=1:raise RuntimeError("cold generation counters missing")
                g=dict(x.split("=",1) for x in gen[0].split())
                c=dict(x.split("=",1) for x in ctx[0].split())
                a=dict(x.split("=",1) for x in audit[0].split())
                if float(a["relative_l2"])>=2e-4 or int(g["native_matmuls"])<=0 or g["eog"]!="yes":
                    raise RuntimeError("cold generation audit or termination")
                if workers>0 and (a.get("audit_workers")!=str(workers) or int(a["captured"])!=count_matrices or a["captured"]!=a["retired"]):
                    raise RuntimeError("parallel audit coverage")
                sig=(g["token_sha256"],g["generated_tokens"],g["prompt_tokens"],a["audit_host_bytes"],score["logical_weight_bytes"],p["direct_upload_bytes"])
                if reference is None:reference=sig
                if sig!=reference:raise RuntimeError("cold generated token/model/audit parity")
                elapsed=float(score["startup_ms"])+float(c["context_ms"])+float(g["prefill_ms"])
                totals[workers].append(elapsed);prefill[workers].append(float(g["prefill_ms"]));tps[workers].append(float(g["decode_tps"]))
                print(f"rct_audit_trial=yes trial={iteration} audit_workers={workers} startup_ms={score['startup_ms']} prefill_ms={g['prefill_ms']} launch_prefill_ms={elapsed:.3f} request_ttft_ms={g.get('request_ttft_ms','unavailable')} decode_tps={g['decode_tps']} audit_cpu_ms_sum={a.get('cpu_ms_sum','unavailable')} audit_final_join_ms={a.get('final_join_ms','unavailable')}",flush=True)
        medians={k:statistics.median(v) for k,v in totals.items()}
        eligible=[]
        for workers in (4,6,8):
            speed=medians[-1]/medians[workers]
            matched=medians[0]/medians[workers]
            audit_speed=statistics.median(prefill[0])/statistics.median(prefill[workers])
            rate=statistics.median(tps[workers])
            # An acceleration of first token, not merely deferred warmup.
            # Also protect sustained decode performance and quality.
            ok=speed>=1.05 and matched>=1.05 and rate>=160 and rate>=.95*statistics.median(tps[-1])
            print(f"rct_audit_comparison=yes workers={workers} old_median_ms={medians[-1]:.3f} serial_median_ms={medians[0]:.3f} parallel_median_ms={medians[workers]:.3f} speedup={speed:.5f} matched_speedup={matched:.5f} prefill_speedup={audit_speed:.5f} decode_tps={rate:.3f} accepted={'yes' if ok else 'no'}",flush=True)
            if ok:eligible.append(workers)
        if not eligible:
            print("rct_audit_published=no reason=speed_or_decode_gate previous_launcher_preserved=yes",flush=True);return
        chosen=min(eligible,key=medians.get)
        (stage/"startup.profile").write_text(f'RSP7 rootsmap "{map_path.as_posix()}" 1 1 4 6 {chosen}\n',encoding="utf-8")
        digests=[]
        for audit_workers in (0,chosen):
            extra=["--startup-overlap-slots","4","--verify-workers","6","--audit-workers","0"] if audit_workers==0 else []
            score,out=measured(app,"--self-test","--startup-route","auto",*extra)
            pipeline(score,out,4,6,early_required=True)
            if "rct_exec_functional_gate=yes passed=3 total=3 quality_qualified=yes" not in out:
                raise RuntimeError("generation quality gate")
            hashes=re.findall(r"^rct_exec_generation=yes .*token_sha256=([0-9a-f]{64})$",out,re.M)
            if len(hashes)!=3:raise RuntimeError("generation token digest missing")
            digests.append(hashes)
        if digests[0]!=digests[1]:raise RuntimeError("parallel audit changed generated tokens")
        print(f"rct_audit_quality=yes workers={chosen} exact_token_parity=yes functional_answers=3 profile_verified=yes",flush=True)
        (stage/"README.txt").write_text(f"RPK2-parallel-audit-v7. Progressive mode 4, six verification workers and {chosen} first-batch audit workers. Original canonical CPU reference and threshold retained. --audit-workers 0 selects synchronous audit. No output before all required audits pass.\n",encoding="utf-8")
        binding["selected"]={"mode":4,"verify_workers":6,"audit_workers":chosen,"launch_prefill_medians_ms":{str(k):v for k,v in medians.items()}}
        (stage/"binding.json").write_text(json.dumps(binding,sort_keys=True),encoding="utf-8")
        if launcher.read_bytes()!=original_launcher:raise RuntimeError("launcher advanced concurrently")
        os.replace(stage,package)
        tmp=package_root/("run-current-"+os.environ["GITHUB_RUN_ID"]+".tmp")
        try:
            tmp.write_bytes(('@echo off\r\ncall "%~dp0'+key+'\\run.cmd" %*\r\nexit /b %errorlevel%\r\n').encode("ascii"))
            os.replace(tmp,launcher)
        finally:tmp.unlink(missing_ok=True)
        print(f"rct_audit_published=yes route=rootsmap direct=1 overlap_slots=4 verify_workers=6 audit_workers={chosen} matrices={count} map={map_path} executable={package/'roots-rct.exe'} original_weights_unchanged=yes",flush=True)
    finally:
        if stage.is_dir():shutil.rmtree(stage)

if __name__=="__main__":main()
