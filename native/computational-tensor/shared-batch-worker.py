"""Qualify one shared multi-token workspace while retaining private decode
buffers. Compare installed auto, matched batch 1 and batch 16 controls."""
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
import time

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
    def gpu_snapshot():
        # WDDM process accounting is incomplete. Device utilization/free
        # memory are useful contamination indicators, not proof of isolation.
        smi=shutil.which("nvidia-smi")
        if not smi:return None
        try:
            result=subprocess.run([smi,"--query-gpu=index,name,utilization.gpu,memory.used,clocks.sm,temperature.gpu","--format=csv,noheader,nounits"],capture_output=True,text=True,check=True,timeout=10)
            rows=[x.strip().split(",") for x in result.stdout.splitlines() if "5080" in x]
            if len(rows)!=1:return None
            x=rows[0]
            return {"index":int(x[0]),"name":x[1].strip(),"util":int(x[2]),"used_mib":int(x[3]),"clock_mhz":int(x[4]),"temp_c":int(x[5])}
        except (OSError,ValueError,IndexError,subprocess.SubprocessError):return None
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
    binding={"format":"RPK2-shared-batch-v9","source_manifest":sha(old/"package.rct"),"executable":sha(exe),
        "map":map_meta,"previous_executable":sha(old/"roots-rct.exe"),"settings":{"map_read_mib":192,"lookahead_mib":768,"verify_workers":6,"audit_workers":8,"native_batch_candidates":[1,16],"audit_split":0,"shared_batch_candidates":[0,1],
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
        # Three alternating fresh processes per route. Split audit is
        # intentionally disabled, as it was not a repeatable improvement.
        # -1 is the exact installed auto profile.
        configs=((-1,0),(1,0),(16,0),(16,1))
        orders=(configs,tuple(reversed(configs)),configs[2:]+configs[:2])
        totals={key:[] for key in configs};warm={key:[] for key in configs}
        prefill={key:[] for key in configs};scratch={key:[] for key in configs[1:]}
        ref=None;reference_tokens=None;reference_packed=None
        contaminated=False;idle_samples=[]
        for trial,order in enumerate(orders,1):
            for batch,shared in order:
                key=(batch,shared)
                samples=[gpu_snapshot()];time.sleep(.25);samples.append(gpu_snapshot())
                known=[x for x in samples if x is not None];idle_samples.extend(known)
                busy=len(known)!=2 or any(x["util"]>20 for x in known)
                if len(known)==2 and abs(known[0]["used_mib"]-known[1]["used_mib"])>256:busy=True
                contaminated|=busy
                print("rct_benchmark_gpu_before="+json.dumps({"trial":trial,"batch":batch,"shared":shared,"samples":samples,"busy_or_unavailable":busy}),flush=True)
                if batch==-1:
                    score,out=measured(old/"roots-rct.exe","--speed-test")
                    p=pipeline(score,out,-1,4)
                else:
                    score,out=measured(app,*args,"--startup-overlap-slots","4","--verify-workers","6",
                        "--audit-workers","8","--native-batch",str(batch),"--audit-split","0",
                        "--shared-batch-workspace",str(shared),"--speed-test")
                    p=pipeline(score,out,4,6,early_required=True)
                print("rct_benchmark_gpu_after="+json.dumps(gpu_snapshot()),flush=True)
                def records(prefix):
                    return [dict(v.split("=",1) for v in line.split()) for line in out.splitlines() if line.startswith(prefix)]
                g=records("rct_exec_generation=yes ");ctx=records("rct_exec_context=yes ");audit=records("rct_exec_native_audit=yes ")
                if len(g)!=2 or len(ctx)!=2 or len(audit)!=1 or "rct_exec_speed_test=yes token_parity=yes" not in out:
                    raise RuntimeError("cold/warm generation coverage")
                if g[0]["token_sha256"]!=g[1]["token_sha256"] or float(audit[0]["relative_l2"])>=2e-4:
                    raise RuntimeError("native token/audit parity")
                sig=(g[0]["token_sha256"],g[0]["prompt_tokens"],g[0]["generated_tokens"],audit[0]["audit_host_bytes"],score["logical_weight_bytes"],p["direct_upload_bytes"])
                if ref is None:ref=sig
                if ref!=sig:raise RuntimeError("candidate model/output/audit coverage changed")
                if batch>0:
                    ar=audit[0];r=records("rct_native_prefill=yes ");mem=records("rct_device_memory=yes ")
                    if len(r)!=2 or len(mem)!=1 or int(ar["captured"])!=count_matrices or ar["captured"]!=ar["retired"] or int(ar["audit_workers"])!=8 or int(ar["audit_band_jobs"])!=0:
                        raise RuntimeError("parallel audit or native memory coverage")
                    m=mem[0];n=int(m["native_scratch_bytes"]);arena=int(m["shared_batch_bytes"])
                    if int(m["shared_batch_enabled"])!=shared or (shared and not 0<arena<=32*1024**2) or (not shared and arena):
                        raise RuntimeError("shared workspace not exercised")
                    if int(r[0]["batch_cap"])!=batch or (batch>1 and int(r[0]["avoided_launch_pairs"])<=0):
                        raise RuntimeError("native batching not exercised")
                    packed=int(m["native_packed_bytes"]);tokens=int(r[0]["projection_tokens"])
                    if reference_packed is None:reference_packed=packed;reference_tokens=tokens
                    if packed!=reference_packed or tokens!=reference_tokens or tokens<=0:
                        raise RuntimeError("native weight/projection coverage")
                    scratch[key].append(n)
                    print(f"rct_shared_memory=yes batch={batch} shared={shared} native_scratch_bytes={n} arena_bytes={arena}",flush=True)
                combined=float(score["startup_ms"])+float(ctx[0]["context_ms"])+float(g[0]["prefill_ms"])
                totals[key].append(combined);warm[key].append(float(g[1]["decode_tps"]));prefill[key].append(float(g[1]["prefill_ms"]))
                print(f"rct_shared_trial=yes trial={trial} batch={batch} shared={shared} startup_ms={score['startup_ms']} cold_prefill_ms={g[0]['prefill_ms']} launch_prefill_ms={combined:.3f} warm_prefill_ms={g[1]['prefill_ms']} warm_decode_tps={g[1]['decode_tps']}",flush=True)
        if idle_samples and max(x["used_mib"] for x in idle_samples)-min(x["used_mib"] for x in idle_samples)>512:contaminated=True
        med={k:statistics.median(v) for k,v in totals.items()}
        rates={k:statistics.median(v) for k,v in warm.items()}
        pref={k:statistics.median(v) for k,v in prefill.items()}
        mem={k:statistics.median(v) for k,v in scratch.items()}
        candidate=(16,1);private=(16,0);single=(1,0)
        saved=1-mem[candidate]/mem[private]
        # Memory optimization admission: >=50% scratch savings at matched
        # batch, >=5% overall speed vs installed, warm prefill >=5% faster
        # than batch1, <=5% latency regression vs private batch16 and
        # >=160 decode TPS, >=95% of BOTH matched controls.
        ok=(not contaminated and saved>=.50 and med[-1,0]/med[candidate]>=1.05
            and med[candidate]<=1.05*med[private] and pref[candidate]<=1.05*pref[private]
            and pref[single]/pref[candidate]>=1.05 and rates[candidate]>=160
            and rates[candidate]>=.95*max(rates[single],rates[private],rates[-1,0]))
        print(f"rct_shared_comparison=yes old_ms={med[-1,0]:.3f} private_ms={med[private]:.3f} shared_ms={med[candidate]:.3f} scratch_saved_fraction={saved:.5f} private_scratch={mem[private]} shared_scratch={mem[candidate]} warm_prefill_ms={pref[candidate]:.3f} warm_decode_tps={rates[candidate]:.3f} accepted={'yes' if ok else 'no'}",flush=True)
        if not ok:
            print(f"rct_shared_published=no reason={'gpu_contention_or_missing_telemetry' if contaminated else 'memory_or_speed_gate'} previous_launcher_preserved=yes",flush=True);return
        (stage/"startup.profile").write_text(f'RSP9 rootsmap "{map_path.as_posix()}" 1 1 4 6 8 16 0 1\n',encoding="utf-8")
        hashes=[]
        for shared in (0,1):
            extra=["--shared-batch-workspace","0"] if shared==0 else []
            score,out=measured(app,"--self-test","--startup-route","auto",*extra)
            pipeline(score,out,4,6,early_required=True)
            if "rct_exec_functional_gate=yes passed=3 total=3 quality_qualified=yes" not in out:raise RuntimeError("functional gate")
            m=[dict(x.split("=",1) for x in l.split()) for l in out.splitlines() if l.startswith("rct_device_memory=yes ")]
            if len(m)!=1 or int(m[0]["shared_batch_enabled"])!=shared:raise RuntimeError("auto shared workspace profile")
            h=re.findall(r"^rct_exec_generation=yes .*token_sha256=([0-9a-f]{64})$",out,re.M)
            if len(h)!=3:raise RuntimeError("functional token digests")
            hashes.append(h)
        if hashes[0]!=hashes[1]:raise RuntimeError("shared workspace changed functional tokens")
        print("rct_shared_quality=yes exact_token_parity=yes functional_answers=3 profile_verified=yes",flush=True)
        (stage/"README.txt").write_text("RPK2-shared-batch-v9. Batch16, one bounded multi-token workspace per Whole, separate original private single-token tables, unchanged weights and audits. --shared-batch-workspace 0 restores private per-matrix prefill storage.\n",encoding="utf-8")
        binding["selected"]={"mode":4,"verify_workers":6,"audit_workers":8,"native_batch":16,"audit_split":0,"shared_batch":1,"scratch_saved_fraction":saved,"medians_ms":{f"{k[0]}:{k[1]}":v for k,v in med.items()}}
        (stage/"binding.json").write_text(json.dumps(binding,sort_keys=True),encoding="utf-8")
        if launcher.read_bytes()!=original_launcher:raise RuntimeError("launcher advanced concurrently")
        os.replace(stage,package)
        tmp=package_root/("run-current-"+os.environ["GITHUB_RUN_ID"]+".tmp")
        try:
            tmp.write_bytes(('@echo off\r\ncall "%~dp0'+key+'\\run.cmd" %*\r\nexit /b %errorlevel%\r\n').encode("ascii"))
            os.replace(tmp,launcher)
        finally:tmp.unlink(missing_ok=True)
        print(f"rct_shared_published=yes route=rootsmap direct=1 overlap_slots=4 verify_workers=6 audit_workers=8 batch=16 split=0 shared=1 matrices={count} map={map_path} executable={package/'roots-rct.exe'} original_weights_unchanged=yes",flush=True)
    finally:
        if stage.is_dir():shutil.rmtree(stage)

if __name__=="__main__":main()
