"""Qualify real in-process Vulkan allocation reuse against a no-pool control.

Runs only the supplied native test executable. Each pass must load the
entire admitted payload with unbuffered reads and match greedy tokens.
Diagnostic mode verifies all bytes on every load. Fast reload mode
skips readback on every pass, including the first load, and compares
repeated greedy tokens. No model file is modified.
"""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile

def parse(log):
    text=log.read_text(encoding="utf-8",errors="replace")
    passes=[]
    boundary=0
    pattern=r"WDS pool check: pass=(\d+) model=(.*?) load_ms=([\d.]+) decoded_ms=([\d.]+) hits=(\d+) misses=(\d+) reused_bytes=(\d+) fresh_bytes=(\d+) retained_bytes=(\d+) evicted_bytes=(\d+) returned_buffers=(\d+) tokens=([\d,]+)"
    for m in re.finditer(pattern,text):
        section=text[boundary:m.start()]
        boundary=m.end()
        records=re.findall(r"WDS Vulkan storage v2: ([^\r\n]+)",section)
        s={}
        for row in records:
            for k,v in re.findall(r"(\w+)=(\d+)(?=\s|$)",row):
                s[k]=s.get(k,0)+int(v)
        setup=[]
        for row in re.findall(r"WDS Vulkan NVMe setup: ([^\r\n]+)",section):
            setup.extend(float(x) for x in re.findall(r"sector_alloc_ms=([\d.]+)",row))
        events=[]
        for line in re.findall(r"WDS Vulkan pool event: ([^\r\n]+)",section):
            events.append({k:int(v) if v.isdecimal() else v for k,v in re.findall(r"(\w+)=(\S+)",line)})
        releases=[]
        for line in re.findall(r"WDS Vulkan pool release: ([^\r\n]+)",section):
            releases.append({k:int(v) if v.isdecimal() else v for k,v in re.findall(r"(\w+)=(\S+)",line)})
        def fields_in(prefix):
            return [dict(re.findall(r"(\w+)=([\d.]+)(?=\s|$)",line))
                    for line in re.findall(re.escape(prefix)+r"([^\r\n]+)",section)]
        admissions=fields_in("WDS Vulkan NVMe admission: ")
        queues=fields_in("WDS Vulkan NVMe queue: ")
        timings=fields_in("WDS Vulkan NVMe timing: ")
        gpu_rows=fields_in("WDS Vulkan NVMe gpu_publication: ")
        gpu_details=fields_in("WDS Vulkan GPU ingress detail: ")
        phases=fields_in("WDS pool phase: ")
        phase=phases[-1] if phases else {}
        metadata_rows=fields_in("WDS Vulkan metadata cache: ")
        metadata_cache={k:float(v) if "." in v else int(v)
                        for k,v in (metadata_rows[-1] if metadata_rows else {}).items()}
        init_phases={}
        for name,value in re.findall(r"WDS Vulkan model phase: phase=(\w+) ms=([\d.]+)",section):
            init_phases[name]=init_phases.get(name,0.0)+float(value)
        fast_bytes=sum(int(x.get("fast_bytes",0)) for x in admissions)
        n=s.get("candidate_bytes",0)
        clean=(n>0 and s.get("unbuffered_bytes")==n
               and not any(s.get(k,0) for k in ("buffered_bytes","edge_bytes","fallback_bytes","shared_memory_bytes","unbuffered_failures","buffered_failures","skipped")))
        verified=clean and s.get("verified_bytes")==n and fast_bytes==0
        fast=clean and s.get("verified_bytes",0)==0 and fast_bytes==n
        queue_keys=("configured_depth","effective_depth","chunk_bytes","effective_chunk_bytes","inflight_limit_bytes","peak_pending","peak_pending_bytes","inflight_budget_bytes")
        queue={k:max((int(x.get(k,0)) for x in queues),default=0) for k in queue_keys}
        queue["requests"]=sum(int(x.get("requests",0)) for x in queues)
        fields=("hits","misses","reused_bytes","fresh_bytes","retained_bytes","evicted_bytes","returned_buffers")
        passes.append({"pass":int(m[1]),"model":m[2],"load_ms":float(m[3]),"decoded_ms":float(m[4]),
                       **{k:int(m[i+5]) for i,k in enumerate(fields)},
                       "tokens":[int(t) for t in m[12].split(",") if t],
                       "allocation_ms":sum(setup),"candidate_bytes":n,"verified_unbuffered":verified,
                       "fast_unbuffered":fast,"verified_bytes":s.get("verified_bytes",0),"fast_bytes":fast_bytes,
                       "storage_ms":sum(float(x.get("read_ms",0)) for x in fields_in("WDS Vulkan storage v2: ")),
                       "gpu_verify_ms":sum(float(x.get("gpu_verify_ms",0)) for x in timings),
                       "context_ms":float(phase["context_ms"]) if "context_ms" in phase else None,
                       "inference_ms":float(phase["inference_ms"]) if "inference_ms" in phase else None,
                       "release_ms":float(phase["release_ms"]) if "release_ms" in phase else None,
                       "verify_requested":int(phase["verify"]) if "verify" in phase else None,
                       "metadata_cache":metadata_cache,"init_phases_ms":init_phases,
                       "gpu_publication_bytes":sum(int(x.get("gpu_publication_bytes",0)) for x in gpu_rows),
                       "gpu_publication_details":gpu_details,
                       "queue":queue,"pool_events":events,"pool_releases":releases})
    return passes

def check_passes(run, fast_reloads):
    if run is None or run["exit_code"]!=0 or len(run["passes"])!=4:
        return False
    reference={}
    for i,x in enumerate(run["passes"],1):
        if x["pass"]!=i or not x["tokens"]: return False
        first=x["model"] not in reference
        expected_verify=not fast_reloads
        if not x["verified_unbuffered" if expected_verify else "fast_unbuffered"]:
            return False
        if fast_reloads and x["verify_requested"]!=int(expected_verify): return False
        q=x["queue"]
        budget=run.get("inflight_budget_bytes",64*2**20)
        if not 64*2**20<=budget<=256*2**20: return False
        reported=q.get("inflight_budget_bytes",0) or 64*2**20
        if (reported!=budget or not 0<q["inflight_limit_bytes"]<=budget or
            q.get("peak_pending_bytes",0)>q["inflight_limit_bytes"] or
            q["effective_depth"]*q["effective_chunk_bytes"]>budget or
            q["peak_pending"]>q["effective_depth"]): return False
        if first: reference[x["model"]]=(x["tokens"],x["candidate_bytes"])
        elif reference[x["model"]]!=(x["tokens"],x["candidate_bytes"]): return False
    return True

def metadata_hits(run):
    """Require both real parsed-directory and tokenizer hits on repeats."""
    if run is None: return False
    seen=set()
    repeated=0
    for x in run["passes"]:
        m=x["metadata_cache"]
        if m.get("enabled")!=1 or m.get("published")!=1 or not m.get("prefix_bytes"):
            return False
        repeat=x["model"] in seen
        if bool(m.get("metadata_hit"))!=repeat or bool(m.get("vocab_hit"))!=repeat:
            return False
        if repeat: repeated+=1
        seen.add(x["model"])
    return repeated>0

def metadata_compare(baseline, optimized, fast_reloads):
    a,b=baseline["passes"],optimized["passes"]
    same=(check_passes(baseline,fast_reloads) and check_passes(optimized,fast_reloads)
          and metadata_hits(optimized) and
          all(x["metadata_cache"].get("enabled")==0 and
              x["metadata_cache"].get("metadata_hit")==0 and
              x["metadata_cache"].get("vocab_hit")==0 for x in a) and
          all(x["model"]==y["model"] and x["tokens"]==y["tokens"] and
              x["candidate_bytes"]==y["candidate_bytes"] and
              x["verified_unbuffered"]==y["verified_unbuffered"] and
              x["queue"]["configured_depth"]==y["queue"]["configured_depth"] and
              x["queue"]["chunk_bytes"]==y["queue"]["chunk_bytes"] and
              x["queue"]["inflight_budget_bytes"]==y["queue"]["inflight_budget_bytes"] and
              x["reused_bytes"]==y["reused_bytes"] and
              x["fresh_bytes"]==y["fresh_bytes"] and x["hits"]==y["hits"]
              for x,y in zip(a,b)))
    report={"qualified":same,"baseline":baseline,
            "note":"Two exclusive pool sessions with identical IO, weight coverage and verification schedule. No automatic model-server integration. System/drive conditions uncontrolled."}
    if same:
        rows=[]
        for x,y in zip(a,b):
            if not y["metadata_cache"]["metadata_hit"]: continue
            row={"pass":x["pass"],"model":x["model"]}
            for label,p in (("uncached",x),("cached",y)):
                row[label+"_load_ms"]=p["load_ms"]
                row[label+"_storage_ms"]=p["storage_ms"]
                row[label+"_nonstorage_ms"]=p["load_ms"]-p["storage_ms"]-p["gpu_verify_ms"]
                row[label+"_gguf_ms"]=p["init_phases_ms"].get("gguf")
                row[label+"_vocab_ms"]=p["init_phases_ms"].get("vocab")
            rows.append(row)
        report["warm_passes"]=rows
        report["warm_medians"]={key:statistics.median(row[key] for row in rows)
            for key in rows[0] if key.endswith("_ms") and all(row[key] is not None for row in rows)}
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine",type=Path,required=True,help="roots-vulkan-residency-check.exe")
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--other-model",type=Path,help="Optional different compatible decoder GGUF; defaults to same model")
    p.add_argument("--device",default="Vulkan0")
    p.add_argument("--pool-mib",type=int,default=4096)
    p.add_argument("--timeout",type=int,default=600)
    p.add_argument("--pool-only",action="store_true",help="Diagnose pool release without repeating the no-pool control; not full A/B qualification")
    p.add_argument("--prewarm-buffer-bytes",help="CSV of exact prior weight buffer capacities; prepare before timed first load (requires --fast-reloads --gpu-publication-cache --pool-only).")
    p.add_argument("--gpu-publication-cache",action="store_true",help="Test real GPU publication and staging ring reuse on four exclusive loads; requires --pool-only.")
    p.add_argument("--fast-reloads",action="store_true",help="Skip full byte readback on every load, including the initial load; compare repeated greedy tokens.")
    p.add_argument("--compare-metadata-cache",action="store_true",help="Same-pool A/B: cache disabled then enabled; requires --pool-only")
    p.add_argument("--no-metadata-cache",action="store_true",help="Disable parsed GGUF/vocabulary caching for this run")
    opt=p.parse_args()
    if opt.prewarm_buffer_bytes and (not opt.fast_reloads or not opt.gpu_publication_cache or not opt.pool_only):
        p.error("--prewarm-buffer-bytes requires --fast-reloads --gpu-publication-cache --pool-only")
    if opt.prewarm_buffer_bytes and not re.fullmatch(r"[1-9][0-9]*(,[1-9][0-9]*){0,255}",opt.prewarm_buffer_bytes):
        p.error("prewarm profile must contain positive decimal byte capacities")
    if opt.gpu_publication_cache and (not opt.pool_only or opt.compare_metadata_cache):
        p.error("--gpu-publication-cache requires --pool-only without metadata comparison")
    if opt.compare_metadata_cache and (not opt.pool_only or opt.no_metadata_cache):
        p.error("--compare-metadata-cache requires --pool-only and is incompatible with --no-metadata-cache")
    if not 1<=opt.pool_mib<=65536 or not re.fullmatch(r"Vulkan\d+",opt.device):
        p.error("pool budget 1..65536 MiB and Vulkan device required")
    try:
        budget_mib=int(os.environ.get("WDS_NVME_INFLIGHT_MIB","256" if opt.gpu_publication_cache else "64"))
    except ValueError:
        p.error("WDS_NVME_INFLIGHT_MIB must be 64..256")
    if not 64<=budget_mib<=256: p.error("WDS_NVME_INFLIGHT_MIB must be 64..256")
    exe=opt.engine.resolve(strict=True)
    a=opt.model.resolve(strict=True)
    b=(opt.other_model or opt.model).resolve(strict=True)
    folder=Path(tempfile.mkdtemp(prefix="wds-vulkan-pool-"))
    def run(name,mib,cache=None):
        log=folder/(name+".log")
        print(f"{name}: A -> B -> A -> A, pool={mib} MiB; log={log}",flush=True)
        with log.open("w",encoding="utf-8") as f:
            args=[str(exe),str(a),str(b),opt.device,str(mib)]
            if opt.fast_reloads: args.append("--fast-reloads")
            env=os.environ.copy()
            env.pop("WDS_NVME_PREWARM_BUFFER_BYTES",None)
            if opt.prewarm_buffer_bytes: env["WDS_NVME_PREWARM_BUFFER_BYTES"]=opt.prewarm_buffer_bytes
            if opt.gpu_publication_cache:
                env.update({"WDS_NVME_GPU_PUBLICATION":"1","WDS_NVME_GPU_PUBLICATION_FAST":"1","WDS_NVME_GPU_PUBLICATION_CACHE":"1",
                            "WDS_NVME_INFLIGHT_MIB":str(budget_mib)})
                env.setdefault("WDS_NVME_CHUNK_KIB","65536")
                env.setdefault("WDS_NVME_QUEUE_DEPTH","4")
            if cache is not None: env["WDS_NVME_METADATA_CACHE"]="1" if cache else "0"
            elif opt.no_metadata_cache: env["WDS_NVME_METADATA_CACHE"]="0"
            proc=subprocess.run(args,cwd=exe.parent,env=env,
                                stdout=f,stderr=subprocess.STDOUT,timeout=opt.timeout)
        passes=parse(log)
        result={"exit_code":proc.returncode,"passes":passes,"log":str(log),"inflight_budget_bytes":budget_mib*2**20}
        if proc.returncode or len(passes)!=4:
            tail=log.read_text(encoding="utf-8",errors="replace").splitlines()[-100:]
            result["exit_hex"]=f"0x{proc.returncode & 0xffffffff:08X}"
            result["failure_tail"]=tail
            print(f"{name} did not finish: {result['exit_hex']} ({len(passes)} passes). Native log: {log}",flush=True)
            print("\n".join(tail),flush=True)
        return result
    probe=subprocess.run([str(exe),"--pool-capabilities"],cwd=exe.parent,
                         stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace",timeout=60)
    print(probe.stdout,flush=True)
    if probe.returncode or "backend_v7=1" not in probe.stdout:
        p.error("Pool-v7 backend not loaded; rebuild matching binaries with -ResidencyCheck")
    if opt.prewarm_buffer_bytes and "prewarm=1" not in probe.stdout:
        p.error("Prewarm support missing; rebuild with -ResidencyCheck")
    if opt.gpu_publication_cache and "gpu_ingress_cache=1" not in probe.stdout:
        p.error("GPU ingress cache support missing; rebuild matching DLLs with -ResidencyCheck")
    if opt.fast_reloads and ("fast_reloads=1" not in probe.stdout or "fast_initial_load=1" not in probe.stdout):
        p.error("All-pass fast loading support missing; rebuild with -ResidencyCheck")
    if (opt.compare_metadata_cache or opt.no_metadata_cache) and "metadata_cache=1" not in probe.stdout:
        p.error("Metadata-cache support missing; rebuild with -ResidencyCheck")
    control=None if opt.pool_only else run("control",0)
    uncached=run("pool-metadata-off",opt.pool_mib,False) if opt.compare_metadata_cache else None
    pooled=run("pooled",opt.pool_mib,True if opt.compare_metadata_cache else None)
    c,r=control["passes"] if control else [],pooled["passes"]
    observed=(check_passes(pooled,opt.fast_reloads) and
              all(x["retained_bytes"]<=opt.pool_mib*2**20 for x in r)
              and r[-1]["hits"]>0 and r[-1]["reused_bytes"]>0)
    if opt.gpu_publication_cache:
        details=[row for x in r for row in x["gpu_publication_details"]]
        prewarm_rows=re.findall(r"WDS Vulkan pool prewarm: ([^\r\n]+)",Path(pooled["log"]).read_text(encoding="utf-8",errors="replace"))
        prewarm=dict(re.findall(r"(\w+)=([\d.]+)",prewarm_rows[0])) if len(prewarm_rows)==1 else {}
        pooled["prewarm"]=prewarm
        prewarm_ok=(not opt.prewarm_buffer_bytes or
                    (bool(prewarm) and int(prewarm.get("bytes",0))==sum(map(int,opt.prewarm_buffer_bytes.split(",")))
                     and int(prewarm.get("buffers",0))==len(opt.prewarm_buffer_bytes.split(","))
                     and bool(r) and r[0]["hits"]==int(prewarm["buffers"]) and r[0]["misses"]==0))
        cache_ok=(prewarm_ok and len(r)==4 and all(x["gpu_publication_bytes"]>0 and x["gpu_publication_details"] for x in r)
                  and bool(details) and all(x.get("cache_enabled")=="1" for x in details)
                  and details[0].get("cache_hit")==("1" if opt.prewarm_buffer_bytes else "0") and all(x.get("cache_hit")=="1" for x in details[1:])
                  and "WDS Vulkan GPU ingress cache: trimmed=1" in Path(pooled["log"]).read_text(encoding="utf-8",errors="replace"))
        pooled["gpu_ingress_cache_observed"]=cache_ok
        observed=observed and cache_ok
    comparison_ok=(observed and check_passes(control,opt.fast_reloads) and
                   all(x["model"]==y["model"] and x["candidate_bytes"]==y["candidate_bytes"]
                       and x["tokens"]==y["tokens"] and x["hits"]==0
                       for x,y in zip(c,r)))
    qualified=comparison_ok and not opt.fast_reloads
    fast_reload_qualified=comparison_ok and opt.fast_reloads
    report={"qualified":qualified,"pool_observed":observed,"pool_only":opt.pool_only,"pool_mib":opt.pool_mib,
            "fast_reloads":opt.fast_reloads,"fast_reload_observed":observed and opt.fast_reloads,
            "fast_reload_qualified":fast_reload_qualified,"control":control,"pooled":pooled,
            "metadata_cache_observed":observed and metadata_hits(pooled),
            "native_p2p_qualified":False,"note":"Exclusive same-process session. No KV, live inference paging or reuse of weight contents. Fast mode skips byte readback on every load; repeated greedy tokens must match the first observed output for each model. Token parity is not byte qualification. Cache/driver contention uncontrolled."}
    if observed:
        warm=[x for x in r if x["hits"]>0 and (not opt.fast_reloads or x["fast_unbuffered"])]
        if warm:
            report["warm_medians"]={key:statistics.median(x[key] for x in warm)
                for key in ("load_ms","decoded_ms","allocation_ms","storage_ms","gpu_verify_ms")}
            report["warm_medians"]["nonstorage_ms"]=statistics.median(x["load_ms"]-x["storage_ms"]-x["gpu_verify_ms"] for x in warm)
            for phase in ("gguf","model_devices","hparams","vocab","model_info","tensors"):
                if all(phase in x["init_phases_ms"] for x in warm):
                    report["warm_medians"][phase+"_ms"]=statistics.median(x["init_phases_ms"][phase] for x in warm)
    if uncached is not None:
        report["metadata_cache_comparison"]=metadata_compare(uncached,pooled,opt.fast_reloads)
        observed=observed and report["metadata_cache_comparison"]["qualified"]
    if comparison_ok:
        report["comparison"]=[{"pass":x["pass"],"verify":x["verified_unbuffered"],
                               "control_alloc_ms":x["allocation_ms"],"pooled_alloc_ms":y["allocation_ms"],
                               "control_load_ms":x["load_ms"],"pooled_load_ms":y["load_ms"],
                               "reused_bytes_this_pass":y["reused_bytes"]-(r[i-1]["reused_bytes"] if i else 0)}
                              for i,(x,y) in enumerate(zip(c,r))]
    (folder/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
    print("Report:",folder/"report.json")
    return 0 if (observed if opt.pool_only else comparison_ok) else 1

if __name__=="__main__":
    raise SystemExit(main())
