"""Qualify real in-process Vulkan allocation reuse against a no-pool control.

Runs only the supplied native test executable. Each pass must load the
entire admitted payload with unbuffered reads and match greedy tokens.
Default mode verifies all bytes on every load. Optional fast reloads
verify the first load of each model in each process, then compare later
no-readback reloads. No model file is modified.
"""
import argparse
import json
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
        phases=fields_in("WDS pool phase: ")
        phase=phases[-1] if phases else {}
        fast_bytes=sum(int(x.get("fast_bytes",0)) for x in admissions)
        n=s.get("candidate_bytes",0)
        clean=(n>0 and s.get("unbuffered_bytes")==n
               and not any(s.get(k,0) for k in ("buffered_bytes","edge_bytes","fallback_bytes","shared_memory_bytes","unbuffered_failures","buffered_failures","skipped")))
        verified=clean and s.get("verified_bytes")==n and fast_bytes==0
        fast=clean and s.get("verified_bytes",0)==0 and fast_bytes==n
        queue_keys=("configured_depth","effective_depth","chunk_bytes","effective_chunk_bytes","inflight_limit_bytes","peak_pending")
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
                       "queue":queue,"pool_events":events,"pool_releases":releases})
    return passes

def check_passes(run, fast_reloads):
    if run is None or run["exit_code"]!=0 or len(run["passes"])!=4:
        return False
    reference={}
    for i,x in enumerate(run["passes"],1):
        if x["pass"]!=i or not x["tokens"]: return False
        first=x["model"] not in reference
        expected_verify=not fast_reloads or first
        if not x["verified_unbuffered" if expected_verify else "fast_unbuffered"]:
            return False
        if fast_reloads and x["verify_requested"]!=int(expected_verify): return False
        if x["queue"]["inflight_limit_bytes"]>64*2**20: return False
        if first: reference[x["model"]]=(x["tokens"],x["candidate_bytes"])
        elif reference[x["model"]]!=(x["tokens"],x["candidate_bytes"]): return False
    return True

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine",type=Path,required=True,help="roots-vulkan-residency-check.exe")
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--other-model",type=Path,help="Optional different compatible decoder GGUF; defaults to same model")
    p.add_argument("--device",default="Vulkan0")
    p.add_argument("--pool-mib",type=int,default=4096)
    p.add_argument("--timeout",type=int,default=600)
    p.add_argument("--pool-only",action="store_true",help="Diagnose pool release without repeating the no-pool control; not full A/B qualification")
    p.add_argument("--fast-reloads",action="store_true",help="Verify each model on first use, then benchmark no-readback reloads; separate qualification status")
    opt=p.parse_args()
    if not 1<=opt.pool_mib<=65536 or not re.fullmatch(r"Vulkan\d+",opt.device):
        p.error("pool budget 1..65536 MiB and Vulkan device required")
    exe=opt.engine.resolve(strict=True)
    a=opt.model.resolve(strict=True)
    b=(opt.other_model or opt.model).resolve(strict=True)
    folder=Path(tempfile.mkdtemp(prefix="wds-vulkan-pool-"))
    def run(name,mib):
        log=folder/(name+".log")
        print(f"{name}: A -> B -> A -> A, pool={mib} MiB; log={log}",flush=True)
        with log.open("w",encoding="utf-8") as f:
            args=[str(exe),str(a),str(b),opt.device,str(mib)]
            if opt.fast_reloads: args.append("--fast-reloads")
            proc=subprocess.run(args,cwd=exe.parent,
                                stdout=f,stderr=subprocess.STDOUT,timeout=opt.timeout)
        passes=parse(log)
        return {"exit_code":proc.returncode,"passes":passes,"log":str(log)}
    probe=subprocess.run([str(exe),"--pool-capabilities"],cwd=exe.parent,
                         stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace",timeout=60)
    print(probe.stdout,flush=True)
    if probe.returncode or "backend_v7=1" not in probe.stdout:
        p.error("Pool-v7 backend not loaded; rebuild matching binaries with -ResidencyCheck")
    if opt.fast_reloads and "fast_reloads=1" not in probe.stdout:
        p.error("Fast reload support missing; rebuild with -ResidencyCheck")
    control=None if opt.pool_only else run("control",0)
    pooled=run("pooled",opt.pool_mib)
    c,r=control["passes"] if control else [],pooled["passes"]
    observed=(check_passes(pooled,opt.fast_reloads) and
              all(x["retained_bytes"]<=opt.pool_mib*2**20 for x in r)
              and r[-1]["hits"]>0 and r[-1]["reused_bytes"]>0)
    comparison_ok=(observed and check_passes(control,opt.fast_reloads) and
                   all(x["model"]==y["model"] and x["candidate_bytes"]==y["candidate_bytes"]
                       and x["tokens"]==y["tokens"] and x["hits"]==0
                       for x,y in zip(c,r)))
    qualified=comparison_ok and not opt.fast_reloads
    fast_reload_qualified=comparison_ok and opt.fast_reloads
    report={"qualified":qualified,"pool_observed":observed,"pool_only":opt.pool_only,"pool_mib":opt.pool_mib,
            "fast_reloads":opt.fast_reloads,"fast_reload_observed":observed and opt.fast_reloads,
            "fast_reload_qualified":fast_reload_qualified,"control":control,"pooled":pooled,
            "native_p2p_qualified":False,"note":"Exclusive same-process session. No KV, live inference paging or reuse of weight contents. Fast reloads skip byte readback only after a verified first load and must match its greedy tokens. Cache/driver contention uncontrolled."}
    if observed:
        warm=[x for x in r if x["hits"]>0 and (not opt.fast_reloads or x["fast_unbuffered"])]
        if warm:
            report["warm_medians"]={key:statistics.median(x[key] for x in warm)
                for key in ("load_ms","decoded_ms","allocation_ms","storage_ms","gpu_verify_ms")}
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
