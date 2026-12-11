"""Qualify real in-process Vulkan allocation reuse against a no-pool control.

Runs only the supplied native test executable. Each pass must load the
entire admitted payload with verified unbuffered reads and match greedy
tokens against the corresponding control pass. No model file is modified.
"""
import argparse
import json
from pathlib import Path
import re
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
        n=s.get("candidate_bytes",0)
        verified=(n>0 and s.get("unbuffered_bytes")==s.get("verified_bytes")==n
                  and not any(s.get(k,0) for k in ("buffered_bytes","edge_bytes","fallback_bytes","shared_memory_bytes","unbuffered_failures","buffered_failures","skipped")))
        fields=("hits","misses","reused_bytes","fresh_bytes","retained_bytes","evicted_bytes","returned_buffers")
        passes.append({"pass":int(m[1]),"model":m[2],"load_ms":float(m[3]),"decoded_ms":float(m[4]),
                       **{k:int(m[i+5]) for i,k in enumerate(fields)},
                       "tokens":[int(t) for t in m[12].split(",") if t],
                       "allocation_ms":sum(setup),"candidate_bytes":n,"verified_unbuffered":verified,
                       "pool_events":events,"pool_releases":releases})
    return passes

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine",type=Path,required=True,help="roots-vulkan-residency-check.exe")
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--other-model",type=Path,help="Optional different compatible decoder GGUF; defaults to same model")
    p.add_argument("--device",default="Vulkan0")
    p.add_argument("--pool-mib",type=int,default=4096)
    p.add_argument("--timeout",type=int,default=600)
    p.add_argument("--pool-only",action="store_true",help="Diagnose pool release without repeating the no-pool control; not full A/B qualification")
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
            proc=subprocess.run([str(exe),str(a),str(b),opt.device,str(mib)],cwd=exe.parent,
                                stdout=f,stderr=subprocess.STDOUT,timeout=opt.timeout)
        passes=parse(log)
        return {"exit_code":proc.returncode,"passes":passes,"log":str(log)}
    probe=subprocess.run([str(exe),"--pool-capabilities"],cwd=exe.parent,
                         stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace",timeout=60)
    print(probe.stdout,flush=True)
    if probe.returncode or "backend_v7=1" not in probe.stdout:
        p.error("Pool-v7 backend not loaded; rebuild matching binaries with -ResidencyCheck")
    control=None if opt.pool_only else run("control",0)
    pooled=run("pooled",opt.pool_mib)
    c,r=control["passes"] if control else [],pooled["passes"]
    pool_observed=(pooled["exit_code"]==0 and len(r)==4 and
                   all(x["verified_unbuffered"] and x["retained_bytes"]<=opt.pool_mib*2**20 for x in r)
                   and r[-1]["hits"]>0 and r[-1]["reused_bytes"]>0)
    # Preserve strict A/B qualification; pool-only is explicitly not it.
    qualified=(control is not None and control["exit_code"]==pooled["exit_code"]==0 and len(c)==len(r)==4
               and all(x["verified_unbuffered"] and y["verified_unbuffered"]
                       and x["model"]==y["model"] and x["candidate_bytes"]==y["candidate_bytes"]
                       and x["tokens"]==y["tokens"] and x["hits"]==0
                       and y["retained_bytes"]<=opt.pool_mib*2**20
                       for x,y in zip(c,r))
               and r[-1]["hits"]>0 and r[-1]["reused_bytes"]>0)
    report={"qualified":qualified,"pool_observed":pool_observed,"pool_only":opt.pool_only,"pool_mib":opt.pool_mib,"control":control,"pooled":pooled,
            "native_p2p_qualified":False,"note":"Explicit exclusive same-process session. No KV, live inference paging, cross-process GPU sharing, or reuse of weight contents. Full byte verification included in timings."}
    if qualified:
        report["comparison"]=[{"pass":x["pass"],"control_alloc_ms":x["allocation_ms"],"pooled_alloc_ms":y["allocation_ms"],
                               "control_load_ms":x["load_ms"],"pooled_load_ms":y["load_ms"],
                               "reused_bytes_this_pass":y["reused_bytes"]-(r[i-1]["reused_bytes"] if i else 0)}
                              for i,(x,y) in enumerate(zip(c,r))]
    (folder/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
    print("Report:",folder/"report.json")
    return 0 if (pool_observed if opt.pool_only else qualified) else 1

if __name__=="__main__":
    raise SystemExit(main())
