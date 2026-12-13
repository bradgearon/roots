#!/usr/bin/env python3
"""Rank actual Devstral completions. Each trial owns its own server; no weight readback."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("engine","model","map"): p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--context",type=int,default=2048)
    p.add_argument("--tokens",type=int,default=96)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--threads",type=int,default=8)
    p.add_argument("--timeout",type=int,default=300)
    p.add_argument("--out",type=Path)
    p.add_argument("--min-host-layers",type=int,default=12)
    a=p.parse_args()
    if not 1<=a.repeats<=10 or not 1<=a.min_host_layers<=16 or a.threads<1:
        p.error("invalid repeats, minimum host layers or threads")
    out=a.out.resolve() if a.out else Path(tempfile.mkdtemp(prefix="roots-devstral-tune-"))
    out.mkdir(parents=True,exist_ok=True)
    smoke=Path(__file__).with_name("devstral-striped-smoke.py")
    profiles=[
        ("baseline",16,0,"",False),("lookahead",16,512,"",False),
        ("cpu4",16,512,"0,2,4,6",False),
        ("lookahead14",14,512,"",False),
        ("lookahead12",12,512,"",False),
        ("lookahead12-spec",12,512,"",True),
    ]
    profiles=[x for x in profiles if x[1]>=a.min_host_layers]
    results=[]
    reference=None
    for repeat in range(a.repeats):
        for name,layers,look,cpu,spec in (profiles if repeat%2==0 else list(reversed(profiles))):
            folder=out/f"{name}-{repeat+1}"
            cmd=[sys.executable,str(smoke),"--engine",str(a.engine.resolve()),"--model",str(a.model.resolve()),
                 "--map",str(a.map.resolve()),"--host-layers",str(layers),"--lookahead-mib",str(look),
                 "--threads",str(a.threads),"--context",str(a.context),"--tokens",str(a.tokens),
                 "--timeout",str(a.timeout),"--out",str(folder)]
            if cpu: cmd+=["--cpu-layers",cpu]
            if spec: cmd+=["--spec"]
            print(f"\n=== {name} trial {repeat+1} ===",flush=True)
            proc=subprocess.run(cmd,check=False)
            row={"profile":name,"repeat":repeat+1,"exit":proc.returncode}
            try:
                r=json.loads((folder/"report.json").read_text(encoding="utf-8"))
                t=r.get("timings",{})
                tokens=r.get("tokens",[])
                if name=="baseline" and reference is None and proc.returncode==0 and tokens:
                    reference=tokens
                row.update(tps=t.get("predicted_per_second"),ttft_ms=r.get("ttft_ms"),
                    request_ms=r.get("request_ms"),copy_bytes=r.get("request_host_copy_bytes",{}).get("async"),
                    lookahead_copies=r.get("lookahead_copies",0),cpu_overlap=r.get("cpu_overlap_submissions",0),
                    tokens=tokens,complete=r.get("stream_completed",False),error=r.get("error"))
            except (OSError,ValueError) as e: row["error"]=str(e)
            results.append(row)
            (out/"runs.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    summary=[]
    for name,*_ in profiles:
        rows=[r for r in results if r["profile"]==name]
        ok=[r for r in rows if r.get("exit")==0 and r.get("complete") and r.get("tps") and reference and r.get("tokens")==reference]
        summary.append({"profile":name,"matched":len(ok),"trials":len(rows),
            "median_tps":statistics.median(r["tps"] for r in ok) if ok else None,
            "median_ttft_ms":statistics.median(r["ttft_ms"] for r in ok) if ok else None,
            "median_copy_GB":statistics.median(r["copy_bytes"]/1e9 for r in ok) if ok else None})
    summary.sort(key=lambda r:r["median_tps"] or 0,reverse=True)
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    for r in summary: print(json.dumps(r))
    print("Results:",out)
    return 0 if any(r["matched"]==a.repeats for r in summary) else 1

if __name__=="__main__":
    raise SystemExit(main())
