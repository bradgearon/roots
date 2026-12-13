#!/usr/bin/env python3
"""Repeated real-prompt native CPU/GPU benchmark; no warmup or weight readback."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

def pair(s):
    try:
        x,y=map(int,s.split(":"))
        if not 1<=x<=1024 or not 1<=y<=1024: raise ValueError()
        return x,y
    except ValueError:
        raise argparse.ArgumentTypeError("threads must be decode:batch positive integers")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine",required=True,type=Path)
    p.add_argument("--model",required=True,type=Path)
    p.add_argument("--map",required=True,type=Path)
    p.add_argument("--other-engine",type=Path,help="Optional ordinary CUDA comparison")
    p.add_argument("--other-device",default="CUDA0")
    p.add_argument("--threads",type=pair,nargs="+",default=[(16,24),(20,20),(20,24),(24,24)])
    p.add_argument("--gpu-layers",nargs="+",default=["auto"])
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--load-order",choices=("file","layer"),default="file")
    p.add_argument("--host-storage-depth",type=int,default=4)
    p.add_argument("--host-storage-chunk-kib",type=int,default=16384)
    p.add_argument("--host-storage-inflight-mib",type=int,default=64)
    p.add_argument("--cpu-mask")
    p.add_argument("--cpu-mask-batch")
    p.add_argument("--cpu-strict",action="store_true")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if not 1<=a.repeats<=20: p.error("repeats must be 1..20")
    folder=a.out.resolve() if a.out else Path(tempfile.mkdtemp(prefix="roots-native-tune-"))
    folder.mkdir(parents=True,exist_ok=True)
    smoke=Path(__file__).with_name("devstral-striped-smoke.py")
    engines=[("roots",a.engine,"Vulkan0")]
    if a.other_engine: engines.append(("control",a.other_engine,a.other_device))
    profiles=[(label,exe,device,ngl,t,b) for ngl in a.gpu_layers for t,b in a.threads for label,exe,device in engines]
    records=[];reference=None
    for rep in range(a.repeats):
        # Reverse alternate passes to reduce systematic run-order bias.
        for i,(label,exe,device,ngl,t,b) in enumerate(profiles if rep%2==0 else reversed(profiles)):
            dest=folder/f"r{rep+1:02d}-{i+1:03d}-{label}-{ngl}-{t}-{b}"
            cmd=[sys.executable,str(smoke),"--engine",str(exe),"--model",str(a.model),
                 "--placement","native","--device",device,"--gpu-layers",ngl,
                 "--threads",str(t),"--threads-batch",str(b),"--context","2048","--tokens","96","--out",str(dest)]
            if label=="roots":
                cmd+=["--map",str(a.map),"--striped-cpu","--parallel-host","--storage-depth","8",
                      "--storage-chunk-kib","65536","--storage-inflight-mib","512","--striped-schedule","adaptive",
                      "--load-order",a.load_order,"--host-storage-depth",str(a.host_storage_depth),
                      "--host-storage-chunk-kib",str(a.host_storage_chunk_kib),
                      "--host-storage-inflight-mib",str(a.host_storage_inflight_mib)]
            else: cmd+=["--normal-engine"]
            if a.cpu_mask: cmd+=["--cpu-mask",a.cpu_mask]
            if a.cpu_mask_batch: cmd+=["--cpu-mask-batch",a.cpu_mask_batch]
            if a.cpu_strict: cmd+=["--cpu-strict"]
            print(f"\n{label} repeat={rep+1} gpu_layers={ngl} threads={t}:{b}",flush=True)
            status=subprocess.run(cmd).returncode
            path=dest/"report.json"
            row=json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
            tokens=row.get("tokens")
            complete=bool(status==0 and row.get("stream_completed") and tokens)
            if complete and reference is None: reference=tokens
            same=bool(complete and tokens==reference)
            timing=row.get("timings",{})
            records.append(dict(engine=label,gpu_layers=ngl,threads=t,threads_batch=b,repeat=rep+1,
                report=str(path),exit_code=status,complete=complete,tokens_match=same,
                ready_ms=row.get("ready_ms"),ttft_ms=row.get("ttft_ms"),request_ms=row.get("request_ms"),
                prompt_tps=timing.get("prompt_per_second"),generation_tps=timing.get("predicted_per_second"),
                striped_gpu_bytes=row.get("striped_gpu_bytes"),striped_host_bytes=row.get("striped_host_bytes"),
                offloaded_layer_rows=row.get("offloaded_layer_rows")))
    summary=[]
    for label,exe,device,ngl,t,b in profiles:
        rs=[r for r in records if (r["engine"],r["gpu_layers"],r["threads"],r["threads_batch"])==(label,ngl,t,b)]
        valid=[r for r in rs if r["complete"] and r["tokens_match"]]
        result=dict(engine=label,gpu_layers=ngl,threads=t,threads_batch=b,valid_runs=len(valid),runs=len(rs))
        if valid:
            for key in ("ready_ms","ttft_ms","request_ms","prompt_tps","generation_tps"):
                vals=[r[key] for r in valid if r[key] is not None]
                result[key]=statistics.median(vals) if vals else None
            result["cold_total_ms"]=statistics.median(r["ready_ms"]+r["request_ms"] for r in valid)
        summary.append(result)
    summary.sort(key=lambda r:(r["valid_runs"]!=r["runs"],r.get("cold_total_ms",float("inf"))))
    payload=dict(note="Fresh process each trial, no synthetic warmup. OS file caches may persist. Auto layer placements may differ. Ranking by median startup plus full request; token mismatches excluded.",
                 profiles=summary,records=records)
    out=folder/"summary.json"
    out.write_text(json.dumps(payload,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))
    print("Summary:",out)
    return 0 if all(r["complete"] and r["tokens_match"] for r in records) else 1

if __name__=="__main__":
    raise SystemExit(main())
