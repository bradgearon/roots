#!/usr/bin/env python3
"""ABBA qualification: basic compact prefix versus the qualified tuned profile."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--map",type=Path,required=True)
    p.add_argument("--pairs",type=int,default=2)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if not 1<=a.pairs<=10:
        p.error("pairs must be 1..10")
    for path in (a.engine,a.model,a.map):
        if not path.is_file():
            p.error(f"missing file: {path}")
    root=a.out.resolve() if a.out else Path(tempfile.mkdtemp(prefix="roots-array-graph-"))
    root.mkdir(parents=True,exist_ok=True)
    smoke=Path(__file__).with_name("devstral-striped-smoke.py")
    common=["--engine",str(a.engine.resolve()),"--model",str(a.model.resolve()),
            "--map",str(a.map.resolve()),"--require-graph-pipe"]
    baseline=["--placement","native","--device","Vulkan0","--gpu-layers","31",
              "--striped-cpu","--shared-storage","--early-range-acquire","--early-async-acquire",
              "--early-gpu-worker","--early-gpu-resident","--early-prefix-compact",
              "--load-order","layer-fine","--storage-depth","8","--storage-chunk-kib","65536",
              "--storage-inflight-mib","512","--striped-schedule","adaptive",
              "--threads","20","--threads-batch","24","--context","2048","--tokens","96",
              "--gpu-timestamps","--inference-timestamps"]
    tuned=["--profile","devstral-24b-q6k-5080"]
    rows=[]
    reference=None
    for i in range(a.pairs):
        for mode in (("baseline","tuned") if i%2==0 else ("tuned","baseline")):
            dest=root/f"pair-{i+1:02d}-{mode}"
            dest.mkdir(exist_ok=False)
            print(f"pair={i+1} mode={mode} directory={dest}",flush=True)
            with (dest/"console.log").open("w",encoding="utf-8") as log:
                result=subprocess.run([sys.executable,str(smoke),*common,
                    *(baseline if mode=="baseline" else tuned),"--out",str(dest)],
                    stdout=log,stderr=subprocess.STDOUT,timeout=600)
            path=dest/"report.json"
            report=json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            timing=report.get("timings",{})
            gpu=report.get("early_gpu_layer_rows",[])
            signature=(report.get("tokens"),timing.get("prompt_n"),
                       report.get("device_local_gpu_bytes"),report.get("striped_host_bytes"),
                       report.get("early_prefix_reused_layers"),report.get("early_gpu_prefix_reused_layers"))
            ok=bool(result.returncode==0 and report.get("request_completed") and
                report.get("graph_pipe_publication_observed") and report.get("early_prefix_compact_observed") and
                report.get("early_gpu_worker_observed") and report.get("no_weight_reload") and
                signature[0] and signature[1]==27 and signature[4:]==(39,29) and
                len(gpu)==29 and all(row["retired"] for row in gpu))
            if mode=="tuned":
                ok=ok and bool(report.get("early_token_delivery_observed") and
                               report.get("early_first_logits_reuse_observed") and
                               report.get("early_kv_resident_observed"))
            if reference is None and ok:
                reference=signature
            ok=ok and reference==signature
            ms=report.get("striped_host_ms")
            n=report.get("adaptive_schedule_completed_bytes")
            row=dict(pair=i+1,mode=mode,qualified=ok,report=str(path),
                     storage_ms=ms,storage_GBps=n/ms/1e6 if n and ms else None,
                     ready_ms=report.get("ready_ms"),http_ttft_ms=report.get("ttft_ms"),
                     launch_to_http_token_ms=report.get("launch_to_first_token_ms"),
                     private_early_token_ms=report.get("early_token_launch_ms"),
                     prompt_ms=timing.get("prompt_ms"),generation_tps=timing.get("predicted_per_second"),
                     reused_layers=signature[4],gpu_layers=signature[5],
                     graph_gate=report.get("graph_pipe_publication_observed"),
                     kv_upload_bytes=report.get("early_prefix_kv_upload_bytes"),
                     gpu_diagnostic_readback_bytes=report.get("early_gpu_resident_diagnostic_readback_bytes"),
                     first_gpu_layer_ms=gpu[0]["end_ms"]-gpu[0]["start_ms"] if gpu else None,
                     last_gpu_layer_finish_ms=gpu[-1]["finish_ms"] if gpu else None,
                     ingress_end_ms=gpu[-1]["ingress_end_ms"] if gpu else None)
            rows.append(row)
            (root/"summary.json").write_text(json.dumps({"runs":rows},indent=2),encoding="utf-8")
            print(json.dumps(row),flush=True)
            if not ok:
                print("Qualification failed; inspect "+str(dest/"console.log"),file=sys.stderr)
                return 1
    metrics=("storage_ms","storage_GBps","ready_ms","http_ttft_ms","launch_to_http_token_ms",
             "private_early_token_ms","prompt_ms","generation_tps","kv_upload_bytes",
             "gpu_diagnostic_readback_bytes","first_gpu_layer_ms")
    medians={}
    for mode in ("baseline","tuned"):
        medians[mode]={}
        for key in metrics:
            values=[r[key] for r in rows if r["mode"]==mode and r[key] is not None]
            medians[mode][key]=statistics.median(values) if values else None
    summary={"qualified":True,"token_parity":True,"runs":rows,"medians":medians}
    (root/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(medians,indent=2))
    print("Report:",root/"summary.json")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
