#!/usr/bin/env python3
"""Alternate automatic fitting and explicit placement in separate processes."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-gpu-layers",type=int,required=True,
                        help="Known-good explicit llama.cpp offload count, including output layer")
    parser.add_argument("--stage",choices=("placement","reserve"),default="placement",
                        help="Compare auto vs fixed placement, or ordinary vs fast reserve at fixed placement")
    parser.add_argument("--repeat",type=int,default=3)
    parser.add_argument("--out",type=Path)
    parser.add_argument("smoke_args",nargs=argparse.REMAINDER,
                        help="Pass smoke arguments after --; placement, GPU count and out are owned here")
    a=parser.parse_args()
    args=a.smoke_args[1:] if a.smoke_args[:1]==["--"] else a.smoke_args
    if a.repeat<1 or a.fixed_gpu_layers<1:
        parser.error("positive repeat and fixed GPU layer count required")
    if any(x.split("=",1)[0] in ("--gpu-layers","--placement","--out","--normal-engine","--mistral3-reserve-fast") for x in args):
        parser.error("the paired harness owns placement, GPU count and output")
    if "--early-prefix-compact" not in args:
        parser.error("pass --early-prefix-compact to qualify the same inference path")
    root=a.out.resolve() if a.out else Path(tempfile.mkdtemp(prefix="roots-devstral-startup-pair-"))
    root.mkdir(parents=True,exist_ok=True)
    smoke=Path(__file__).with_name("devstral-striped-smoke.py")
    rows=[]
    control,tuned=("auto","fixed") if a.stage=="placement" else ("ordinary","fast")
    reference=None
    for i in range(a.repeat):
        pair={}
        for label in ((control,tuned) if i%2==0 else (tuned,control)):
            print(f"Pair {i+1}/{a.repeat}: {label}",flush=True)
            dest=root/f"pair-{i+1:02d}-{label}"
            dest.mkdir(exist_ok=False)
            cmd=[sys.executable,str(smoke),*args,"--placement","native",
                 "--gpu-layers","auto" if label=="auto" else str(a.fixed_gpu_layers),
                 "--out",str(dest)]
            if a.stage=="reserve" and label==tuned:
                cmd.append("--mistral3-reserve-fast")
            with (dest/"console.log").open("w",encoding="utf-8") as log:
                result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
            report_path=dest/"report.json"
            report=json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
            timing=report.get("timings") or {}
            row=dict(pair=i+1,config=label,exit_code=result.returncode,report=str(report_path),
                     ready_ms=report.get("ready_ms"),ttft_ms=report.get("ttft_ms"),
                     launch_to_first_token_ms=report.get("launch_to_first_token_ms"),
                     prompt_tps=timing.get("prompt_per_second"),generation_tps=timing.get("predicted_per_second"),
                     model_passes=len(report.get("startup_model_passes",[])),
                     pre_final_model_phase_ms=report.get("startup_pre_final_model_phase_ms"),
                     gpu_bytes=report.get("device_local_gpu_bytes"),host_bytes=report.get("striped_host_bytes"),
                     prefix_layers=report.get("early_prefix_reused_layers"),
                     gpu_prefix_layers=report.get("early_gpu_prefix_reused_layers"),
                     reserve_ms=sum(x["ms"] for x in report.get("startup_reserve_totals",[]) if not x["no_alloc"]),
                     reserve_probe_ms=sum(x["probe_ms"] for x in report.get("startup_reserve_phases",[])),
                     skipped_probes=sum(x["skipped"] for x in report.get("mistral3_reserve_fast_rows",[])))
            row["completed"]=bool(result.returncode==0 and report.get("request_completed") and
                report.get("fast_observed") and report.get("early_prefix_compact_observed") and
                report.get("shared_storage_observed") and report.get("device_local_observed") and
                report.get("no_weight_reload") and report.get("tokens") and
                row["launch_to_first_token_ms"] is not None and
                (row["gpu_bytes"] or 0)>0 and (row["host_bytes"] or 0)>0)
            # Weight placement, exact admitted prefix, output IDs and prompt
            # count must agree before comparing speed. No automatic fallback
            # from a failed fixed placement to auto.
            signature=(row["gpu_bytes"],row["host_bytes"],row["prefix_layers"],
                       row["gpu_prefix_layers"],timing.get("prompt_n"),report.get("tokens"),
                       report.get("early_prefix_activation_upload_bytes"),
                       report.get("early_prefix_kv_upload_bytes"))
            pair[label]=(row,signature)
            if label==control and row["completed"] and reference is None:
                reference=signature
            rows.append(row)
            print(json.dumps(row),flush=True)
        qualified=bool(reference is not None and all(
            row["completed"] and signature==reference for row,signature in pair.values()))
        for row,_ in pair.values(): row["pair_qualified"]=qualified
    metrics=("ready_ms","ttft_ms","launch_to_first_token_ms","prompt_tps","generation_tps",
             "model_passes","pre_final_model_phase_ms","reserve_ms","reserve_probe_ms","skipped_probes")
    summary={}
    for label in (control,tuned):
        good=[r for r in rows if r["config"]==label and r["pair_qualified"]]
        summary[label]={"qualified":len(good),**{k:statistics.median(r[k] for r in good if r[k] is not None)
            if any(r[k] is not None for r in good) else None for k in metrics}}
    paired_savings=[]
    for i in range(1,a.repeat+1):
        good={r["config"]:r for r in rows if r["pair"]==i and r["pair_qualified"]}
        if len(good)==2:
            paired_savings.append(good[control]["launch_to_first_token_ms"]-good[tuned]["launch_to_first_token_ms"])
    output={"stage":a.stage,"rows":rows,"summary":summary,"median_paired_launch_savings_ms":
            statistics.median(paired_savings) if paired_savings else None}
    (root/"summary.json").write_text(json.dumps(output,indent=2),encoding="utf-8")
    print(json.dumps(output,indent=2))
    print("Summary:",root/"summary.json")
    return 0 if len(paired_savings)==a.repeat else 1


if __name__=="__main__":
    raise SystemExit(main())
