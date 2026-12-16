#!/usr/bin/env python3
"""Alternate qualified cold-start configurations in separate processes."""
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
    parser.add_argument("--stage",choices=("placement","reserve","activation","ingress","acquire","direct-host","locality","host-copy","staging-reserve","host-staging","startup-overhead","ingress-tail"),default="placement",
                        help="Compare placement, reserve, activation readback, or ingress configuration")
    parser.add_argument("--candidate-reserve-rank-lookahead",type=int,default=0)
    parser.add_argument("--candidate-gpu-reserved-slots",type=int,default=4)
    parser.add_argument("--candidate-host-copy-workers",type=int,default=2)
    parser.add_argument("--candidate-rank-window",type=int,default=4)
    parser.add_argument("--candidate-depth",type=int,default=16)
    parser.add_argument("--candidate-chunk-kib",type=int,default=65536)
    parser.add_argument("--candidate-inflight-mib",type=int,default=1024)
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
    if a.stage in ("activation","ingress","acquire","direct-host","locality","host-copy","staging-reserve","host-staging","startup-overhead","ingress-tail") and "--early-token-delivery" not in args:
        parser.error("cold-start tests require --early-token-delivery")
    if a.stage in ("activation","ingress","acquire","direct-host","locality","host-copy","staging-reserve","host-staging","startup-overhead","ingress-tail") and not all(flag in args for flag in ("--early-kv-resident","--early-gpu-worker")):
        parser.error("cold-start tests require --early-kv-resident and --early-gpu-worker on both sides")
    if a.stage in ("direct-host","locality","host-copy","staging-reserve","host-staging","startup-overhead","ingress-tail") and not all(flag in args for flag in ("--early-defer-activation","--early-async-acquire","--shared-storage")):
        parser.error("storage experiments require the qualified deferred and async acquire path")
    if a.stage in ("startup-overhead","ingress-tail") and (not all(flag in args for flag in ("--early-defer-activation","--early-async-acquire","--shared-storage")) or
            any(x.split("=",1)[0] in ("--startup-prewarm","--startup-plan-cache","--startup-ingress-logits") for x in args)):
        parser.error("startup-overhead owns candidate startup flags and requires qualified shared loading")
    if a.stage=="host-staging" and (not all(any(x.split("=",1)[0]==flag for x in args) for flag in ("--host-copy-workers","--gpu-reserved-slots")) or
            any(x.split("=",1)[0] in ("--ordinary-host-staging","--direct-host-ingress","--storage-rank-window") for x in args)):
        parser.error("host-staging requires copy workers and GPU reservation on both sides")
    if not 0<=a.candidate_reserve_rank_lookahead<=64 or (a.candidate_reserve_rank_lookahead and a.stage!="staging-reserve"):
        parser.error("candidate rank lookahead is only supported by staging-reserve")
    if any(x.split("=",1)[0]=="--reserve-rank-lookahead" for x in args) and a.stage=="staging-reserve":
        parser.error("staging-reserve owns rank lookahead")
    if a.stage=="staging-reserve" and (not 1<=a.candidate_gpu_reserved_slots<32 or
            not any(x.split("=",1)[0]=="--host-copy-workers" for x in args) or
            any(x.split("=",1)[0] in ("--gpu-reserved-slots","--direct-host-ingress","--storage-rank-window") for x in args)):
        parser.error("staging-reserve requires host workers on both sides and owns GPU reserved slots")
    if a.stage=="host-copy" and (not 1<=a.candidate_host_copy_workers<=8 or
            any(x.split("=",1)[0] in ("--host-copy-workers","--direct-host-ingress","--storage-rank-window") for x in args)):
        parser.error("host-copy stage owns workers; keep direct and locality experiments disabled")
    if a.stage=="direct-host" and "--direct-host-ingress" in args:
        parser.error("direct-host stage owns --direct-host-ingress")
    if a.stage=="locality" and (not 1<=a.candidate_rank_window<=64 or
            any(x.split("=",1)[0]=="--storage-rank-window" for x in args)):
        parser.error("locality stage owns the rank window; candidate must be 1..64")
    if a.stage=="acquire" and "--early-async-acquire" in args:
        parser.error("acquire stage owns --early-async-acquire")
    if a.stage=="acquire" and "--early-defer-activation" not in args:
        parser.error("acquire stage requires the qualified deferred activation path")
    if a.stage=="activation" and "--early-defer-activation" in args:
        parser.error("activation stage owns --early-defer-activation")
    if a.stage=="ingress" and (not 2<=a.candidate_depth<=32 or a.candidate_depth%2 or
            not 64<=a.candidate_chunk_kib<=65536 or a.candidate_chunk_kib%64 or
            not 64<=a.candidate_inflight_mib<=2048 or
            a.candidate_inflight_mib*1024<a.candidate_depth*a.candidate_chunk_kib):
        parser.error("candidate budget must accommodate every staging slot")
    if "--early-prefix-compact" not in args:
        parser.error("pass --early-prefix-compact to qualify the same inference path")
    root=a.out.resolve() if a.out else Path(tempfile.mkdtemp(prefix="roots-devstral-startup-pair-"))
    root.mkdir(parents=True,exist_ok=True)
    smoke=Path(__file__).with_name("devstral-striped-smoke.py")
    rows=[]
    control,tuned={"placement":("auto","fixed"),"reserve":("ordinary","fast"),
                   "activation":("readback","deferred"),"ingress":("baseline","candidate"),
                   "acquire":("synchronous","asynchronous"),"direct-host":("staged","direct"),
                   "locality":("rank","locality"),"host-copy":("inline-copy","worker-copy"),
                   "staging-reserve":("shared-ring","gpu-reserved"),"host-staging":("vulkan-host","ordinary-host"),"startup-overhead":("ordinary-startup","prepared-startup"),
                   "ingress-tail":("deferred-tail","ring-tail")}[a.stage]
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
            if (a.stage=="reserve" and label==tuned) or a.stage in ("activation","ingress","acquire","direct-host","locality","host-copy","staging-reserve","host-staging","startup-overhead","ingress-tail"):
                cmd.append("--mistral3-reserve-fast")
            if a.stage=="activation" and label==tuned:
                cmd.append("--early-defer-activation")
            if a.stage=="acquire" and label==tuned:
                cmd.append("--early-async-acquire")
            if a.stage=="startup-overhead" and label==tuned:
                cmd += ["--startup-prewarm","--startup-plan-cache","--startup-ingress-logits"]
            if a.stage=="ingress-tail":
                cmd += ["--startup-prewarm","--startup-plan-cache"]
                if label==tuned:cmd.append("--startup-ingress-logits")
            if a.stage=="host-staging" and label==tuned:
                cmd.append("--ordinary-host-staging")
            if a.stage=="staging-reserve" and label==tuned:
                cmd += ["--gpu-reserved-slots",str(a.candidate_gpu_reserved_slots)]
                if a.candidate_reserve_rank_lookahead:
                    cmd += ["--reserve-rank-lookahead",str(a.candidate_reserve_rank_lookahead)]
            if a.stage=="host-copy" and label==tuned:
                cmd += ["--host-copy-workers",str(a.candidate_host_copy_workers)]
            if a.stage=="direct-host" and label==tuned:
                cmd.append("--direct-host-ingress")
            if a.stage=="locality" and label==tuned:
                cmd += ["--storage-rank-window",str(a.candidate_rank_window)]
            if a.stage=="ingress" and label==tuned:
                cmd += ["--storage-depth",str(a.candidate_depth),"--storage-chunk-kib",str(a.candidate_chunk_kib),
                        "--storage-inflight-mib",str(a.candidate_inflight_mib)]
            with (dest/"console.log").open("w",encoding="utf-8") as log:
                result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
            report_path=dest/"report.json"
            report=json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
            timing=report.get("timings") or {}
            row=dict(pair=i+1,config=label,exit_code=result.returncode,report=str(report_path),
                     ready_ms=report.get("ready_ms"),ttft_ms=report.get("ttft_ms"),
                     early_token_launch_ms=report.get("early_token_launch_ms"),
                     storage_ms=report.get("striped_host_ms"),
                     host_direct_bytes=report.get("host_ingress_direct_bytes"),
                     host_raw_direct_bytes=report.get("host_ingress_raw_direct_bytes"),
                     host_staged_bytes=report.get("host_ingress_staged_bytes"),
                     host_copy_ms=report.get("host_ingress_copy_ms"),
                     async_host_copy_bytes=report.get("async_host_copy_bytes"),
                     async_host_copy_peak=report.get("async_host_copy_peak"),
                     async_host_copy_wait_ms=report.get("async_host_copy_wait_ms"),
                     staging_reserved_gpu_admissions=report.get("staging_reserved_gpu_admissions"),
                     staging_host_loans=report.get("staging_host_loans"),
                     staging_host_peak=report.get("staging_host_peak"),
                     staging_rank_guard_host_admissions=report.get("staging_rank_guard_host_admissions"),
                     staging_rank_guard_gpu_admissions=report.get("staging_rank_guard_gpu_admissions"),
                     startup_prepare_ms=sum(r["ms"] for r in report.get("startup_ingress_prepare_rows",[])),
                     startup_join_ms=sum(r["wait_ms"] for r in report.get("startup_ingress_join_rows",[])),
                     startup_plan_ms=sum(r["ms"] for r in report.get("startup_plan_cache_rows",[])),
                     startup_plan_hits=sum(r["hits"] for r in report.get("startup_plan_cache_rows",[])),
                     startup_ingress_logits=int(bool(report.get("startup_ingress_logits_observed"))),
                     startup_ingress_logits_overlap=int(bool(report.get("startup_ingress_logits_overlapped") and report.get("startup_ingress_logits_observed"))),
                     startup_ingress_tail_bytes=sum(r["bytes"] for r in report.get("startup_ingress_tail_rows",[])),
                     startup_ingress_ring_tail_bytes=report.get("startup_ingress_ring_tail_bytes",0),
                     startup_ingress_tail_ms=sum(r["ms"] for r in report.get("startup_ingress_tail_rows",[])),
                     startup_ingress_tail_rejections=report.get("startup_ingress_tail_rejections",[]),
                     startup_ingress_logits_fallbacks=report.get("startup_ingress_logits_fallbacks",[]),
                     ordinary_staging_bytes=report.get("ordinary_host_staging_bytes"),
                     ordinary_staging_fallback_bytes=report.get("ordinary_host_staging_fallback_bytes"),
                     ordinary_staging_capacity=report.get("ordinary_host_staging_capacity"),
                     ordinary_staging_alloc_ms=report.get("ordinary_host_staging_alloc_ms"),
                     locality_moved_requests=report.get("storage_locality_moved_requests"),
                     range_acquire_ms=sum(r["handoff_ms"] for r in report.get("early_range_acquire_rows",[])),
                     acquire_batches=(sum(r["batches"] for r in report.get("early_async_acquire_rows",[]))
                         if report.get("early_async_acquire_observed") else sum(r["acquired"] for r in report.get("early_range_acquire_rows",[]))),
                     acquire_drain_ms=sum(r["drain_ms"] for r in report.get("early_async_acquire_rows",[])),
                     storage_gbps=(report["adaptive_schedule_completed_bytes"]/report["striped_host_ms"]/1e6
                         if report.get("adaptive_schedule_completed_bytes") and report.get("striped_host_ms") else None),
                     token_before_ready_ms=(report["ready_ms"]-report["early_token_launch_ms"]
                         if report.get("ready_ms") is not None and report.get("early_token_launch_ms") is not None else None),
                     activation_readback_bytes=report.get("early_gpu_resident_diagnostic_readback_bytes"),
                     activation_materialized_bytes=report.get("early_activation_materialized_bytes"),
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
            if a.stage in ("activation","ingress","acquire","direct-host","locality","host-copy","staging-reserve","host-staging","startup-overhead","ingress-tail"):
                row["completed"]=bool(row["completed"] and report.get("early_token_delivery_observed") and
                    row["early_token_launch_ms"] is not None)
            if a.stage=="acquire":
                row["completed"]=bool(row["completed"] and report.get("early_defer_activation_observed") and
                    report.get("early_async_acquire_observed",False)==(label==tuned))
            if a.stage in ("direct-host","locality","host-copy","staging-reserve","host-staging","startup-overhead","ingress-tail"):
                row["completed"]=bool(row["completed"] and report.get("early_defer_activation_observed") and
                    report.get("early_async_acquire_observed") and
                    row["host_direct_bytes"] is not None and row["host_staged_bytes"] is not None and
                    row["host_direct_bytes"]+row["host_staged_bytes"]==row["host_bytes"])
            if a.stage=="direct-host":
                row["completed"]=bool(row["completed"] and report.get("direct_host_ingress_observed",False)==(label==tuned))
            if a.stage=="locality":
                row["completed"]=bool(row["completed"] and report.get("storage_locality_observed",False)==(label==tuned))
            if a.stage=="host-copy":
                row["completed"]=bool(row["completed"] and
                    report.get("async_host_copy_observed",False)==(label==tuned) and
                    row["async_host_copy_bytes"]==(row["host_staged_bytes"] if label==tuned else 0))
            if a.stage=="staging-reserve":
                row["completed"]=bool(row["completed"] and report.get("async_host_copy_observed") and
                    report.get("staging_reservation_observed",False)==(label==tuned) and
                    report.get("staging_rank_guard_observed",False)==bool(label==tuned and a.candidate_reserve_rank_lookahead))
            if a.stage=="ingress-tail":
                row["completed"]=bool(row["completed"] and report.get("startup_prewarm_observed") and
                    report.get("startup_plan_cache_observed") and row["startup_ingress_tail_bytes"]==0 and
                    bool(row["startup_ingress_ring_tail_bytes"])==(label==tuned) and
                    bool(row["startup_ingress_logits"])==(label==tuned))
            if a.stage=="startup-overhead":
                row["completed"]=bool(row["completed"] and
                    report.get("startup_prewarm_observed",False)==(label==tuned) and
                    report.get("startup_plan_cache_observed",False)==(label==tuned))
            if a.stage=="host-staging":
                row["completed"]=bool(row["completed"] and report.get("async_host_copy_observed") and
                    report.get("staging_reservation_observed") and
                    report.get("ordinary_host_staging_observed",False)==(label==tuned))
            # Weight placement, exact admitted prefix, output IDs and prompt
            # count must agree before comparing speed. No automatic fallback
            # from a failed fixed placement to auto.
            # Ring publication moves the exact same logical suffix from
            # the fallback upload into storage accounting. Compare aligned
            # placement bytes separately, retain actual GPU I/O in the row.
            placement_gpu_bytes=(row["gpu_bytes"]-row["startup_ingress_ring_tail_bytes"]
                if row["gpu_bytes"] is not None else None)
            signature=(placement_gpu_bytes,row["host_bytes"],row["prefix_layers"],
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
    metrics=("ready_ms","ttft_ms","launch_to_first_token_ms","early_token_launch_ms","storage_ms",
             "host_direct_bytes","host_raw_direct_bytes","host_staged_bytes","host_copy_ms","locality_moved_requests",
             "async_host_copy_bytes","async_host_copy_peak","async_host_copy_wait_ms",
             "staging_reserved_gpu_admissions","staging_host_loans","staging_host_peak",
             "staging_rank_guard_host_admissions","staging_rank_guard_gpu_admissions",
             "startup_prepare_ms","startup_join_ms","startup_plan_ms","startup_plan_hits","startup_ingress_logits","startup_ingress_logits_overlap","startup_ingress_tail_bytes","startup_ingress_tail_ms","startup_ingress_ring_tail_bytes",
             "ordinary_staging_bytes","ordinary_staging_fallback_bytes","ordinary_staging_capacity","ordinary_staging_alloc_ms",
             "range_acquire_ms","acquire_batches","acquire_drain_ms","storage_gbps","token_before_ready_ms","activation_readback_bytes","activation_materialized_bytes","prompt_tps","generation_tps",
             "model_passes","pre_final_model_phase_ms","reserve_ms","reserve_probe_ms","skipped_probes")
    summary={}
    for label in (control,tuned):
        good=[r for r in rows if r["config"]==label and r["pair_qualified"]]
        summary[label]={"qualified":len(good),**{k:statistics.median(r[k] for r in good if r[k] is not None)
            if any(r[k] is not None for r in good) else None for k in metrics}}
    paired_savings=[]
    metric="early_token_launch_ms" if a.stage in ("activation","ingress","acquire","direct-host","locality","host-copy","staging-reserve","host-staging","startup-overhead","ingress-tail") else "launch_to_first_token_ms"
    for i in range(1,a.repeat+1):
        good={r["config"]:r for r in rows if r["pair"]==i and r["pair_qualified"]}
        if len(good)==2:
            paired_savings.append(good[control][metric]-good[tuned][metric])
    output={"stage":a.stage,"paired_metric":metric,"rows":rows,"summary":summary,
            "candidate_ingress":({"depth":a.candidate_depth,"chunk_kib":a.candidate_chunk_kib,
                "inflight_mib":a.candidate_inflight_mib} if a.stage=="ingress" else None),
            "candidate_reserve_rank_lookahead":a.candidate_reserve_rank_lookahead if a.stage=="staging-reserve" else None,
            "candidate_gpu_reserved_slots":a.candidate_gpu_reserved_slots if a.stage=="staging-reserve" else None,
            "candidate_host_copy_workers":a.candidate_host_copy_workers if a.stage=="host-copy" else None,
            "candidate_rank_window":a.candidate_rank_window if a.stage=="locality" else None,
            "median_paired_launch_savings_ms":
            statistics.median(paired_savings) if paired_savings else None}
    (root/"summary.json").write_text(json.dumps(output,indent=2),encoding="utf-8")
    print(json.dumps(output,indent=2))
    print("Summary:",root/"summary.json")
    return 0 if len(paired_savings)==a.repeat else 1


if __name__=="__main__":
    raise SystemExit(main())
