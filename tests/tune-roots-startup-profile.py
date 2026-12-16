#!/usr/bin/env python3
"""Paired, model-specific profile search over the qualified Roots startup paths.

No native code changes, automatic profile installation, or concurrent GPU jobs.
Every challenger must match the incumbent's exact tokens and actual placement.
"""
import argparse
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SEEDS = {
    "devstral": dict(depth=32, chunk_kib=65536, workers=4, reserve=24, rank=4, early_threads=0),
    "deepseek": dict(depth=16, chunk_kib=65536, workers=4, reserve=0, rank=0, early_threads=12),
}


def variants(kind, stage, base):
    """One policy dimension at a time; ring size and its budget are coupled."""
    def changed(**kw):
        return dict(base, **kw)
    if stage == "storage":
        for depth, chunk in ((8,65536),(16,65536),(24,65536),(32,65536),(32,32768)):
            reserve = min(base["reserve"], max(0, depth-8))
            yield changed(depth=depth, chunk_kib=chunk, reserve=reserve,
                          rank=base["rank"] if reserve else 0)
    elif stage == "host-copy":
        for workers in (2,4,6):
            if workers <= base["depth"]:
                yield changed(workers=workers)
    elif stage == "reservation":
        if kind != "devstral":
            raise ValueError("reservation search currently qualified only through Devstral adapter")
        yield changed(reserve=0,rank=0)
        for reserve in (4,8,16,24):
            if reserve < base["depth"]:
                for rank in (4,8):
                    yield changed(reserve=reserve,rank=rank)
    elif stage == "early-cpu":
        for threads in (8,12,16,20):
            yield changed(early_threads=threads)


def command(a, cfg, dest):
    common = ["--engine",str(a.engine),"--model",str(a.model),"--map",str(a.map),
              "--storage-depth",str(cfg["depth"]),"--storage-chunk-kib",str(cfg["chunk_kib"]),
              "--storage-inflight-mib",str(cfg["depth"]*cfg["chunk_kib"]//1024),
              "--host-copy-workers",str(cfg["workers"]),"--out",str(dest)]
    if a.kind == "devstral":
        flags = ["--profile","devstral-24b-q6k-5080","--gpu-layers",str(a.gpu_layers),
                 "--context",str(a.context),"--gpu-reserved-slots",str(cfg["reserve"]),
                 "--reserve-rank-lookahead",str(cfg["rank"]),
                 "--early-cpu-threads",str(cfg["early_threads"])]
        if a.prompt is not None:
            flags += ["--prompt",a.prompt]
        return [sys.executable,str(HERE/"devstral-striped-smoke.py"),*common,*flags]
    flags = ["--repo",str(REPO),"--early-stage","cpu-chain-reuse",
             "--expected-cpu-layers",str(a.expected_cpu_layers),
             "--gpu-layers",str(a.gpu_layers),"--context",str(a.context),
             "--early-cpu-threads",str(cfg["early_threads"]),"--probe-tokens","34"]
    if a.prompt is not None:
        flags += ["--short-prompt",a.prompt]
    return [sys.executable,str(HERE/"deepseek-dma-story.py"),*common,*flags]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def positive(x):
    return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) and x>0


def run(a,cfg,dest):
    dest.mkdir(parents=True,exist_ok=False)
    cmd = command(a,cfg,dest)
    with (dest/"console.log").open("w",encoding="utf-8") as log:
        status = subprocess.run(cmd,cwd=REPO,stdout=log,stderr=subprocess.STDOUT).returncode
    row = dict(settings=cfg,exit_code=status,folder=str(dest),qualified=False)
    try:
        if a.kind == "deepseek":
            summary=read_json(dest/"summary.json")
            r=read_json(dest/"dma_early"/"report.json")
            specific=summary.get("qualification",{}).get("passed") is True
            specific &= r.get("early_prefix_reused_layers")==a.expected_cpu_layers
        else:
            r=read_json(dest/"report.json")
            specific=all(r.get(k) for k in ("early_prefix_compact_observed",
                         "early_async_acquire_observed","early_defer_activation_observed",
                         "early_token_delivery_observed","startup_prewarm_observed",
                         "startup_plan_cache_observed"))
            specific &= (r.get("early_prefix_reused_layers")==39 and
                         r.get("early_gpu_prefix_reused_layers")==29 and
                         r.get("early_gpu_resident_diagnostic_readback_bytes")==0 and
                         r.get("early_activation_materialized_bytes")==0 and
                         not r.get("startup_ingress_logits_observed"))
            specific &= bool(r.get("staging_reservation_observed"))==bool(cfg["reserve"])
            specific &= bool(r.get("staging_rank_guard_observed"))==bool(cfg["rank"])
        t=r.get("timings") or {}
        tokens=r.get("tokens") or []
        gpu,host=r.get("device_local_gpu_bytes"),r.get("striped_host_bytes")
        elapsed=r.get("striped_host_ms")
        delivered=r.get("early_token_launch_ms")
        http=r.get("launch_to_first_token_ms")
        generation=t.get("predicted_per_second")
        request=r.get("request_ms")
        ready=r.get("ready_ms")
        row.update(tokens=tokens,signature=[gpu,host,r.get("offloaded_layer_rows"),
                   t.get("prompt_n"),tokens,r.get("early_prefix_reused_layers"),
                   r.get("early_gpu_prefix_reused_layers")],
                   early_ms=delivered,http_ms=http,generation_tps=generation,
                   ready_ms=ready,request_ms=request,
                   total_ms=ready+request if positive(ready) and positive(request) else None,
                   storage_gbps=r["adaptive_schedule_completed_bytes"]/elapsed/1e6
                       if positive(elapsed) and positive(r.get("adaptive_schedule_completed_bytes")) else None)
        specific &= bool(r.get("async_host_copy_observed")) and (
            r.get("host_copy_workers_requested")==cfg["workers"] and
            r.get("async_host_copy_bytes")==r.get("host_ingress_staged_bytes")==host)
        if cfg["early_threads"]:
            specific &= bool(r.get("early_cpu_threads_observed")) and (
                r.get("early_cpu_threads_requested")==cfg["early_threads"])
        row["qualified"]=bool(status==0 and specific and tokens and positive(gpu) and positive(host)
            and r.get("request_completed") and r.get("fast_observed")
            and r.get("shared_storage_observed") and r.get("device_local_observed")
            and r.get("no_weight_reload") and positive(http) and positive(generation)
            and positive(row["total_ms"]) and positive(t.get("prompt_n"))
            and (a.kind!="devstral" or positive(delivered)))
    except (OSError,ValueError,KeyError,TypeError) as exc:
        row["error"]=str(exc)
    return row


def score(row, goal):
    if goal=="decode":
        return 1/row["generation_tps"]
    return row[{"early":"early_ms","http":"http_ms","total":"total_ms"}[goal]]


def compare(pairs, goal, threshold):
    if not pairs or not all(x["qualified"] and y["qualified"] and x["signature"]==y["signature"]
                            for x,y in pairs):
        return dict(qualified=False,promoted=False)
    savings=[100*(score(x,goal)-score(y,goal))/score(x,goal) for x,y in pairs]
    median=statistics.median(savings)
    wins=sum(x>0 for x in savings)
    return dict(qualified=True,median_relative_cost_savings_pct=median,wins=wins,
                promoted=median>=threshold and wins>len(pairs)//2,
                control_median_cost=statistics.median(score(x,goal) for x,y in pairs),
                candidate_median_cost=statistics.median(score(y,goal) for x,y in pairs))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind",choices=tuple(SEEDS),required=True)
    for name in ("engine","model","map"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--stage",choices=("storage","host-copy","reservation","early-cpu","all"),default="storage")
    p.add_argument("--goal",choices=("early","http","decode","total"))
    p.add_argument("--repeat",type=int,default=3)
    p.add_argument("--minimum-win-pct",type=float,default=1.0)
    p.add_argument("--gpu-layers",type=int)
    p.add_argument("--context",type=int)
    p.add_argument("--expected-cpu-layers",type=int,default=29)
    p.add_argument("--prompt")
    p.add_argument("--out",type=Path)
    p.add_argument("--seed-profile",type=Path,help="Previously exported recommendation; same model, engine, placement and context only")
    p.add_argument("--plan-only",action="store_true")
    a=p.parse_args()
    a.goal=a.goal or ("early" if a.kind=="devstral" else "http")
    a.gpu_layers=a.gpu_layers if a.gpu_layers is not None else (31 if a.kind=="devstral" else 36)
    a.context=a.context if a.context is not None else (2048 if a.kind=="devstral" else 8192)
    if not 3<=a.repeat<=10 or not 0<a.minimum_win_pct<=20 or not 512<=a.context<=32768:
        p.error("require 3..10 repeats, positive improvement threshold <=20%, context 512..32768")
    if (a.kind=="deepseek" and (a.goal=="early" or a.stage=="reservation" or a.gpu_layers!=36 or a.expected_cpu_layers!=29)
        or a.kind=="devstral" and a.gpu_layers!=31):
        p.error("keep the qualified architecture-specific placement; DeepSeek CPU-chain path has no private early token or reservation sweep")
    for name in ("engine","model","map"):
        value=getattr(a,name).resolve(strict=True)
        if not value.is_file():p.error("missing file: "+str(value))
        setattr(a,name,value)
    def identity(path):
        s=path.stat()
        return dict(path=str(path),bytes=s.st_size,mtime_ns=s.st_mtime_ns)
    scope=dict(kind=a.kind,engine=identity(a.engine),model=identity(a.model),map=identity(a.map),
               gpu_layers=a.gpu_layers,context=a.context,prompt=a.prompt,
               expected_cpu_layers=a.expected_cpu_layers)
    base=dict(SEEDS[a.kind])
    if a.seed_profile:
        seed=read_json(a.seed_profile)
        if seed.get("scope")!=scope:
            p.error("seed profile scope changed; requalify from known seed")
        base=seed["settings"]
        if (set(base)!=set(SEEDS[a.kind]) or not all(type(v)==int for v in base.values())
            or base["depth"] not in (8,16,24,32) or base["chunk_kib"] not in (32768,65536)
            or not 1<=base["workers"]<=min(8,base["depth"])
            or not 0<=base["reserve"]<base["depth"] or not 0<=base["rank"]<=8
            or (base["rank"] and not base["reserve"]) or not 0<=base["early_threads"]<=64
            or (a.kind=="deepseek" and (base["reserve"] or base["rank"]))):
            p.error("invalid seed settings")
    stages=(["storage","host-copy","early-cpu"]+(["reservation"] if a.kind=="devstral" else [])
            if a.stage=="all" else [a.stage])
    if a.plan_only:
        print(json.dumps(dict(scope=scope,seed=base,goal=a.goal,
              initial_candidates={stage:list(variants(a.kind,stage,base)) for stage in stages}),indent=2))
        return 0
    root=a.out.resolve() if a.out else Path(tempfile.mkdtemp(prefix="roots-profile-tune-"))
    root.mkdir(parents=True,exist_ok=True)
    # First certify the seed, then hold its signature fixed for the search.
    print("Qualifying seed...",flush=True)
    seed_run=run(a,base,root/"seed")
    if not seed_run["qualified"]:
        (root/"failed-seed.json").write_text(json.dumps(seed_run,indent=2),encoding="utf-8")
        print("Seed failed; no recommendation. Inspect",root/"seed")
        return 1
    reference=seed_run["signature"]
    results=[]
    incumbent=base
    for stage in stages:
        candidates=list(variants(a.kind,stage,incumbent))
        for i,candidate in enumerate(candidates):
            if candidate==incumbent:continue
            pairs=[]
            for rep in range(a.repeat):
                pair={}
                order=("control","candidate") if rep%2==0 else ("candidate","control")
                for label in order:
                    cfg=incumbent if label=="control" else candidate
                    dest=root/f"{stage}-{i:02d}-{rep+1:02d}-{label}"
                    print(stage,i+1,rep+1,label,cfg,flush=True)
                    row=run(a,cfg,dest)
                    row["qualified"] &= row.get("signature")==reference
                    pair[label]=row
                pairs.append((pair["control"],pair["candidate"]))
            verdict=compare(pairs,a.goal,a.minimum_win_pct)
            results.append(dict(stage=stage,incumbent=incumbent,candidate=candidate,
                                pairs=pairs,**verdict))
            if verdict["promoted"]:incumbent=candidate
            print(json.dumps(verdict),flush=True)
            (root/"search.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    # Fresh confirmation, separate from candidate selection. Fall back to
    # the known seed when the selected configuration fails verification.
    confirmations=[]
    for i in range(a.repeat):
        r=run(a,incumbent,root/f"confirmation-{i+1}")
        r["qualified"] &= r.get("signature")==reference
        confirmations.append(r)
    if not all(r["qualified"] for r in confirmations):
        print("Selected profile failed confirmation; no recommendation exported.",flush=True)
        return 1
    recommendation=dict(schema=1,scope=scope,settings=incumbent,goal=a.goal,
                         qualification="exact same greedy prompt and placement; not broad model certification",
                         confirmation_medians={k:statistics.median(r[k] for r in confirmations)
                             for k in ("early_ms","http_ms","generation_tps","storage_gbps","total_ms")
                             if all(positive(r.get(k)) for r in confirmations)},
                         confirmations=confirmations,
                         replay_argv=command(a,incumbent,root/"replay"),
                         note="Recommendation only; no engine default or tracked profile changed. OS cache and hardware conditions may vary.")
    (root/"recommended-profile.json").write_text(json.dumps(recommendation,indent=2),encoding="utf-8")
    print(json.dumps(recommendation["settings"]),flush=True)
    print("Recommendation:",root/"recommended-profile.json")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
