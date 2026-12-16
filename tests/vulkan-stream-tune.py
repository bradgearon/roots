"""Compare verified Vulkan NVMe request sizes on one real GPU/model.

Every candidate must first pass full GPU byte readback, 100% unbuffered
coverage and mapped-baseline greedy token parity. Fast timings are then
collected in shuffled rounds with the same engine and sector layout.
This does not evict Windows caches or claim physical peer DMA.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import random
import re
import statistics
import subprocess
import tempfile

spec=importlib.util.spec_from_file_location("hardware",Path(__file__).with_name("directstorage-hardware-check.py"))
hw=importlib.util.module_from_spec(spec)
spec.loader.exec_module(hw)

DEFAULT_CONFIGS=[(1024,32,64),(2048,32,64),(4096,16,64),(8192,8,64),(16384,4,64)]
INFLIGHT_CONFIGS=[(16384,4,64),(16384,8,128),(16384,16,256)]
REQUEST_SIZE_CONFIGS=[(8192,32,256),(16384,16,256),(32768,8,256),(65536,4,256)]
REFERENCE_CONFIG=(16384,16,256)

def parse_config(value):
    try:
        parts=list(map(int,value.split(":")))
        if len(parts)==2: parts.append(64)
        k,d,m=parts
    except ValueError:
        raise argparse.ArgumentTypeError("config must be chunk-KiB:queue-depth[:budget-MiB]")
    if not 4<=k<=65536 or not 1<=d<=32 or not 64<=m<=256 or k*d>m*1024:
        raise argparse.ArgumentTypeError("config exceeds 4..65536 KiB, QD1..32 or selected 64..256 MiB budget")
    return k,d,m

def qualify(result, mapped, config, verified, expected_bytes=None, streaming=0):
    s=result["portable_vulkan_storage"]
    n=s["candidate_bytes"]
    tokens=lambda r:[x["tokens"] for x in r["outputs"]]
    k,d,m=config
    budget=m*2**20
    actual=[r for r in s["queue"]["records"] if r.get("requests",0)]
    return (n>0 and (expected_bytes is None or n==expected_bytes)
            and s["unbuffered_bytes"]==s["completed_bytes"]==n
            and not any(s.get(x,0) for x in ("buffered_bytes","edge_bytes","fallback_bytes",
                    "unbuffered_failures","buffered_failures","shared_memory_bytes","skipped"))
            and s["verified_bytes"]==(n if verified else 0)
            and s["fast_bytes"]==(0 if verified else n)
            and s["activation_count"]>0 and s["read_ms"]>0
            and s["stream"].get("enabled")==1
            and s.get("staging",{}).get("enabled")==1
            and s["staging"].get("staged_io_bytes",0)==s["stream"].get("physical_io_bytes",0)>=n
            and s["staging"].get("direct_gpu_io_bytes")==0
            and s["staging"].get("streaming_copy",0)==streaming
            and (0<s["staging"].get("streamed_copy_bytes",0)<=s["staging"]["staged_io_bytes"] if streaming else not s["staging"].get("streamed_copy_bytes",0))
            and 0<s["staging"].get("capacity_bytes",0)<=budget
            and s["sector_allocation"]["planned"]==s["tensors"]
            and bool(actual) and max(r.get("effective_depth",0) for r in actual)==d
            and all(r["configured_depth"]==d and r["chunk_bytes"]==k*1024
                and r.get("effective_chunk_bytes")==k*1024
                and r.get("inflight_budget_bytes")==budget
                and 0<r["effective_depth"]<=d and 0<=r["peak_pending"]<=r["effective_depth"]
                and r.get("inflight_limit_bytes")==r["effective_depth"]*k*1024<=budget
                and 0<=r.get("peak_pending_bytes",budget+1)<=r["inflight_limit_bytes"]
                and r["peak_pending_bytes"]<=r["peak_pending"]*k*1024 for r in actual)
            and tokens(result)==tokens(mapped))

def sample(result):
    s=result["portable_vulkan_storage"]
    return {"ready_ms":result["ready_seconds"]*1000,"storage_ms":s["read_ms"],
            "allocation_ms":s["setup"].get("sector_alloc_ms",0),
            "gpu_verify_ms":s["timing"].get("gpu_verify_ms",0),
            "output_timings":[x.get("timings") for x in result["outputs"]],
            "tensor_phase_ms":s["model_phase"].get("tensor_phase_ms"),
            "throughput_gb_s":s["candidate_bytes"]/s["read_ms"]/1e6,
            "requests":s["queue"]["requests"],"peak_pending":s["queue"]["peak_pending"],
            "effective_depth":s["queue"].get("effective_depth"),
            "inflight_limit_bytes":s["queue"].get("inflight_limit_bytes"),
            "inflight_budget_bytes":s["queue"].get("inflight_budget_bytes"),
            "peak_pending_bytes":s["queue"].get("peak_pending_bytes"),
            "physical_io_bytes":s["stream"].get("physical_io_bytes"),
            "staged_io_bytes":s["staging"].get("staged_io_bytes"),
            "staging_capacity_bytes":s["staging"].get("capacity_bytes"),
            "staging_copy_ms":s["staging"].get("copy_ms"),
            "streaming_copy":s["staging"].get("streaming_copy",0),
            "streamed_copy_bytes":s["staging"].get("streamed_copy_bytes",0),"log":result["log"]}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--device",default="Vulkan0")
    p.add_argument("--port",type=int,default=18081)
    p.add_argument("--timeout",type=int,default=180)
    p.add_argument("--repeats",type=int,default=3)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--config",action="append",type=parse_config,help="Repeatable chunk-KiB:depth[:budget-MiB]; two fields use 64 MiB")
    mode.add_argument("--inflight-sweep",action="store_true",help="Compare 16 MiB/QD4/64 MiB, QD8/128 MiB, QD16/256 MiB")
    mode.add_argument("--request-size-sweep",action="store_true",help="Hold 256 MiB outstanding fixed: 8 MiB/QD32, 16 MiB/QD16, 32 MiB/QD8, 64 MiB/QD4")
    mode.add_argument("--copy-sweep",action="store_true",help="Compare memcpy and SSE2 streaming stores at 64 MiB/QD4/256 MiB")
    p.add_argument("--seed",type=int,default=42)
    opt=p.parse_args()
    if not re.fullmatch(r"Vulkan\d+",opt.device) or not 1<=opt.repeats<=10:
        p.error("Vulkan device and 1..10 repeats required")
    configs=list(dict.fromkeys(opt.config or (REQUEST_SIZE_CONFIGS if opt.request_size_sweep else INFLIGHT_CONFIGS if opt.inflight_sweep else DEFAULT_CONFIGS)))
    if opt.copy_sweep: configs=[(65536,4,256)]
    cases=[(*c,streaming) for c in configs for streaming in ((0,1) if opt.copy_sweep else (0,))]
    if len(cases)>16: p.error("maximum 16 configurations")
    engine,model=opt.engine.resolve(strict=True),opt.model.resolve(strict=True)
    help_run=subprocess.run([str(engine),"--help"],cwd=engine.parent,stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,text=True,errors="replace",timeout=30)
    if help_run.returncode or "wds-vulkan-inflight-v1" not in help_run.stdout:
        p.error("Requires configurable in-flight budget engine; rebuild Release binaries")
    if "wds-vulkan-ram-staging-v1" not in help_run.stdout:
        p.error("Requires safe system-RAM staged Vulkan engine; rebuild Release binaries")
    if opt.copy_sweep and "wds-vulkan-streaming-copy-v1" not in help_run.stdout:
        p.error("Requires streaming copy experiment engine; rebuild Release binaries")
    if any(c[0]>16384 for c in configs) and "wds-vulkan-large-request-v1" not in help_run.stdout:
        p.error("Requires large-request engine; rebuild Release binaries")
    folder=Path(tempfile.mkdtemp(prefix="wds-vulkan-tune-"))
    print("Report folder:",folder,flush=True)
    base={"WDS_NVME_SECTOR_LAYOUT":"1","WDS_NVME_STREAM":"1","WDS_NVME_PACK_SECTORS":"1",
          "WDS_NVME_COALESCE":"1","WDS_NVME_BATCH_TENSORS":"8192","WDS_NVME_BATCH_MIB":"16384","WDS_NVME_TRACE":"0"}
    mapped=hw.run(engine,model,folder/"mapped.log","mapped",opt.port,opt.timeout,opt.device,overrides=base)
    if mapped["portable_vulkan_storage"]["completed_bytes"]:
        raise RuntimeError("Mapped baseline unexpectedly used experimental storage")
    rows={c:{"chunk_kib":c[0],"queue_depth":c[1],"budget_mib":c[2],"max_inflight_mib":c[0]*c[1]/1024,
             "streaming_copy":c[3],"verified":False,"samples":[],"errors":[]} for c in cases}
    expected=None
    def run(c,mode,name):
        k,d,m,streaming=c
        env={**base,"WDS_NVME_STREAMING_COPY":str(streaming),"WDS_NVME_CHUNK_KIB":str(k),"WDS_NVME_QUEUE_DEPTH":str(d),
             "WDS_NVME_INFLIGHT_MIB":str(m)}
        print(f"{name}: {k} KiB, QD{d}, budget={m} MiB, streaming_copy={streaming}",flush=True)
        suffix=f"-copy{streaming}" if opt.copy_sweep else ""
        return hw.run(engine,model,folder/f"{name}-{k}-{d}-{m}{suffix}.log",mode,opt.port,opt.timeout,opt.device,overrides=env)
    for c in cases:
        row=rows[c]
        try:
            r=run(c,"vulkan-bar","verify")
            row["verification_log"]=r["log"]
            row["verified"]=qualify(r,mapped,c[:3],True,expected,c[3])
            if row["verified"]:
                expected=r["portable_vulkan_storage"]["candidate_bytes"]
                row["verification_sample"]=sample(r)
            else: row["errors"].append("Full byte/unbuffered/token qualification failed")
        except (RuntimeError,OSError,ValueError) as e:
            row["errors"].append(str(e))
    rng=random.Random(opt.seed)
    for i in range(opt.repeats):
        order=[c for c in cases if rows[c]["verified"] and not rows[c]["errors"]]
        rng.shuffle(order)
        for c in order:
            row=rows[c]
            try:
                r=run(c,"vulkan-fast",f"fast-{i+1}")
                if not qualify(r,mapped,c[:3],False,expected,c[3]):
                    row["errors"].append(f"Fast run {i+1} failed coverage/token qualification: {r['log']}")
                else:
                    row["samples"].append(sample(r))
            except (RuntimeError,OSError,ValueError) as e:
                row["errors"].append(str(e))
    valid=[]
    for row in rows.values():
        row["qualified"]=row["verified"] and not row["errors"] and len(row["samples"])==opt.repeats
        if not row["qualified"]: continue
        samples=row["samples"]
        for metric in ("ready_ms","storage_ms","allocation_ms","throughput_gb_s","requests","peak_pending","peak_pending_bytes","effective_depth","staging_copy_ms"):
            values=[s[metric] for s in samples]
            row["median_"+metric]=statistics.median(values)
            row["min_"+metric]=min(values)
            row["max_"+metric]=max(values)
        valid.append(row)
    best_storage=min(valid,key=lambda r:r["median_storage_ms"]) if valid else None
    best_ready=min(valid,key=lambda r:r["median_ready_ms"]) if valid else None
    def choice(row):
        return {k:row[k] for k in ("chunk_kib","queue_depth","budget_mib","streaming_copy","median_staging_copy_ms","median_ready_ms","median_storage_ms",
                                    "median_throughput_gb_s","median_allocation_ms")} if row else None
    reference=rows.get((65536,4,256,0) if opt.copy_sweep else (*REFERENCE_CONFIG,0))
    # Compare only within this same-engine experiment. Do not infer a
    # warm-pool result from fresh-process measurements.
    if reference and reference["qualified"]:
        for row in valid:
            row["storage_ms_saved_vs_reference"]=reference["median_storage_ms"]-row["median_storage_ms"]
            row["throughput_gain_pct_vs_reference"]=100*(row["median_throughput_gb_s"]/reference["median_throughput_gb_s"]-1)
            row["ready_ms_saved_vs_reference"]=reference["median_ready_ms"]-row["median_ready_ms"]
            if not opt.copy_sweep:
                # Preserve report compatibility for existing queue sweeps.
                for metric in ("storage_ms_saved","throughput_gain_pct","ready_ms_saved"):
                    row[metric+"_vs_16mib"]=row[metric+"_vs_reference"]
    report={"sweep":"copy" if opt.copy_sweep else "request-size" if opt.request_size_sweep else "inflight" if opt.inflight_sweep else "custom" if opt.config else "default",
            "reference":choice(reference) if reference and reference["qualified"] else None,
            "mapped_output_timings":[x.get("timings") for x in mapped["outputs"]],
            "engine":str(engine),"model":str(model),"device":opt.device,"repeats":opt.repeats,
            "candidate_bytes":expected,"mapped_ready_ms":mapped["ready_seconds"]*1000,
            "mapped_log":mapped["log"],"best_storage":choice(best_storage),"best_ready":choice(best_ready),
            "configurations":list(rows.values()),"storage_route":"unbuffered RAM -> CPU copy -> Vulkan mapping","native_p2p_qualified":False,
            "note":"Per-configuration full verification, randomized fast rounds, medians. Cache state and GPU contention uncontrolled. No automatic settings change."}
    (folder/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
    print("Report:",folder/"report.json")
    return 0 if len(valid)==len(cases) else 1

if __name__=="__main__":
    raise SystemExit(main())
