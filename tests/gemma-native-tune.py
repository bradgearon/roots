#!/usr/bin/env python3
"""Sequential Gemma native performance sweep. No model rebuild or readback.

Short capped chat replays measure throughput, not application JSON validity.
Use --max-tokens 0 to preserve the original complete request.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

POLICIES = {
    "local": [],
    "local-visible": ["--host-visible-vram", "allow"],
    "mapped": ["--mapped-gpu"],
    "mapped-hidden": ["--mapped-gpu", "--host-visible-vram", "disable"],
    "shared": ["--shared-storage"],
    "shared-visible": ["--shared-storage", "--host-visible-vram", "allow"],
    "ordinary": ["--normal-engine"],
    "ordinary-hidden": ["--normal-engine", "--host-visible-vram", "disable"],
}

def median(rows, key):
    vals = [r[key] for r in rows if isinstance(r.get(key), (float, int))]
    return statistics.median(vals) if vals else None

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "model", "map", "request-json"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--out", type=Path, default=Path("benchmarks/gemma-tune"))
    p.add_argument("--stage", choices=("allocation", "batch", "storage"), default="allocation")
    p.add_argument("--policy", choices=tuple(POLICIES), default="mapped")
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--context", type=int, default=16384)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--pause", type=float, default=1)
    p.add_argument("--log-verbosity", type=int, choices=range(6), default=4)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--ubatch", type=int, default=128)
    a = p.parse_args()
    if not (1 <= a.repeat <= 20 and 0 <= a.max_tokens < a.context and a.pause >= 0):
        p.error("invalid repeat, token cap or pause")
    if not 1 <= a.ubatch <= a.batch <= a.context:
        p.error("invalid batch")
    for file in (a.engine, a.model, a.map, a.request_json):
        if not file.is_file(): p.error("missing file: "+str(file))
    if a.stage == "storage" and a.policy.startswith("ordinary"):
        p.error("storage stage requires a striped policy")
    # Tuples: label, allocation/publication, logical batch, physical batch, depth, chunk KiB.
    if a.stage == "allocation":
        configs = [(name, name, a.batch, a.ubatch, 8, 65536) for name in POLICIES]
    elif a.stage == "batch":
        configs = [(f"b{b}-u{u}", a.policy, b, u, 8, 65536)
                   for b,u in ((256,128),(512,256),(1024,512),(2048,512),(2048,1024))
                   if b <= a.context]
    else:
        configs = [(f"d{d}-c{c//1024}", a.policy, a.batch, a.ubatch, d, c)
                   for d,c in ((8,65536),(16,32768),(12,65536),(16,65536))]
    root = a.out.resolve() / (a.stage+"-"+time.strftime("%Y%m%d-%H%M%S"))
    root.mkdir(parents=True, exist_ok=False)
    smoke = Path(__file__).with_name("devstral-striped-smoke.py")
    common = [sys.executable, str(smoke), "--engine", str(a.engine.resolve()),
              "--model", str(a.model.resolve()), "--device", "Vulkan0",
              "--placement", "native", "--gpu-layers", "all",
              "--threads", str(a.threads), "--context", str(a.context),
              "--request-json", str(a.request_json.resolve()), "--chat-seed", "42",
              "--timeout", str(a.timeout), "--log-verbosity", str(a.log_verbosity)]
    if a.max_tokens: common += ["--chat-max-tokens", str(a.max_tokens)]
    rows = []
    for rep in range(a.repeat):
        # Alternate order to reduce systematic warming/thermal bias.
        order = configs if rep % 2 == 0 else list(reversed(configs))
        for name, policy, b, u, depth, chunk in order:
            folder = root / f"r{rep+1}-{name}"
            folder.mkdir()
            cmd = common + POLICIES[policy] + ["--batch",str(b),"--ubatch",str(u),
                   "--out",str(folder)]
            if not policy.startswith("ordinary"):
                cmd += ["--map",str(a.map.resolve()),"--striped-cpu","--parallel-host",
                        "--storage-depth",str(depth),"--storage-chunk-kib",str(chunk),
                        "--storage-inflight-mib",str(max(64,depth*chunk//1024)),
                        "--striped-schedule","adaptive"]
            print(f"Run {rep+1}/{a.repeat}: {name}", flush=True)
            with (folder/"console.log").open("wb") as log:
                code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
            report_path = folder/"report.json"
            r = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
            t = r.get("timings") or {}
            startup, request = r.get("ready_ms"), r.get("request_ms")
            complete = bool(code == 0 and r.get("request_completed") and r.get("fast_observed")
                            and not r.get("error") and t.get("prompt_n") and t.get("predicted_n")
                            and t.get("prompt_per_second") and t.get("predicted_per_second"))
            storage = r.get("startup_storage") or {}
            read_ms = storage.get("read_ms")
            fast_bytes = storage.get("fast_bytes")
            ingress = fast_bytes / read_ms / 1e6 if fast_bytes and read_ms and read_ms > 0 else None
            inference_ok = bool(r.get("request_completed") and not r.get("error")
                                and t.get("prompt_n") and t.get("predicted_n"))
            reasons = []
            if not inference_ok: reasons.append("inference incomplete")
            if not policy.startswith("ordinary"):
                if not r.get("rootsmap_used"): reasons.append("RootsMap not observed")
                if not r.get("no_weight_reload"): reasons.append("no-reload check not satisfied")
                if not policy.startswith("mapped") and not r.get("device_local_observed"):
                    reasons.append("device-local publication not observed")
                if policy.startswith("shared") and not r.get("shared_storage_observed"):
                    reasons.append("shared storage not qualified")
            if not r.get("native_no_stream_observed"): reasons.append("native no-stream check not satisfied")
            for key in ("native_loader_warning","shared_storage_warning","adaptive_schedule_warning"):
                if r.get(key): reasons.append(r[key])
            if not complete and not reasons: reasons.append("smoke qualification or process exit failed")
            row = dict(config=name, policy=policy, repeat=rep+1, batch=b, ubatch=u,
                       depth=depth, chunk_kib=chunk, ok=complete, exit_code=code,
                       inference_ok=inference_ok, qualification_notes=reasons,
                       storage_read_ms=read_ms, gpu_ingress_gbps=ingress,
                       fallback_bytes=storage.get("fallback_bytes"),
                       no_weight_reload=r.get("no_weight_reload"),
                       native_no_stream=r.get("native_no_stream_observed"),
                       startup_ms=startup, request_ms=request,
                       total_ms=startup+request if startup is not None and request is not None else None,
                       prompt_tokens=t.get("prompt_n"), output_tokens=t.get("predicted_n"),
                       prompt_tps=t.get("prompt_per_second"), generation_tps=t.get("predicted_per_second"),
                       rootsmap=r.get("rootsmap_used"), device_local=r.get("device_local_observed"),
                       shared_storage=r.get("shared_storage_observed"), gpu_bytes=r.get("striped_gpu_bytes"),
                       host_bytes=r.get("striped_host_bytes"), finish_reason=r.get("finish_reason"),
                       response_hash=hashlib.sha256(r.get("text","").encode()).hexdigest() if complete else None,
                       error=r.get("error") or (None if complete else "; ".join(reasons)),
                       folder=str(folder))
            rows.append(row)
            (root/"runs.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
            print(json.dumps({k: row[k] for k in ("ok","inference_ok","startup_ms","prompt_tps","generation_tps","output_tokens","gpu_ingress_gbps","rootsmap","device_local","shared_storage","error")}),flush=True)
            time.sleep(a.pause)
    summary = []
    for name, *_ in configs:
        group = [r for r in rows if r["config"] == name and r["ok"]]
        observed = [r for r in rows if r["config"] == name and r["inference_ok"]]
        item = dict(config=name, passed=len(group), attempted=a.repeat, inference_completed=len(observed))
        for key in ("startup_ms","prompt_tps","generation_tps","total_ms","gpu_ingress_gbps"):
            item[key] = median(group,key)
        item["unqualified_generation_tps"] = median([r for r in observed if not r["ok"]],"generation_tps")
        item["prompt_counts"] = ",".join(map(str,sorted({r["prompt_tokens"] for r in group})))
        item["output_counts"] = ",".join(map(str,sorted({r["output_tokens"] for r in group})))
        item["unique_responses"] = len({r["response_hash"] for r in group})
        summary.append(item)
    with (root/"summary.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for item in summary: print(json.dumps(item),flush=True)
    print("Summary:",root/"summary.csv")
    return 0 if all(item["passed"] == a.repeat for item in summary) else 1

if __name__ == "__main__":
    raise SystemExit(main())
