#!/usr/bin/env python3
"""Sequential Gemma native performance sweep. No model rebuild or readback.

Short capped chat replays measure throughput, not application JSON validity.
Use --max-tokens 0 to preserve the original complete request.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import statistics
import shutil
import subprocess
import sys
import time

POLICIES = {
    "local": [],
    "hybrid": ["--weight-local-only", "--host-visible-vram", "allow"],
    "hybrid-shared": ["--weight-local-only", "--host-visible-vram", "allow", "--shared-storage"],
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

GPU_FIELDS = ("timestamp", "clocks.current.graphics", "clocks.current.memory",
              "power.draw", "temperature.gpu", "utilization.gpu", "utilization.memory")
GPU_KEYS = ("graphics_mhz", "memory_mhz", "power_w", "temperature_c",
            "gpu_util_pct", "memory_util_pct")

def gpu_samples(path, report):
    # nvidia-smi reports local wall clock; server response end minus
    # predicted_ms estimates the decode interval, excluding model ingress.
    start, end = report.get("request_start_epoch_s"), report.get("request_end_epoch_s")
    predicted = (report.get("timings") or {}).get("predicted_ms")
    decode_start = max(start, end - predicted/1000) if (
        isinstance(start,(int,float)) and isinstance(end,(int,float)) and
        isinstance(predicted,(int,float)) and predicted > 0) else None
    samples = []
    for row in csv.reader(path.read_text(encoding="utf-8",errors="replace").splitlines()):
        if len(row) != len(GPU_FIELDS): continue
        try:
            stamp = datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
        except ValueError:
            continue
        sample = {"epoch_s":stamp}
        for key, value in zip(GPU_KEYS,row[1:]):
            try: sample[key] = float(value.strip())
            except ValueError: sample[key] = None
        samples.append(sample)
    decode = [r for r in samples if decode_start is not None and decode_start <= r["epoch_s"] <= end]
    result = dict(samples=len(samples), decode_samples=len(decode), estimated_decode_start_epoch_s=decode_start)
    result.update({"decode_"+key:median(decode,key) for key in GPU_KEYS})
    return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "model", "map", "request-json"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--out", type=Path, default=Path("benchmarks/gemma-tune"))
    p.add_argument("--stage", choices=("allocation", "batch", "storage", "host", "hybrid", "decode", "scales", "packed", "pair", "register-pair", "submit", "submit-fine"), default="allocation")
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
    p.add_argument("--vk-op-profile", action="store_true", help="Diagnostic scale comparison with per-operation timings; not a throughput benchmark")
    p.add_argument("--gpu-telemetry", action="store_true", help="Sample NVIDIA clocks, power and utilization at 250 ms intervals")
    p.add_argument("--nvidia-index", default="0", help="nvidia-smi GPU index or UUID; explicitly select the device backing Vulkan0")
    a = p.parse_args()
    smi = shutil.which("nvidia-smi") if a.gpu_telemetry else None
    if a.gpu_telemetry and not smi: p.error("nvidia-smi not found in PATH")
    if not (1 <= a.repeat <= 20 and 0 <= a.max_tokens < a.context and a.pause >= 0):
        p.error("invalid repeat, token cap or pause")
    if not 1 <= a.ubatch <= a.batch <= a.context:
        p.error("invalid batch")
    for file in (a.engine, a.model, a.map, a.request_json):
        if not file.is_file(): p.error("missing file: "+str(file))
    if a.stage in ("storage","host") and a.policy.startswith("ordinary"):
        p.error("storage stage requires a striped policy")
    if a.stage in ("scales","packed","pair","register-pair","submit","submit-fine") and a.policy != "hybrid":
        p.error("scales stage requires --policy hybrid")
    if a.vk_op_profile and a.stage not in ("scales","packed","pair","register-pair","submit","submit-fine"):
        p.error("--vk-op-profile is only supported by scales, packed, pair, register-pair, submit and submit-fine stages")
    if a.stage == "host" and "shared" in a.policy:
        p.error("host sweep requires separate CPU and GPU staging rings")
    # Tuples: label, allocation/publication, logical batch, physical batch, GPU depth, GPU chunk KiB.
    host_configs = {}
    decode_configs = {}
    if a.stage == "allocation":
        configs = [(name, name, a.batch, a.ubatch, 8, 65536) for name in POLICIES]
    elif a.stage == "batch":
        configs = [(f"b{b}-u{u}", a.policy, b, u, 8, 65536)
                   for b,u in ((256,128),(512,256),(1024,512),(2048,512),(2048,1024))
                   if b <= a.context]
    elif a.stage == "hybrid":
        configs = [(name,name,a.batch,a.ubatch,12,65536)
                   for name in ("local","mapped","hybrid","hybrid-shared")]
    elif a.stage in ("scales","packed","pair","register-pair","submit","submit-fine"):
        if a.stage == "submit-fine":
            modes = ("adaptive-256","adaptive-128","nodes-32","nodes-64","nodes-96","nodes-128","register-nodes-128")
        else:
            modes = ("adaptive-256","nodes-128","nodes-256","nodes-512","nodes-1024") if a.stage == "submit" else (("direct","paired","register-paired") if a.stage == "register-pair" else (("direct","paired") if a.stage == "pair" else (("original","direct","packed") if a.stage == "packed" else ("original","direct"))))
        configs = [(name,a.policy,a.batch,a.ubatch,12,65536) for name in modes]
    elif a.stage == "decode":
        decode_configs = {"auto":("auto",0), "mmvq-force":("force",0),
                          "mmvq-disable":("disable",0), "submit-256":("auto",256),
                          "submit-512":("auto",512)}
        configs = [(name,a.policy,a.batch,a.ubatch,12,65536) for name in decode_configs]
    elif a.stage == "host":
        host_configs = {f"h{d}-c{c//1024}": (d,c)
                        for d,c in ((4,16384),(8,16384),(4,32768),(8,32768),(4,65536))}
        configs = [(name,a.policy,a.batch,a.ubatch,12,65536) for name in host_configs]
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
    reference_hash = None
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
            mmvq,nodes = decode_configs.get(name,("auto",0))
            if a.stage == "decode":
                cmd += ["--vk-mmvq",mmvq,"--vk-submit-nodes",str(nodes)]
            if a.stage in ("scales","packed","pair","register-pair","submit","submit-fine"):
                mmvq,nodes = "disable",int(name.rsplit("-",1)[1]) if a.stage in ("submit","submit-fine") else 256
                cmd += ["--vk-mmvq",mmvq,"--vk-submit-nodes",str(nodes),
                        "--vk-q6-rows","1","--vk-q6-wg","auto"]
                if name in ("direct","paired","register-paired") or a.stage in ("submit","submit-fine"): cmd += ["--vk-q6-direct-scales"]
                if a.stage in ("submit","submit-fine") and (name.startswith("nodes-") or name.startswith("register-nodes-")): cmd += ["--vk-decode-schedule","nodes-only"]
                if name == "paired": cmd += ["--vk-q6-pair"]
                if name == "register-paired" or name.startswith("register-nodes-"): cmd += ["--vk-q6-register-pair"]
                if name == "packed": cmd += ["--vk-q6-packed-scales"]
                if a.vk_op_profile: cmd += ["--vk-op-profile"]
            hd,hc = host_configs.get(name,(4,16384))
            if a.stage == "host":
                cmd += ["--host-storage-depth",str(hd),"--host-storage-chunk-kib",str(hc),
                        "--host-storage-inflight-mib",str(max(64,hd*hc//1024))]
            print(f"Run {rep+1}/{a.repeat}: {name}", flush=True)
            with (folder/"console.log").open("wb") as log:
                if smi:
                    with (folder/"gpu-telemetry.csv").open("wb") as gpu_log:
                        monitor = subprocess.Popen([smi,"-i",a.nvidia_index,
                            "--query-gpu="+",".join(GPU_FIELDS),
                            "--format=csv,noheader,nounits","-lms","250"],
                            stdout=gpu_log,stderr=subprocess.STDOUT)
                        try:
                            code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
                        finally:
                            if monitor.poll() is None: monitor.terminate()
                            try: monitor.wait(timeout=5)
                            except subprocess.TimeoutExpired: monitor.kill(); monitor.wait()
                else:
                    code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
            report_path = folder/"report.json"
            r = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
            t = r.get("timings") or {}
            gpu = gpu_samples(folder/"gpu-telemetry.csv",r) if smi else {}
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
                if policy.startswith("hybrid") and not r.get("weight_local_only_observed"):
                    reasons.append("scoped weight allocation not qualified")
                if "shared" in policy and not r.get("shared_storage_observed"):
                    reasons.append("shared storage not qualified")
            if not r.get("native_no_stream_observed"): reasons.append("native no-stream check not satisfied")
            for key in ("native_loader_warning","shared_storage_warning","adaptive_schedule_warning","weight_local_only_warning"):
                if r.get(key): reasons.append(r[key])
            response_hash = hashlib.sha256(r.get("text","").encode()).hexdigest() if inference_ok else None
            matches_reference = None
            if a.stage in ("scales","packed","pair","register-pair","submit","submit-fine"):
                if a.stage in ("pair","register-pair") and bool(r.get("vk_q6_pair_observed")) != (name in ("paired","register-paired")):
                    complete = False
                    reasons.append("paired dispatch not observed as requested")
                if a.stage == "register-pair" and bool(r.get("vk_q6_register_pair_observed")) != (name == "register-paired"):
                    complete = False
                    reasons.append("dual-accumulator mode not observed as requested")
                if bool(r.get("vk_q6_packed_scales_configured")) != (name == "packed"):
                    complete = False
                    reasons.append("unexpected packed-scale configuration")
                if bool(r.get("vk_q6_direct_scales_configured")) != (name != "original"):
                    complete = False
                    reasons.append("unexpected direct-scale configuration")
                if a.vk_op_profile and not r.get("vk_op_profile_top"):
                    complete = False
                    reasons.append("no Vulkan operation timings")
                if a.stage in ("submit","submit-fine"):
                    expect_nodes = name.startswith("nodes-") or name.startswith("register-nodes-")
                    expect_pair = name.startswith("register-nodes-")
                    if bool(r.get("vk_decode_nodes_only_observed")) != expect_nodes:
                        complete = False
                        reasons.append("node-budget schedule not observed as requested")
                    if bool(r.get("vk_q6_pair_observed")) != expect_pair or bool(r.get("vk_q6_register_pair_observed")) != expect_pair:
                        complete = False
                        reasons.append("register-pair route not observed as requested")
                baseline = "adaptive-256" if a.stage in ("submit","submit-fine") else ("direct" if a.stage in ("pair","register-pair") else "original")
                if name == baseline and complete and reference_hash is None:
                    reference_hash = response_hash
                if reference_hash is not None:
                    matches_reference = response_hash == reference_hash
                    if not matches_reference:
                        complete = False
                        reasons.append("response differs from reference shader")
                elif name != baseline:
                    complete = False
                    reasons.append("no qualified reference shader")
            if not complete and not reasons: reasons.append("smoke qualification or process exit failed")
            host_ms = r.get("striped_host_ms")
            host_bytes = r.get("striped_host_bytes")
            host_gbps = host_bytes / host_ms / 1e6 if host_bytes and host_ms and host_ms > 0 else None
            row = dict(config=name, policy=policy, repeat=rep+1, batch=b, ubatch=u,
                       vk_mmvq=mmvq, vk_submit_nodes=nodes,
                       host_depth=hd, host_chunk_kib=hc, host_read_ms=host_ms, host_ingress_gbps=host_gbps,
                       weight_local_only=r.get("weight_local_only_observed"),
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
                       response_hash=response_hash,
                       response_matches_reference=matches_reference,
                       diagnostic_profile=a.vk_op_profile,
                       direct_scales_configured=r.get("vk_q6_direct_scales_configured"),
                       packed_scales_configured=r.get("vk_q6_packed_scales_configured"),
                       q6_pair_observed=r.get("vk_q6_pair_observed"),
                       q6_register_pair_observed=r.get("vk_q6_register_pair_observed"),
                       decode_node_budget=r.get("vk_decode_node_budget_rows"),
                       vk_op_profile_blocks=r.get("vk_op_profile_blocks"),
                       vk_op_profile_top=r.get("vk_op_profile_top"),
                       vk_op_profile_tail_blocks=r.get("vk_op_profile_tail_blocks"),
                       gpu_telemetry=gpu,
                       error=r.get("error") or (None if complete else "; ".join(reasons)),
                       folder=str(folder))
            if smi:
                print("GPU telemetry:",json.dumps(gpu),flush=True)
                if not gpu.get("decode_samples"): print("WARNING: no timestamped decode samples; inspect gpu-telemetry.csv",flush=True)
            if a.stage in ("submit","submit-fine") and row.get("decode_node_budget"):
                print("Decode node budget:",json.dumps(row["decode_node_budget"]),flush=True)
            rows.append(row)
            (root/"runs.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
            print(json.dumps({k: row[k] for k in ("ok","inference_ok","startup_ms","prompt_tps","generation_tps","output_tokens","gpu_ingress_gbps","rootsmap","device_local","shared_storage","weight_local_only","host_read_ms","error")}),flush=True)
            if a.stage in ("submit","submit-fine") and rep == 0 and name == "adaptive-256" and not complete:
                print("STOP: adaptive baseline failed; remaining scheduling variants cannot be compared.",flush=True)
                print("Baseline engine log:",folder/"server.log",flush=True)
                print("Baseline report:",report_path,flush=True)
                print("Partial runs:",root/"runs.json",flush=True)
                return 1
            time.sleep(a.pause)
    summary = []
    for name, *_ in configs:
        group = [r for r in rows if r["config"] == name and r["ok"]]
        observed = [r for r in rows if r["config"] == name and r["inference_ok"]]
        item = dict(config=name, passed=len(group), attempted=a.repeat, inference_completed=len(observed))
        for key in ("startup_ms","prompt_tps","generation_tps","total_ms","gpu_ingress_gbps","host_read_ms","host_ingress_gbps"):
            item[key] = median(group,key)
        if smi:
            telemetry = [r["gpu_telemetry"] for r in group if r["gpu_telemetry"].get("decode_samples")]
            item["gpu_decode_samples"] = sum(r["decode_samples"] for r in telemetry)
            for key in GPU_KEYS: item["decode_"+key] = median(telemetry,"decode_"+key)
        if a.stage in ("submit","submit-fine"):
            budgets = [b for r in group for b in (r.get("decode_node_budget") or [])]
            item["observed_graph_nodes"] = median(budgets,"nodes")
            item["observed_graph_submits"] = median(budgets,"submits")
        item["unqualified_generation_tps"] = median([r for r in observed if not r["ok"]],"generation_tps")
        item["prompt_counts"] = ",".join(map(str,sorted({r["prompt_tokens"] for r in group})))
        item["output_counts"] = ",".join(map(str,sorted({r["output_tokens"] for r in group})))
        item["diagnostic_profile"] = a.vk_op_profile
        item["matching_reference_runs"] = sum(r["response_matches_reference"] is True for r in group)
        item["unique_responses"] = len({r["response_hash"] for r in group})
        item["response_hashes"] = ",".join(sorted({r["response_hash"] for r in group if r["response_hash"]}))
        summary.append(item)
    with (root/"summary.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for item in summary: print(json.dumps(item),flush=True)
    if a.vk_op_profile:
        profile_rows = []
        for name,*_ in configs:
            group = [r for r in rows if r["config"] == name and r["ok"] and r.get("vk_op_profile_tail_blocks")]
            operations = {}
            for r in group:
                for op in r.get("vk_op_profile_top") or []:
                    operations.setdefault(op["operation"],[]).append(
                        {"us_per_block":op["sum_us"]/r["vk_op_profile_tail_blocks"],
                         "calls_per_block":op["calls"]/r["vk_op_profile_tail_blocks"]})
            for op, values in operations.items():
                profile_rows.append(dict(config=name,operation=op,runs=len(values),
                    median_us_per_block=median(values,"us_per_block"),
                    median_calls_per_block=median(values,"calls_per_block")))
        if profile_rows:
            with (root/"operation-summary.csv").open("w",encoding="utf-8",newline="") as out:
                writer = csv.DictWriter(out,fieldnames=list(profile_rows[0]))
                writer.writeheader()
                writer.writerows(profile_rows)
            print("Operation summary:",root/"operation-summary.csv")
        print("DIAGNOSTIC ONLY: instrumentation affects throughput; inspect runs.json and server.log for operation timings.")
    print("Summary:",root/"summary.csv")
    return 0 if all(item["passed"] == a.repeat for item in summary) else 1

if __name__ == "__main__":
    raise SystemExit(main())
