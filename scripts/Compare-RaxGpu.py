#!/usr/bin/env python3
"""Compare the same retained RAX API across models, excluding startup GPU activity.
Device-level NVIDIA samples are not per-process utilization. Keep other GPU
applications idle. Native counters describe host submissions, not kernel replays.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "native" / "memory-fabric"))
from rax_http_backend import RaxDecoder

FIELDS = ("utilization.gpu", "utilization.memory", "memory.used", "power.draw")

def gpu_sample(index):
    command = ["nvidia-smi", "-i", index, "--query-gpu=" + ",".join(FIELDS),
               "--format=csv,noheader,nounits"]
    out = subprocess.check_output(command, text=True, timeout=5, stderr=subprocess.DEVNULL)
    rows = list(csv.reader(out.splitlines()))
    if len(rows) != 1 or len(rows[0]) != len(FIELDS):
        raise ValueError("expected exactly one NVIDIA GPU")
    return dict(zip(FIELDS, [float(v.strip()) if v.strip() not in ("[N/A]", "N/A", "[Not Supported]") else None for v in rows[0]]))

def summarize(samples):
    result = {"samples": len(samples)}
    for field in FIELDS:
        values = [s[field] for s in samples if s[field] is not None]
        if values:
            result[field + ".mean"] = statistics.mean(values)
            result[field + ".max"] = max(values)
    return result

def run_model(args, model, label, fixed=False):
    env = dict(os.environ)
    env.pop("ROOTS_RAX_SKIP_CHAT_PROBE", None)
    env["ROOTS_RAX_OPERATION_MEMO_MIB"] = str(args.memo_mib)
    env["ROOTS_RAX_PROMPT_MEMO_MIB"] = "0"
    # Delta instrumentation performs synchronizing readbacks, so exclude
    # it from throughput comparisons.
    env.pop("ROOTS_RAX_ACTIVATION_DELTA", None)
    env.pop("ROOTS_RAX_FIXED_PROFILE", None)
    if fixed:
        env["ROOTS_RAX_DENSE_WORKERS"] = "0"
        env["ROOTS_RAX_FIXED_PROFILE"] = "stock"
    config = argparse.Namespace(exe=args.host, gguf=model, gpu_layers=args.gpu_layers,
        context=args.context, threads=args.threads, threads_batch=args.threads_batch,
        selection="gpu@auto+elastic+workers")
    log_path = args.output / (label + ".log")
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        print("Loading " + label + " (startup log: " + str(log_path) + ")", flush=True)
        start = time.monotonic()
        dec = RaxDecoder(config, env=env, diagnostic_stream=log)
        startup = time.monotonic() - start
        try:
            initial = dec.status_data.copy()
            results = []
            for i in range(args.repeats):
                samples, errors = [], []
                stop = threading.Event()
                def monitor():
                    while not stop.is_set():
                        try:
                            sample = gpu_sample(args.gpu)
                            if not stop.is_set():
                                samples.append(sample)
                        except (OSError, ValueError, subprocess.SubprocessError) as exc:
                            errors.append(str(exc))
                            break
                        stop.wait(0.2)
                thread = threading.Thread(target=monitor, daemon=True)
                thread.start()
                begin = time.monotonic()
                try:
                    response = dec.complete(dict(prompt=args.prompt, prompt_mode="chat",
                        n_predict=args.tokens, temperature=0))
                finally:
                    wall = time.monotonic() - begin
                    stop.set()
                    thread.join()
                metrics = response["telemetry"]
                row = dict(run=i+1, wall_seconds=wall, gpu=summarize(samples),
                    gpu_sampling_error=errors[0] if errors else None,
                    tokens_predicted=response["tokens_predicted"], telemetry=metrics,
                    token_sha256=hashlib.sha256(json.dumps(response["tokens"]).encode()).hexdigest(),
                    output=response["content"], status=dec.status_data.copy())
                results.append(row)
                print(json.dumps(dict(model=label, run=i+1, gpu=row["gpu"], telemetry=metrics)), flush=True)
            return dict(model=str(model), label=label, startup_seconds=startup,
                        initial_status=initial, runs=results)
        finally:
            dec.close()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--devstral", type=Path, required=True)
    p.add_argument("--gemma", type=Path, required=True)
    p.add_argument("--host", default=str(ROOT / "build" / "rax-live" / "Release" / "roots-rax-host.exe"))
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID matching native CUDA0")
    p.add_argument("--gpu-layers", type=int, default=30)
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--threads", type=int, default=20)
    p.add_argument("--threads-batch", type=int, default=24)
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--memo-mib", type=int, default=0, help="0 for cold execution; 256 for exact cache trials")
    p.add_argument("--stock-control", action="store_true", help="also run Devstral fixed stock")
    p.add_argument("--prompt", default="Write a simple Python class for capturing time in a series. Explain its use and include an example.")
    p.add_argument("--output", type=Path, default=ROOT / "build" / "rax-gpu-comparison")
    a = p.parse_args()
    if a.repeats < 1 or not 1 <= a.tokens < a.context or a.memo_mib < 0:
        p.error("invalid repeat, token, context or memo budget")
    # Fail clearly if GPU observation is unavailable.
    print("Device baseline: " + json.dumps(gpu_sample(a.gpu)), flush=True)
    a.output.mkdir(parents=True, exist_ok=True)
    reports = []
    cases = [(a.devstral, "devstral", False), (a.gemma, "gemma", False)]
    if a.stock_control:
        cases.insert(0, (a.devstral, "devstral-stock", True))
    for model, label, fixed in cases:
        reports.append(run_model(a, model.resolve(strict=True), label, fixed))
        # Save completed runs even if a later model fails.
        (a.output / "comparison.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    for report in reports:
        runs = report["runs"]
        tps = [r["telemetry"]["tokens_per_second"] for r in runs]
        util = [r["gpu"].get("utilization.gpu.mean") for r in runs]
        util = [x for x in util if x is not None]
        print("{} median={:.2f} t/s gpu_mean={} token_repeat_parity={}".format(
            report["label"], statistics.median(tps), round(statistics.mean(util), 1) if util else "unavailable",
            len({r["token_sha256"] for r in runs}) == 1), flush=True)
    print("Report: " + str(a.output / "comparison.json"))

if __name__ == "__main__":
    main()
