#!/usr/bin/env python3
"""Devstral Q6_K: compare CPU FFN execution vs Vulkan host-weight streaming and speculation.
No weight readback. Separate processes; no automatic profile promotion.
"""
import argparse
import json
import os
import pathlib
import re
import socket
import statistics
import subprocess
import time
import urllib.request

PROMPTS = [
    "Write a Python function that merges overlapping intervals, including type hints, tests, and an explanation. Be thorough.",
    "Implement a C++17 bounded producer consumer queue with condition variables, shutdown, and a usage example. Explain the synchronization.",
]

def request(port, path, body=None, timeout=60):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read())

def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]

def override(layers):
    if not 1 <= layers <= 40:
        raise ValueError("host FFN layer count must be 1..40")
    return r"^blk\.(" + "|".join(map(str, range(layers))) + r")\.ffn_(gate|up|down)\.weight$=Vulkan_Host"

def copy_stats(log):
    records = re.findall(r"roots inference weight copy: bytes=(\d+) async=([01])", log)
    return {"async_bytes": sum(int(n) for n, a in records if a == "1"),
            "sync_bytes": sum(int(n) for n, a in records if a == "0"),
            "copy_calls": len(records)}

def environment(profile, trace):
    env = dict(os.environ)
    # Prevent stale settings from silently changing the comparison.
    for name in ("WDS_LLAMA_VULKAN_BAR_VERIFY", "WDS_NVME_SERVER_POOL_MIB",
                 "WDS_NVME_SERVER_WARM_SECONDS", "WDS_NVME_PREWARM_BUFFER_BYTES",
                 "GGML_VK_ASYNC_USE_TRANSFER_QUEUE", "GGML_OP_OFFLOAD_MIN_BATCH"):
        env.pop(name, None)
    env.update(WDS_LLAMA_VULKAN_BAR="1", WDS_NVME_GPU_PUBLICATION="1",
               WDS_NVME_GPU_PUBLICATION_FAST="1", WDS_NVME_GPU_PUBLICATION_CACHE="1",
               WDS_NVME_CHUNK_KIB="65536", WDS_NVME_QUEUE_DEPTH="4",
               WDS_NVME_INFLIGHT_MIB="256", WDS_NVME_INFERENCE_STREAM="1",
               WDS_NVME_INFERENCE_TRACE="1" if trace else "0")
    if profile != "cpu":
        env.update(GGML_VK_ASYNC_USE_TRANSFER_QUEUE="1", GGML_OP_OFFLOAD_MIN_BATCH="1")
    return env

def run(args, profile, trace=False):
    port = free_port()
    cmd = [str(args.engine), "-m", str(args.model), "--device", "Vulkan0",
           "-ngl", "all", "--fit", "off", "--load-mode", "mmap",
           "--override-tensor", override(args.host_layers),
           "-c", str(args.context), "-b", "256", "-ub", "128", "--parallel", "1",
           "--host", "127.0.0.1", "--port", str(port), "--metrics",
           "--no-op-offload" if profile == "cpu" else "--op-offload"]
    if profile == "spec":
        if args.draft:
            cmd += ["--spec-type", "draft-simple", "--spec-draft-model", str(args.draft),
                    "--spec-draft-device", "none", "--spec-draft-ngl", "0",
                    "--spec-draft-n-max", str(args.draft_max)]
        else:
            cmd += ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-max", str(args.draft_max)]
    logpath = args.out / (profile + ("-trace" if trace else "") + ".log")
    samples = []
    with logpath.open("wb") as output:
        started = time.perf_counter()
        proc = subprocess.Popen(cmd, stdout=output, stderr=subprocess.STDOUT,
                                cwd=args.engine.parent, env=environment(profile, trace))
        try:
            deadline = time.monotonic() + args.startup_timeout
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"{profile} server exited {proc.returncode}")
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"{profile} server readiness timeout")
                try:
                    if request(port, "/health", timeout=2).get("status") == "ok":
                        break
                except (OSError, ValueError):
                    pass
                time.sleep(.25)
            ready_ms = (time.perf_counter() - started) * 1000
            request_log_offset = logpath.stat().st_size
            for prompt in PROMPTS:
                result = request(port, "/completion", {
                    "prompt": prompt, "n_predict": 32 if trace else args.tokens,
                    "temperature": 0, "seed": 42, "cache_prompt": False,
                    "stream": False, "return_tokens": True,
                }, timeout=args.request_timeout)
                timings = result.get("timings", {})
                if not timings.get("predicted_n") or not timings.get("predicted_per_second"):
                    raise RuntimeError(f"missing decode timings: {timings}")
                samples.append({"timings": timings, "tokens": result.get("tokens"),
                                "content": result.get("content")})
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    log = logpath.read_text(encoding="utf-8", errors="replace")
    request_log = logpath.read_bytes()[request_log_offset:].decode("utf-8", errors="replace")
    accepted = re.findall(r"draft acceptance = [\d.]+ \(\s*(\d+) accepted /\s*(\d+) generated\)", request_log)
    return {"profile": profile, "trace": trace, "startup_ms": ready_ms, "samples": samples,
            "median_tps": statistics.median(s["timings"]["predicted_per_second"] for s in samples),
            "copies": copy_stats(request_log), "draft_accepted": sum(int(a) for a,b in accepted),
            "draft_generated": sum(int(b) for a,b in accepted), "log": str(logpath),
            "pinned_allocation_warning": "Failed to allocate pinned memory" in log}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=pathlib.Path, required=True)
    p.add_argument("--model", type=pathlib.Path, required=True)
    p.add_argument("--draft", type=pathlib.Path, help="Optional compatible draft GGUF on CPU")
    p.add_argument("--host-layers", type=int, default=16)
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--draft-max", type=int, default=8)
    p.add_argument("--startup-timeout", type=int, default=300)
    p.add_argument("--request-timeout", type=int, default=900)
    p.add_argument("--out", type=pathlib.Path, default=pathlib.Path("devstral-stream-results"))
    p.add_argument("--profiles", nargs="+", choices=["cpu","stream","spec"], default=["cpu","stream","spec"])
    p.add_argument("--trace", action="store_true", help="Separate short diagnostic runs; trace overhead excluded from speed samples")
    args = p.parse_args()
    for name in ("engine", "model", "draft"):
        value = getattr(args, name)
        if value is not None:
            value = value.resolve(strict=True)
            if not value.is_file():
                p.error(f"{name} must be a file")
            setattr(args, name, value)
    if not 1 <= args.host_layers <= 40 or args.context < 512 or not 1 <= args.tokens < args.context or not 1 <= args.draft_max <= 64:
        p.error("invalid layer, context, token, or draft limit")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for profile in args.profiles:
        for trace in ([False, True] if args.trace and profile != "cpu" else [False]):
            try:
                result = run(args, profile, trace)
                if trace and not result["copies"]["async_bytes"]:
                    result["error"] = "No async host-weight copy observed during requests; DMA streaming not demonstrated."
            except Exception as error:
                result = {"profile": profile, "trace": trace, "error": str(error)}
            results.append(result)
            (args.out / "report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(json.dumps({k:v for k,v in result.items() if k != "samples"}), flush=True)
    return int(any("error" in item for item in results))

if __name__ == "__main__":
    raise SystemExit(main())
