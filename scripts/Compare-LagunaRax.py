"""Qualify a real Laguna GGUF on the same native host used by the Roots API.

Runs stock, RAX, and a new-process RAX restart against identical coding
prompts. Does not delete caches or claim that resident routed execution is
expert paging. Logs contain exact token IDs and actual dispatch counters.
"""
import argparse
import json
import os
import pathlib
import re
import statistics
import subprocess
import sys

PROMPTS = (
    "Write a Python function that finds the longest substring without repeated characters. Explain its complexity, include tests, and handle Unicode.",
    "Implement a bounded thread-safe LRU cache in C++20. Explain locking and lifetime considerations and show a usage example.",
)

def fields(line):
    return dict(re.findall(r"([a-zA-Z0-9_]+)=([^\s]+)", line))

def run(args, model, label, stock=False, gemma=False):
    env = os.environ.copy()
    env.update(ROOTS_RAX_NATIVE_CACHE="1", ROOTS_RAX_NATIVE_FUSION="1",
               ROOTS_RAX_NATIVE_CACHE_TEST_WAIT="1",
               ROOTS_RAX_FIXED_PROFILE="stock" if stock else "auto")
    if args.cache:
        env["ROOTS_RAX_NATIVE_CACHE_DIR"] = str(args.cache.resolve())
    if args.profile_cache:
        env["ROOTS_RAX_PERSIST_DIR"] = str(args.profile_cache.resolve())
        env.pop("ROOTS_RAX_PERSIST_ARCHIVE", None)
    commands = "\n".join(
        [f"chat {args.tokens} {p.encode('utf-8').hex()}" for p in PROMPTS]
        + ["status", "quit", ""]
    )
    path = args.logs / (label + ".log")
    print(f"{label}: {model.name}; log={path}", flush=True)
    with path.open("w", encoding="utf-8") as log:
        p = subprocess.run(
            [str(args.host.resolve()), str(model.resolve()), str(args.gpu_layers),
             str(args.context), str(args.threads), str(args.threads_batch),
             "resident@auto+elastic+workers" if stock else "gpu@auto+elastic+workers"],
            input=commands, encoding="utf-8", errors="replace", env=env,
            stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout,
        )
    output = path.read_text(encoding="utf-8", errors="replace")
    if p.returncode:
        raise RuntimeError(f"{label}: host exited {p.returncode}; inspect {path}")
    def records(prefix):
        return [fields(line) for line in output.splitlines() if line.startswith(prefix + " ")]
    ready, status, results = records("rax_api_ready"), records("rax_api_status"), records("rax_api_result")
    adapters = records("rax_model_adapter=yes")
    # The paged status protocol predates model_route; recover the actual route
    # from the metadata admission record instead of assuming it from a name.
    route = (ready[-1].get("model_route") if ready else None) or (adapters[-1].get("model_route") if adapters else None)
    if not route and ready and "pool_bytes" in ready[-1]:
        route = "paged_routed"
    if not ready or not status or len(results) != len(PROMPTS):
        raise RuntimeError(f"{label}: incomplete native API run; inspect {path}")
    if any(r.get("status") != "ready" for r in (ready[-1], status[-1])):
        raise RuntimeError(f"{label}: model not ready; inspect {path}")
    if any(int(r.get("decoded_tokens", "0")) <= 0 for r in results):
        raise RuntimeError(f"{label}: no decoded tokens; inspect {path}")
    if stock and (route != "routed_resident" or status[-1].get("rax_admitted") != "no"):
        raise RuntimeError(f"{label}: stock control did not disable the resident RAX hook; inspect {path}")
    if not gemma and route not in ("routed_resident", "paged_routed"):
        raise RuntimeError(f"{label}: Laguna did not select a routed model adapter")
    if not gemma and not re.search(r"architecture=laguna\b", output):
        raise RuntimeError(f"{label}: expected a Laguna architecture GGUF")
    slots = sum(int(r.get("expert_slots", "0")) for r in results)
    gpu_slots = sum(int(r.get("expert_gpu_slots", "0")) for r in results)
    memo_slots = sum(int(r.get("expert_memo_slots", "0")) for r in results)
    summary = dict(
        label=label, route=route,
        gpu_layers=status[-1].get("gpu_layers"), cpu_layers=status[-1].get("cpu_layers"),
        profile=status[-1].get("rax_profile"), admitted=status[-1].get("rax_admitted"),
        routed_kernel=status[-1].get("routed_kernel"),
        routed_host_submissions=int(status[-1].get("routed_host_submissions", "0")),
        request_rax_submissions=sum(int(r.get("rax_host_submissions", "0")) for r in results),
        routed_disk_hits=len(re.findall(r"rax_native_executable=disk_hit[^\n]*route=routed\b", output)),
        routed_native_dispatches=len(re.findall(r"rax_native_dispatch=yes[^\n]*route=routed\b", output)),
        expert_slots=slots, expert_gpu_hit_rate=gpu_slots / (slots - memo_slots) if slots > memo_slots else None,
        persistent_cache=status[-1].get("persistent_cache"),
        persistent_profile_restored=ready[-1].get("persistent_profile_restored"),
        warm_profile_promotions=sum(int(r.get("promoted_experts", "0")) for r in records("rax_expert_profile_warm=yes")),
        expert_upload_bytes=sum(int(r.get("expert_upload_bytes", "0")) for r in results),
        oracle_upload_bytes=sum(int(r.get("uploaded_reference_bytes", "0")) for r in records("rax_moe_stock_oracle=yes")),
        decode_tps=statistics.median(float(r["tokens_per_second"]) for r in results),
        tokens=[r["tokens"] for r in results],
    )
    print(json.dumps({k:v for k,v in summary.items() if k != "tokens"}, indent=2), flush=True)
    return summary

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--laguna", type=pathlib.Path, required=True)
    p.add_argument("--gemma", type=pathlib.Path)
    p.add_argument("--host", type=pathlib.Path, default=pathlib.Path("build/rax-live/Release/roots-rax-host.exe"))
    p.add_argument("--cache", type=pathlib.Path, help="Existing persistent native executable cache directory; never deleted")
    p.add_argument("--logs", type=pathlib.Path, default=pathlib.Path("build/laguna-qualification"))
    p.add_argument("--profile-cache", type=pathlib.Path, help="Optional persistent model routing-profile directory")
    p.add_argument("--gpu-layers", type=int, default=30)
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--threads", type=int, default=20)
    p.add_argument("--threads-batch", type=int, default=24)
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--target-tps", type=float, default=80)
    p.add_argument("--timeout", type=int, default=1800)
    args = p.parse_args()
    for path in (args.host, args.laguna, args.gemma):
        if path is not None and not path.is_file():
            p.error(f"not a file: {path}")
    if args.tokens <= 0 or args.tokens >= args.context:
        p.error("tokens must be positive and below context")
    args.logs.mkdir(parents=True, exist_ok=True)
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)
    stock = run(args, args.laguna, "laguna-stock", stock=True)
    first = run(args, args.laguna, "laguna-rax-first")
    warm = run(args, args.laguna, "laguna-rax-restart")
    gemma = run(args, args.gemma, "gemma-rax", gemma=True) if args.gemma else None
    report = dict(
        stock=stock, first=first, restart=warm, gemma=gemma,
        token_parity=stock["tokens"] == first["tokens"] == warm["tokens"],
        routed_executable_cache_reused=warm["routed_disk_hits"] > 0 and warm["routed_native_dispatches"] > 0,
        routed_runtime_active=warm["routed_kernel"] == "qualified_resident" and warm["routed_host_submissions"] > 0,
        expert_paging_active=warm["route"] == "paged_routed" and warm["expert_slots"] > 0,
        expert_profile_reused=warm["persistent_cache"] == "yes" and warm["persistent_profile_restored"] == "yes",
        stock_speedup=warm["decode_tps"] / stock["decode_tps"],
        target_met=warm["decode_tps"] >= args.target_tps,
        gemma_speedup=warm["decode_tps"] / gemma["decode_tps"] if gemma else None,
    )
    (args.logs / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k not in ("stock","first","restart","gemma")}, indent=2))
    # Do not accept stock fallback or a cache artifact without actual dispatch.
    ok = (report["token_parity"] and report["routed_executable_cache_reused"]
          and report["expert_paging_active"] and report["expert_profile_reused"]
          and report["target_met"] and report["stock_speedup"] >= 1)
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
