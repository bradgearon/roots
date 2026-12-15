#!/usr/bin/env python3
"""Compare fixed-resident stock and auto RAX through the identical API.

No CMake or model conversion. The native host must already be built.
Two phases are sequential to avoid double VRAM residency.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "native/memory-fabric"))
from rax_host_build import resolve_rax_host
from rax_http_backend import RaxDecoder


def summarize(samples):
    tps = [row["telemetry"]["tokens_per_second"] for row in samples]
    return dict(samples=len(tps), median_tps=statistics.median(tps),
                min_tps=min(tps), max_tps=max(tps),
                median_prefill_ms=statistics.median(row["telemetry"]["prefill_ms"] for row in samples),
                median_decode_ms=statistics.median(row["telemetry"]["decode_ms"] for row in samples))


def phase(args, mode):
    # Pass the environment to the native child only; do not change user policy.
    env = dict(os.environ, ROOTS_RAX_FIXED_PROFILE=mode)
    env.pop("ROOTS_RAX_COGNITION_TRACE", None)
    # Exercise the exact benchmark prompt and token budget before admitting a profile.
    env["ROOTS_RAX_FIXED_VERIFY_PROMPT"] = args.prompt
    env["ROOTS_RAX_FIXED_VERIFY_MODE"] = args.prompt_mode
    env["ROOTS_RAX_FIXED_VERIFY_TOKENS"] = str(max(4, args.tokens))
    env["ROOTS_RAX_OPERATION_MEMO_MIB"] = "0"
    env["ROOTS_RAX_PROMPT_MEMO_MIB"] = "0"
    if args.shadow_projections and mode=="auto":
        env["ROOTS_RAX_FIXED_SHADOW"]="1"
    env["ROOTS_RAX_FIXED_PREPARED_REUSE"] = "1" if mode=="auto" and args.prepared_reuse else "0"
    env["ROOTS_RAX_FIXED_NATIVE_PAIRS"] = "1" if mode=="auto" and args.native_pairs else "0"
    env["ROOTS_RAX_FIXED_FUSED_GLU"] = "1" if mode=="auto" and args.fused_glu else "0"
    if args.disable_stock_fusion:
        env["GGML_CUDA_DISABLE_FUSION"] = "1"
    if args.disable_cuda_graphs:
        env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
    if args.disable_native_fusion:
        env["ROOTS_RAX_NATIVE_FUSION"] = "0"
    if args.disable_native_cache:
        env["ROOTS_RAX_NATIVE_CACHE"] = "0"
    start = time.monotonic()
    decoder = RaxDecoder(args, env=env)
    try:
        status = decoder.status_data.copy()
        startup_ms = (time.monotonic() - start) * 1000
        if status.get("model_route") not in ("dense", "routed_resident"):
            raise RuntimeError("benchmark supports fixed-resident models only")
        if mode == "stock" and status.get("rax_admitted") != "no":
            raise RuntimeError("stock control was not honored; rebuild the native host explicitly")
        if "rax_profile" not in status:
            raise RuntimeError("native profile telemetry missing; rebuild the native host explicitly")
        body = dict(prompt=args.prompt, prompt_mode=args.prompt_mode,
                    n_predict=args.tokens, temperature=0)
        for _ in range(args.warmup):
            decoder.complete(body)
        samples = [decoder.complete(body) for _ in range(args.repeat)]
        print("rax_fixed_phase=" + json.dumps(dict(mode=mode,
              startup_ms=startup_ms, status=status, **summarize(samples))), flush=True)
        return status, samples
    finally:
        decoder.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--host", type=Path)
    p.add_argument("--selection", default="gpu@auto+elastic+workers")
    p.add_argument("--gpu-layers", type=int, default=30)
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--threads", type=int, default=20)
    p.add_argument("--threads-batch", type=int, default=24)
    p.add_argument("--tokens", type=int, default=512)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--prompt", default="Explain the nature of love in detail.")
    p.add_argument("--prompt-mode", choices=("raw", "chat", "formatted"), default="chat")
    p.add_argument("--order", choices=("stock-first", "rax-first"), default="stock-first")
    p.add_argument("--disable-stock-fusion", action="store_true", help="Diagnostic: disable upstream CUDA fusion in both phases")
    p.add_argument("--disable-cuda-graphs", action="store_true", help="Diagnostic: disable upstream CUDA Graph replay in both phases")
    p.add_argument("--disable-native-fusion", action="store_true", help="Diagnostic: use split native executables")
    p.add_argument("--disable-native-cache", action="store_true", help="Diagnostic: use RAX reference kernels without JIT executable cache")
    p.add_argument("--shadow-projections", action="store_true", help="Compare real backend projection outputs before replacing them; startup diagnostics only")
    p.add_argument("--prepared-reuse", action="store_true", help="Share compatible prepared inputs across adjacent native nodes")
    p.add_argument("--native-pairs", action="store_true", help="Opt in to exact native projection pairs before stock GLU (implies prepared reuse)")
    p.add_argument("--fused-glu", action="store_true", help="Qualify and run persistent native gate/up/GLU kernels (implies native pairs)")
    a = p.parse_args()
    if not (1 <= a.repeat <= 100 and 0 <= a.warmup <= 20 and 1 <= a.tokens <= 1024
            and 128 <= a.context <= 131072 and a.tokens < a.context
            and 1 <= a.gpu_layers <= 256 and 1 <= a.threads <= 128 and 1 <= a.threads_batch <= 128):
        p.error("invalid benchmark bounds")
    a.gguf = a.model.resolve(strict=True)
    a.exe = resolve_rax_host(a.host)
    modes = ("stock", "auto") if a.order == "stock-first" else ("auto", "stock")
    results = {mode: phase(a, mode) for mode in modes}
    stock_status, stock = results["stock"]
    auto_status, auto = results["auto"]
    # Compare exact token IDs and end-of-generation status, not rendered text.
    expected = (stock[0]["tokens"], stock[0]["stop"])
    stock_repeat = all((row["tokens"], row["stop"]) == expected for row in stock)
    parity = stock_repeat and all((row["tokens"], row["stop"]) == expected for row in auto)
    a_tps, s_tps = summarize(auto)["median_tps"], summarize(stock)["median_tps"]
    admitted = auto_status.get("rax_admitted") == "yes"
    differences = []
    for i, row in enumerate(auto):
        actual = row["tokens"]
        first = next((j for j, (a, b) in enumerate(zip(expected[0], actual)) if a != b), min(len(expected[0]), len(actual)))
        if (actual, row["stop"]) != expected:
            differences.append(dict(sample=i, first_difference=first,
                stock_token=expected[0][first] if first < len(expected[0]) else None,
                auto_token=actual[first] if first < len(actual) else None))
    print("rax_fixed_comparison=" + json.dumps(dict(
        model=str(a.gguf), rax_admitted=admitted, profile=auto_status["rax_profile"],
        stock_repeat_parity=stock_repeat, token_parity=parity, differences=differences,
        diagnostics=dict(stock_fusion_disabled=a.disable_stock_fusion, cuda_graphs_disabled=a.disable_cuda_graphs,
                         native_fusion_disabled=a.disable_native_fusion, native_cache_disabled=a.disable_native_cache),
        stock_median_tps=s_tps, auto_median_tps=a_tps,
        speedup=(a_tps / s_tps if admitted and parity and s_tps > 0 else None),
        stock_gpu_layers=stock_status["gpu_layers"], auto_gpu_layers=auto_status["gpu_layers"],
        same_gpu_placement=stock_status["gpu_layers"] == auto_status["gpu_layers"])), flush=True)
    return 0 if admitted and parity else 2


if __name__ == "__main__":
    sys.exit(main())
