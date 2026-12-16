#!/usr/bin/env python3
"""Controlled same-program RFC 0.4 comparisons; every invocation validates."""
import argparse
import json
import os
from pathlib import Path
import subprocess


def run(exe, count, mode, settings):
    env = os.environ.copy()
    # Prevent inherited test or tuning flags from contaminating comparisons.
    for key in ("ROOTS_RFC_CPU_MODE", "ROOTS_RFC_DISABLE_CPU_DIRECT",
                "ROOTS_RFC_DISABLE_AFFINE_REDUCE", "ROOTS_RFC_DISABLE_REPLAY",
                "ROOTS_RFC_DISABLE_CAPTURE", "ROOTS_RFC_DISABLE_PERSISTENT_BANK",
                "ROOTS_RFC_REQUIRE_REPLAY", "ROOTS_RFC_REQUIRE_CPU",
                "ROOTS_RFC_REQUIRE_AVX2", "ROOTS_RFC_REQUIRE_FUSION",
                "ROOTS_RFC_REQUIRE_UNFUSED", "ROOTS_FABRIC_SERIAL_SEGMENTS",
                "ROOTS_RFC_DISABLE_PREPARED_PLAN", "ROOTS_RFC_DISABLE_ASYNC_READBACK",
                "ROOTS_RFC_REQUIRE_PREPARED", "ROOTS_RFC_REQUIRE_INTERPRETED",
                "ROOTS_RFC_REQUIRE_ASYNC_READBACK", "ROOTS_RFC_REQUIRE_SYNC_READBACK",
                "ROOTS_RFC_REQUIRE_HOST_VALIDATION"):
        env.pop(key, None)
    # Preserve RFC 0.4 baselines even on a newer executable.
    env.update(ROOTS_RFC_DISABLE_PREPARED_PLAN="1", ROOTS_RFC_DISABLE_ASYNC_READBACK="1")
    env.update(settings)
    p = subprocess.run([str(exe), "resident", str(count)], env=env,
                       capture_output=True, text=True)
    if p.returncode or "library qualification passed" not in p.stdout:
        raise RuntimeError(f"{mode}: {p.stdout}\n{p.stderr}")
    line = next((s for s in p.stdout.splitlines() if s.startswith("benchmark iterations=")), "")
    if not line:
        raise RuntimeError(f"{mode}: missing benchmark summary")
    fields = dict(v.split("=", 1) for v in line.split()[1:])
    if int(fields["iterations"]) != count or fields["validated"] != "yes":
        raise RuntimeError(f"{mode}: incomplete validation")
    result = {k: float(fields[k]) * 1000 for k in
              ("cold_ms", "warm_median_ms", "warm_p95_ms", "warm_min_ms")}
    record = dict(mode=mode, cold_us=result["cold_ms"],
                  warm_median_us=result["warm_median_ms"], warm_p95_us=result["warm_p95_ms"],
                  warm_min_us=result["warm_min_ms"],
                  **{k: int(fields.get(k, "0")) for k in
                     ("cpu_native_hits", "cpu_avx2_hits", "cpu_direct_hits",
                      "affine_reduce_hits", "graph_replay_hits", "descriptor_cache_hits",
                      "prepared_plan_hits", "async_readback_hits", "host_validation_hits")})
    print(json.dumps(record), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=Path, help="RAM rfc-library-check executable")
    parser.add_argument("--cuda", type=Path, help="CUDA rfc-library-check executable")
    parser.add_argument("--iterations", type=int, default=10000)
    args = parser.parse_args()
    if not (args.cpu or args.cuda) or not 3 <= args.iterations <= 1000000:
        parser.error("choose CPU and/or CUDA; iterations must be 3..1000000")
    records = []
    if args.cpu:
        exe = args.cpu.resolve(strict=True)
        modes = [
            ("cpu_scalar_staged_unfused", {"ROOTS_RFC_CPU_MODE": "scalar",
             "ROOTS_RFC_DISABLE_CPU_DIRECT": "1", "ROOTS_RFC_DISABLE_AFFINE_REDUCE": "1",
             "ROOTS_RFC_REQUIRE_CPU": "1", "ROOTS_RFC_REQUIRE_UNFUSED": "1"}),
            ("cpu_scalar_direct_unfused", {"ROOTS_RFC_CPU_MODE": "scalar",
             "ROOTS_RFC_DISABLE_AFFINE_REDUCE": "1", "ROOTS_RFC_REQUIRE_CPU": "1",
             "ROOTS_RFC_REQUIRE_UNFUSED": "1"}),
            ("cpu_generic_cpp_direct_unfused", {"ROOTS_RFC_CPU_MODE": "generic",
             "ROOTS_RFC_DISABLE_AFFINE_REDUCE": "1", "ROOTS_RFC_REQUIRE_UNFUSED": "1"}),
            ("cpu_generic_cpp_direct_fused", {"ROOTS_RFC_CPU_MODE": "generic",
             "ROOTS_RFC_REQUIRE_FUSION": "1"}),
            ("cpu_avx2_direct_unfused", {"ROOTS_RFC_CPU_MODE": "avx2",
             "ROOTS_RFC_DISABLE_AFFINE_REDUCE": "1", "ROOTS_RFC_REQUIRE_AVX2": "1",
             "ROOTS_RFC_REQUIRE_UNFUSED": "1"}),
            ("cpu_avx2_direct_fused", {"ROOTS_RFC_CPU_MODE": "avx2",
             "ROOTS_RFC_REQUIRE_AVX2": "1", "ROOTS_RFC_REQUIRE_FUSION": "1"}),
        ]
        for label, settings in modes:
            record = run(exe, args.iterations, label, settings)
            if ("staged" in label and record["cpu_direct_hits"]) or (
                    "direct" in label and record["cpu_direct_hits"] != args.iterations):
                raise RuntimeError(f"{label}: unexpected RAM route")
            records.append(record)
    if args.cuda:
        exe = args.cuda.resolve(strict=True)
        for label, settings in [
            ("cuda_descriptor_unfused", {"ROOTS_RFC_DISABLE_CAPTURE": "1",
             "ROOTS_RFC_DISABLE_AFFINE_REDUCE": "1", "ROOTS_RFC_REQUIRE_UNFUSED": "1"}),
            ("cuda_descriptor_fused", {"ROOTS_RFC_DISABLE_CAPTURE": "1",
             "ROOTS_RFC_REQUIRE_FUSION": "1"}),
            ("cuda_replay_unfused", {"ROOTS_RFC_DISABLE_AFFINE_REDUCE": "1",
             "ROOTS_RFC_REQUIRE_REPLAY": "1", "ROOTS_RFC_REQUIRE_UNFUSED": "1"}),
            ("cuda_replay_fused", {"ROOTS_RFC_REQUIRE_REPLAY": "1",
             "ROOTS_RFC_REQUIRE_FUSION": "1"}),
        ]:
            record = run(exe, args.iterations, label, settings)
            if record["descriptor_cache_hits"] != args.iterations - 1:
                raise RuntimeError(f"{label}: missing descriptor cache hits")
            records.append(record)
    baseline = {}
    for record in records:
        backend = record["mode"].split("_", 1)[0]
        baseline.setdefault(backend, record["warm_median_us"])
        record["speedup_vs_first_backend_mode"] = baseline[backend] / record["warm_median_us"]
    print(json.dumps({"validated": True, "comparisons": records}, indent=2))


if __name__ == "__main__":
    main()
