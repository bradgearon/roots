#!/usr/bin/env python3
"""RFC 0.5 factorial comparison of persistent plans and integrated DtoH."""
import argparse
import json
from pathlib import Path
import runpy
import statistics

run = runpy.run_path(str(Path(__file__).with_name("benchmark-rfc04.py")))["run"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=Path)
    parser.add_argument("--cuda", type=Path)
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if not (args.cpu or args.cuda) or not 3 <= args.iterations <= 1000000 or not 1 <= args.repeat <= 20:
        parser.error("choose CPU and/or CUDA; iterations 3..1000000, repeat 1..20")
    modes = []
    if args.cpu:
        for prepared in (False, True):
            modes.append((args.cpu.resolve(strict=True), "cpu_" + ("prepared" if prepared else "interpreted"),
                          {"ROOTS_RFC_CPU_MODE": "avx2", "ROOTS_RFC_REQUIRE_AVX2": "1",
                           "ROOTS_RFC_REQUIRE_FUSION": "1",
                           "ROOTS_RFC_DISABLE_PREPARED_PLAN": str(int(not prepared)),
                           "ROOTS_RFC_REQUIRE_PREPARED" if prepared else "ROOTS_RFC_REQUIRE_INTERPRETED": "1"}))
    if args.cuda:
        for replay in (False, True):
            for prepared in (False, True):
                for async_read in (False, True):
                    label = "cuda_" + ("replay" if replay else "descriptor") + "_" + (
                        "prepared" if prepared else "interpreted") + "_" + ("async" if async_read else "sync")
                    settings = {
                        "ROOTS_RFC_REQUIRE_FUSION": "1",
                        "ROOTS_RFC_DISABLE_CAPTURE": str(int(not replay)),
                        "ROOTS_RFC_DISABLE_PREPARED_PLAN": str(int(not prepared)),
                        "ROOTS_RFC_DISABLE_ASYNC_READBACK": str(int(not async_read)),
                        "ROOTS_RFC_REQUIRE_PREPARED" if prepared else "ROOTS_RFC_REQUIRE_INTERPRETED": "1",
                        "ROOTS_RFC_REQUIRE_ASYNC_READBACK" if async_read else "ROOTS_RFC_REQUIRE_SYNC_READBACK": "1"}
                    if replay:
                        settings["ROOTS_RFC_REQUIRE_REPLAY"] = "1"
                    if prepared:
                        settings["ROOTS_RFC_REQUIRE_HOST_VALIDATION"] = "1"
                    modes.append((args.cuda.resolve(strict=True), label, settings))
    records = {label: [] for _, label, _ in modes}
    for trial in range(args.repeat):
        # Alternate order to reduce systematic thermal/clock drift.
        for exe, label, settings in (modes if trial % 2 == 0 else reversed(modes)):
            r = run(exe, args.iterations, label, settings)
            if label.startswith("cuda_") and r["descriptor_cache_hits"] != args.iterations - 1:
                raise RuntimeError(f"{label}: missing descriptor cache hits")
            records[label].append(r)
    summary = []
    for label, rows in records.items():
        summary.append({
            "mode": label, "trials": len(rows),
            "validated_invocations": args.iterations * len(rows),
            **{key: statistics.median(r[key] for r in rows) for key in
               ("cold_us", "warm_median_us", "warm_p95_us", "warm_min_us")}})
    print(json.dumps({"validated": True, "comparisons": summary}, indent=2))


if __name__ == "__main__":
    main()
