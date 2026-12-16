#!/usr/bin/env python3
"""Compare fresh-process CUDA executables without clearing the driver's disk cache."""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time


def run(exe, env):
    t0 = time.perf_counter()
    p = subprocess.run([str(exe)], capture_output=True, text=True, env=env)
    elapsed = (time.perf_counter() - t0) * 1000
    if p.returncode or "validated=yes allocated_bytes=0 retained_bytes=0" not in p.stdout:
        raise RuntimeError(f"{exe} failed: {p.stdout}\n{p.stderr}")
    lines = p.stdout.splitlines()
    results = []
    for line in lines:
        if line.startswith("line="):
            values = re.findall(r"\b(result|mismatch_count)=([0-9]+)", line)
            if values:
                results.append((line.split()[0], values))
    setup = [float(v) for v in re.findall(r"\bsetup_ms=([0-9.eE+-]+)", p.stdout)]
    warm = [float(v) for line in lines if "cache_hit=yes" in line
            for v in re.findall(r"\belapsed_ms=([0-9.eE+-]+)", line)]
    images = re.findall(r"gpu_module=(\w+) image=(\w+) arch=(\w+)", p.stdout)
    return dict(process_ms=elapsed, setup_ms=sum(setup), warm_dispatch_ms=sum(warm),
                images=images, results=results, stderr=p.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ptx", type=Path, required=True)
    parser.add_argument("--cubin", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--disable-driver-cache", action="store_true", help="set CUDA_CACHE_DISABLE=1 for both fresh processes")
    args = parser.parse_args()
    env = os.environ.copy()
    if args.disable_driver_cache:
        env["CUDA_CACHE_DISABLE"] = "1"
    if not 1 <= args.repeat <= 100:
        parser.error("repeat must be 1..100")
    paths = {k: getattr(args, k).resolve(strict=True) for k in ("ptx", "cubin")}
    if paths["ptx"] == paths["cubin"]:
        parser.error("choose two distinct executable files")
    metadata = {}
    for label, path in paths.items():
        info = subprocess.check_output([str(path), "--info"], text=True).strip()
        print(label, info)
        fields = dict(re.findall(r"(\w+)=([^\s]+)", info))
        if fields.get("backend") != "cuda0":
            raise RuntimeError("benchmark requires CUDA executables")
        if (fields.get("gpu_images") == "0") != (label == "ptx"):
            raise RuntimeError("wrong GPU image mode for " + label)
        metadata[label] = tuple(fields.get(key) for key in ("commands", "expanded_instructions", "peak_bytes", "optimization"))
    if metadata["ptx"] != metadata["cubin"]:
        raise RuntimeError("compiled program metadata differs; use identical source and optimization levels")
    records = {k: [] for k in paths}
    reference = None
    for i in range(args.repeat):
        order = ("ptx", "cubin") if i % 2 == 0 else ("cubin", "ptx")
        for label in order:
            sample = run(paths[label], env)
            if reference is None:
                reference = sample["results"]
            if sample["results"] != reference:
                raise RuntimeError("result mismatch between executables")
            if label == "cubin" and (not sample["images"] or any(x[1] != "cubin" for x in sample["images"])):
                raise RuntimeError("native binary test fell back to PTX or loaded no module")
            records[label].append(sample)
            print(json.dumps(dict(trial=i+1, mode=label, **sample)))
    medians = {label: {key: statistics.median(s[key] for s in samples)
                       for key in ("process_ms", "setup_ms", "warm_dispatch_ms")}
               for label, samples in records.items()}
    print(json.dumps(dict(medians=medians, result_parity=True,
                          driver_cache_disabled=env.get("CUDA_CACHE_DISABLE") == "1",
                          note="fresh process/context; warm dispatch measures cached operations within each process; O3 also compares affine specialization"), indent=2))


if __name__ == "__main__":
    main()
