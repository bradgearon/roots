"""Repeatable verified Vulkan NVMe queue benchmark; Windows, idle GPU.

Runs the standalone probe, never modifies the GGUF, and only ranks
configurations if every repetition passed full GPU and CPU byte checks.
Reported times exclude Vulkan initialization/canary/reference readback;
host-staged baseline includes the actual CPU-to-mapped-GPU copy.
Results reflect current device/OS cache state, not a guaranteed cold cache.
"""
import argparse
import json
from pathlib import Path
import random
import re
import statistics
import subprocess
import tempfile

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", required=True, type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--mib", type=int, default=64)
    p.add_argument("--offset-mib", type=int, default=4)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--depths", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    p.add_argument("--chunks-kib", type=int, nargs="+", default=[256, 1024, 4096])
    p.add_argument("--timeout", type=int, default=180)
    args = p.parse_args()
    if not 1 <= args.mib <= 128 or not 1 <= args.repeats <= 10:
        p.error("mib must be 1..128 and repeats 1..10")
    if args.device < 0 or args.offset_mib < 0 or args.timeout < 1:
        p.error("invalid device, offset or timeout")
    if any(not 1 <= x <= 32 for x in args.depths) or any(not 4 <= x <= 16384 for x in args.chunks_kib):
        p.error("depths must be 1..32 and chunks 4..16384 KiB")
    exe = args.engine.resolve(strict=True)
    model = args.model.resolve(strict=True)
    size, offset = args.mib * 2**20, args.offset_mib * 2**20
    if offset + size > model.stat().st_size:
        p.error("test range exceeds file size")
    out = Path(tempfile.mkdtemp(prefix="roots-nvme-queue-"))
    configs = [("sync", 1, args.mib * 1024)]
    configs += [("mapped", d, c) for d in dict.fromkeys(args.depths) for c in dict.fromkeys(args.chunks_kib)]
    # Same overlapped queue and chunk parameters, but an application
    # host buffer followed by CPU copy to mapped Vulkan memory.
    configs += [("host_staged", d, c) for d in dict.fromkeys(args.depths) for c in dict.fromkeys(args.chunks_kib)]
    jobs = [(cfg, repeat) for cfg in configs for repeat in range(args.repeats)]
    random.Random(42).shuffle(jobs)
    rows = []
    for idx, ((mode, depth, chunk), repeat) in enumerate(jobs):
        cmd = [str(exe), str(model), str(args.device), str(offset), str(size)]
        if mode == "sync":
            cmd += ["--sync"]
        else:
            cmd += ["--qd", str(depth), "--chunk-kib", str(chunk)]
            if mode == "host_staged":
                cmd += ["--host-staged"]
        try:
            run = subprocess.run(cmd, cwd=exe.parent, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, errors="replace", timeout=args.timeout)
            log, code = run.stdout, run.returncode
        except subprocess.TimeoutExpired as e:
            log = (e.stdout or b"")
            if isinstance(log, bytes):
                log = log.decode(errors="replace")
            code = -1
        path = out / f"{idx:03d}-{mode}-qd{depth}-{chunk}k-r{repeat}.log"
        path.write_text(log, encoding="utf-8")
        line = re.search(r"^queue_mode=.*$", log, re.M)
        fields = dict(re.findall(r"(\w+)=([^\s]+)", line.group(0))) if line else {}
        match = re.search(r"vulkan_verified_bytes=(\d+) gpu_copy_verified=true", log)
        valid = code == 0 and match is not None and int(match.group(1)) == size and bool(fields)
        result = {"mode": mode, "depth": depth, "chunk_kib": chunk, "repeat": repeat,
                  "valid": valid, "exit": code, "log": str(path)}
        if valid:
            for key in ("read_ms", "upload_ms", "transfer_ms", "throughput_mib_s"):
                result[key] = float(fields[key])
            result["peak_pending"] = int(fields["peak_pending"])
            result["effective_depth"] = int(fields["effective_depth"])
        rows.append(result)
        status = f"{result['throughput_mib_s']:.1f} MiB/s" if valid else f"FAILED (exit={code})"
        print(f"{idx+1}/{len(jobs)} {mode} qd={depth} chunk={chunk} KiB {status}", flush=True)
    summary = []
    for mode, depth, chunk in configs:
        group = [x for x in rows if (x["mode"], x["depth"], x["chunk_kib"]) == (mode, depth, chunk)]
        valid = [x for x in group if x["valid"]]
        entry = {"mode": mode, "depth": depth, "chunk_kib": chunk,
                 "passed": len(valid), "trials": len(group), "eligible": len(valid) == len(group)}
        if valid:
            entry["median_mib_s"] = statistics.median(x["throughput_mib_s"] for x in valid)
            entry["median_transfer_ms"] = statistics.median(x["transfer_ms"] for x in valid)
            entry["max_observed_pending"] = max(x["peak_pending"] for x in valid)
        summary.append(entry)
    summary.sort(key=lambda x: (x["eligible"], x.get("median_mib_s", 0)), reverse=True)
    report = {"verified_range_bytes": size, "offset_bytes": offset, "device": args.device,
              "native_p2p_qualified": False, "results": summary, "trials": rows,
              "notes": "Only all-pass configurations ranked. Same slice repeated, cache state uncontrolled. Timed read+copy, not full model startup."}
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for item in summary:
        if item["eligible"]:
            print(f"{item['mode']:12s} qd={item['depth']:2d} chunk={item['chunk_kib']:6d} KiB  "
                  f"{item['median_mib_s']:8.1f} MiB/s pending={item['max_observed_pending']}")
    print("Report:", out / "report.json")
    return 0 if any(x["eligible"] and x["mode"] == "mapped" for x in summary) else 1

if __name__ == "__main__":
    raise SystemExit(main())
