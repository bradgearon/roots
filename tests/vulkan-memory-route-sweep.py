"""Run isolated, fully verified Vulkan file ingress routes (Windows).

Direct mapped reads are experimental and known to have corrupted data.
They are opt-in, run in separate processes, and stop at the first failed
size by default. No route claims native peer DMA. The file is read-only.
"""
import argparse
import json
from pathlib import Path
import random
import re
import statistics
import subprocess
import tempfile

ROUTES = ("mapped-cpu", "queued-staged", "direct-experimental")
SIZES = (4, 16, 64, 256, 1024, 4096)
MIB = 2**20

def fields(log, prefix):
    lines = [line for line in log.splitlines() if line.startswith(prefix)]
    return dict(re.findall(r"(\w+)=([^\s]+)", lines[-1])) if lines else {}

def parse(log, code, route, size):
    a = fields(log, "route_result=")
    v = fields(log, "route_verification=")
    name = route.replace("-", "_")
    phase = fields(log, "route_phase=").get("route_phase", "before_gpu_init")
    out = {"valid": False, "exit": code, "native_p2p_qualified": False, "last_phase": phase}
    limits = fields(log, "route_allocation_limits")
    req = fields(log, "route_allocation_requirements")
    compatibility = fields(log, "route_memory_compatibility")
    if "memory_type_bits" in compatibility:
        out["allocation_memory_type_bits"] = compatibility["memory_type_bits"]
        out["allocation_required_bytes"] = int(compatibility["required_bytes"])
    for key, value in {**limits, **req}.items():
        if key in ("requested_bytes", "max_memory_allocation_bytes", "max_storage_buffer_range", "alignment", "memory_type", "bytes"):
            try:
                out["allocation_"+key] = int(value)
            except ValueError:
                pass
    try:
        out.update({k: int(a[k]) for k in ("requested_bytes", "completed_bytes", "requests",
            "peak_pending", "peak_pending_bytes", "staging_capacity_bytes", "staged_io_bytes", "win32_error")})
        out.update({k: float(a[k]) for k in ("transfer_ms", "cpu_ms", "copy_ms")})
        out["verified_bytes"] = int(v.get("verified_bytes", 0))
        out["verification_ms"] = float(v.get("verification_ms", 0))
        valid = (code == 0 and a["route_result"] == v.get("route_verification") == name
            and out["requested_bytes"] == out["completed_bytes"] == out["verified_bytes"] == size
            and out["transfer_ms"] > 0 and out["win32_error"] == 0
            and v.get("gpu_copy_verified") == "true"
            and a.get("native_p2p_qualified") == v.get("native_p2p_qualified") == "false"
            and (out["staged_io_bytes"] == size if route == "queued-staged" else out["staged_io_bytes"] == 0)
            and (0 < out["staging_capacity_bytes"] <= 256*MIB if route == "queued-staged"
                 else out["staging_capacity_bytes"] == (16*MIB if route == "mapped-cpu" else 0)))
        out["valid"] = valid
        if valid:
            out["throughput_gb_s"] = size / out["transfer_ms"] / 1e6
    except (KeyError, ValueError, OverflowError):
        pass
    if not out["valid"]:
        errors = [x for x in log.splitlines() if "Experiment failed/unsupported:" in x or "readfile_rejected" in x]
        out["failure"] = ("timeout" if code == -1 else "process launch failed" if code == -2
                          else errors[-1] if errors else "missing or failed qualification")
        out["log_tail"] = log.splitlines()[-12:]
    return out

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--sizes-mib", type=int, nargs="+", default=list(SIZES))
    p.add_argument("--offset-mib", type=int, default=4)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--timeout", type=int, default=240)
    p.add_argument("--include-direct", action="store_true")
    p.add_argument("--continue-direct-after-failure", action="store_true")
    a = p.parse_args()
    if not (0 <= a.device <= 2**32-1 and a.offset_mib >= 0 and 1 <= a.repeats <= 10 and a.timeout > 0
            and all(4 <= x <= 4096 for x in a.sizes_mib)):
        p.error("invalid device, sizes, offset, repeats or timeout")
    engine, model = a.engine.resolve(strict=True), a.model.resolve(strict=True)
    offset = a.offset_mib*MIB
    routes = ROUTES if a.include_direct else ROUTES[:2]
    folder = Path(tempfile.mkdtemp(prefix="roots-vulkan-routes-"))
    print("Report folder:", folder, flush=True)
    rows, summary = [], []
    direct_failed = False
    rng = random.Random(42)
    for mib in sorted(set(a.sizes_mib)):
        n = mib*MIB
        if offset+n > model.stat().st_size:
            summary.append({"size_mib":mib,"skipped":"file range exceeds source length"})
            continue
        for rep in range(a.repeats):
            order = list(routes)
            rng.shuffle(order)
            for route in order:
                if route == "direct-experimental" and direct_failed and not a.continue_direct_after_failure:
                    continue
                cmd = [str(engine),str(model),str(a.device),str(offset),str(n),"--route",route,
                       "--qd","4","--chunk-kib","65536","--budget-mib","256"]
                try:
                    r = subprocess.run(cmd,cwd=engine.parent,stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,text=True,errors="replace",timeout=a.timeout)
                    log, code = r.stdout, r.returncode
                except subprocess.TimeoutExpired as e:
                    log=e.stdout or b""
                    if isinstance(log,bytes): log=log.decode(errors="replace")
                    code=-1
                except OSError as e:
                    log,code=str(e),-2
                path=folder/f"{mib}m-{route}-{rep+1}.log"
                path.write_text(log,encoding="utf-8")
                row=parse(log,code,route,n)
                row.update(size_mib=mib,route=route,repeat=rep+1,log=str(path))
                rows.append(row)
                print(f"{mib} MiB {route} #{rep+1}: "+(f"{row['throughput_gb_s']:.3f} GB/s" if row["valid"] else
                    f"FAILED [{row['last_phase']}] {row['failure']}"),flush=True)
                if route=="direct-experimental" and not row["valid"]:direct_failed=True
        for route in routes:
            group=[r for r in rows if r["size_mib"]==mib and r["route"]==route]
            passes=[r for r in group if r["valid"]]
            item={"size_mib":mib,"route":route,"passed":len(passes),"attempted":len(group),
                  "all_verified":len(passes)==a.repeats}
            if passes:
                for key in ("throughput_gb_s","transfer_ms","cpu_ms","copy_ms","verification_ms"):
                    item["median_"+key]=statistics.median(r[key] for r in passes)
            if not group:item["skipped"]="direct stopped after earlier failure"
            summary.append(item)
        (folder/"report.json").write_text(json.dumps({"summary":summary,"trials":rows,
            "native_p2p_qualified":False,"direct_failed":direct_failed,
            "notes":"Same source slice; cache state uncontrolled. CPU process time excludes verification. No physical PCIe or DRAM traffic counters."},indent=2),encoding="utf-8")
    report={"summary":summary,"trials":rows,"native_p2p_qualified":False,"direct_failed":direct_failed,
            "notes":"Same source slice; cache state uncontrolled. CPU process time excludes verification. No physical PCIe or DRAM traffic counters."}
    (folder/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
    print("Report:",folder/"report.json")
    return 0 if rows and all(r["valid"] for r in rows) else 1

if __name__=="__main__":
    raise SystemExit(main())
