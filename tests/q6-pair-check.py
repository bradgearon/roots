#!/usr/bin/env python3
"""Compare the two GPU Q6_K projection outputs, independently of sampling."""
import argparse
import array
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess

M = 10240
TRIALS = ("zero", "impulse", "random-scaled", "random")

def compare(ref, got):
    mismatched = sum(a != b for a, b in zip(ref, got))
    errors = [abs(a-b) for a,b in zip(ref,got)]
    worst = max(range(len(errors)), key=errors.__getitem__)
    rms = math.sqrt(sum(e*e for e in errors)/len(errors))
    scale = math.sqrt(sum(a*a for a in ref)/len(ref))
    return dict(elements=len(ref), mismatched=mismatched,
                max_abs=errors[worst], rms_error=rms,
                normalized_rms=rms/scale if scale else None,
                max_reference_abs=max(map(abs,ref)),
                actual_nonzero=sum(v != 0 for v in got),
                reference_nonzero=sum(v != 0 for v in ref),
                worst_index=worst, reference_at_worst=ref[worst],
                actual_at_worst=got[worst])

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("benchmarks/q6-pair-check"))
    a = p.parse_args()
    exe = a.exe.resolve()
    if not exe.is_file(): p.error("missing executable: "+str(exe))
    root = a.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("WDS_NVME_Q6_") or key in (
            "GGML_VK_FORCE_MMVQ", "GGML_VK_DISABLE_FUSION", "GGML_VK_PERF_LOGGER",
            "GGML_VK_PERF_LOGGER_CONCURRENT", "GGML_VK_PERF_LOGGER_FREQUENCY"):
            env.pop(key, None)
    env.update(WDS_NVME_Q6_ROWS="1", WDS_NVME_Q6_DIRECT_SCALES="1",
               GGML_VK_DISABLE_MMVQ="1")
    outputs = {}
    report = {}
    for name, mode in (("direct","0"),("paired","1"),("register-paired","2")):
        binary = root/(name+".bin")
        binary.unlink(missing_ok=True)
        e = env.copy()
        if mode != "0": e["WDS_NVME_Q6_PAIR"] = mode
        result = subprocess.run([str(exe),str(binary)],cwd=exe.parent,env=e,
                                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                timeout=180)
        log = result.stdout.decode("utf-8",errors="replace")
        (root/(name+".log")).write_text(log,encoding="utf-8")
        if result.returncode:
            raise RuntimeError(f"{name} exited {result.returncode}; see {root/(name+'.log')}")
        observed = re.findall(r"roots q6 pair mode: mode=(\d+)",log)
        if mode != "0" and mode not in observed:
            raise RuntimeError(f"{name}: dispatch mode {mode} not observed; inspect log")
        specialized = re.findall(r"roots q6 pair specialization: mode=(\d+) rows=(\d+) scales=(\d+)",log)
        if mode != "0" and (not specialized or any(t != (mode,"1","1") for t in specialized)):
            raise RuntimeError(f"{name}: shader specialization disagrees with host dispatch: {specialized}")
        if mode == "0" and specialized:
            raise RuntimeError("reference unexpectedly specialized a paired shader")
        if mode == "0" and "roots q6 pair dispatch: observed=1" in log:
            raise RuntimeError("reference unexpectedly used paired route")
        if "roots q6 direct scales: enabled=1" not in log:
            raise RuntimeError(f"{name}: direct scales not configured")
        data = binary.read_bytes()
        if len(data) != len(TRIALS)*2*M*4:
            raise RuntimeError(f"{name}: incorrect output length {len(data)}")
        values = array.array("f")
        values.frombytes(data)
        if not all(map(math.isfinite,values)):
            raise RuntimeError(f"{name}: non-finite output")
        outputs[name] = values
        report[name] = dict(sha256=hashlib.sha256(data).hexdigest(),
                            observed_modes=observed, shader_specializations=specialized, comparisons=[])
    for name in ("paired","register-paired"):
        for i, trial in enumerate(TRIALS):
            for j, projection in enumerate(("gate","up")):
                start = (i*2+j)*M
                metric = compare(outputs["direct"][start:start+M],outputs[name][start:start+M])
                metric.update(trial=trial,projection=projection)
                report[name]["comparisons"].append(metric)
                print(name,trial,projection,json.dumps(metric),flush=True)
    (root/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print("Summary:", root/"summary.json")
    return 0 if all(r["mismatched"] == 0 for name in ("paired","register-paired")
                    for r in report[name]["comparisons"]) else 1

if __name__ == "__main__":
    raise SystemExit(main())
