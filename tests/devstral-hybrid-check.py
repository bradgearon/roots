"""Single RTX 5080 Devstral 24B hybrid loading and decoding experiment.

No weight hashing, readback or synthetic draft acceptance. Runs an owned
loopback server per profile. Cache state is uncontrolled; rotate repetitions.
"""
import argparse
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import tempfile
import time
import urllib.request
import urllib.error

PROMPT = """Complete the Python function below with a short implementation.
def add_numbers(a: int, b: int) -> int:
    """ + '"""Return the sum of a and b."""\n    '

def rows(log, prefix):
    return [dict(re.findall(r"(\w+)=(\S+)", line))
            for line in re.findall(re.escape(prefix) + r"([^\r\n]+)", log)]

def storage(log):
    s = rows(log, "WDS Vulkan storage v2: ")
    a = rows(log, "WDS Vulkan NVMe admission: ")
    result = {key: sum(int(row.get(key, 0)) for row in s)
              for key in ("candidate_bytes", "unbuffered_bytes", "verified_bytes",
                          "fallback_bytes", "buffered_bytes", "shared_memory_bytes",
                          "unbuffered_failures", "buffered_failures")}
    result["fast_bytes"] = sum(int(row.get("fast_bytes", 0)) for row in a)
    return result

def profiles(eagle=False):
    p = [("mapped", False, False, "none"),
         ("nvme", True, False, "none"),
         ("nvme-host", True, True, "none"),
         ("nvme-ngram", True, True, "ngram-simple")]
    if eagle:
        p.append(("nvme-eagle-cpu", True, True, "draft-eagle3"))
    return p

def environment(bar, host, opt):
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith(("LLAMA_ARG_", "WDS_NVME_", "WDS_LLAMA_", "ROOTS_KV_", "ROOTS_QUEST_"))}
    env.update({
        "WDS_LLAMA_DIRECTSTORAGE": "0", "WDS_LLAMA_DIRECTSTORAGE_FINAL": "0",
        "WDS_LLAMA_VULKAN_BAR": str(int(bar)), "WDS_LLAMA_VULKAN_BAR_VERIFY": "0",
        "WDS_NVME_SECTOR_LAYOUT": "1", "WDS_NVME_STREAM": "1",
        "WDS_NVME_PACK_SECTORS": "1", "WDS_NVME_COALESCE": "1",
        "WDS_NVME_METADATA_CACHE": "1", "WDS_NVME_TRACE": "0",
        "WDS_NVME_QUEUE_DEPTH": str(opt.queue_depth),
        "WDS_NVME_CHUNK_KIB": str(opt.chunk_kib),
        "WDS_NVME_INFLIGHT_MIB": str(opt.inflight_mib),
        "WDS_NVME_SERVER_POOL_MIB": "0",
        "WDS_NVME_HOST_PREFETCH_MIB": str(opt.prefetch_mib if host else 0),
    })
    return env

def run_profile(opt, profile, folder):
    name, bar, host, spec = profile
    secret = secrets.token_hex(32)
    # Check an available loopback port. A racing bind fails in our owned child.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args = [str(opt.engine), "-m", str(opt.model), "--host", "127.0.0.1",
            "--port", str(port), "--api-key", secret, "--device", opt.device,
            "--split-mode", "none", "--main-gpu", "0", "--load-mode", "mmap",
            "-ngl", str(opt.gpu_layers), "--fit", "off", "--no-warmup",
            "--ctx-size", str(opt.context), "--parallel", "1", "--cache-ram", "0",
            "--threads", str(opt.threads), "--threads-batch", str(opt.threads),
            "--spec-type", spec, "--no-webui"]
    if spec == "ngram-simple":
        args += ["--spec-ngram-simple-size-n", "3", "--spec-ngram-simple-size-m", "8",
                 "--spec-ngram-simple-min-hits", "1", "--spec-draft-n-max", "8"]
    if spec == "draft-eagle3":
        args += ["--model-draft", str(opt.eagle_draft), "--device-draft", "none",
                 "--gpu-layers-draft", "0", "--threads-draft", str(opt.draft_threads),
                 "--threads-batch-draft", str(opt.draft_threads),
                 "--spec-draft-n-max", "8"]
    log = folder / "server.log"
    report = {"profile": name, "spec": spec, "log": str(log),
              "gpu_layers_requested": opt.gpu_layers, "context": opt.context,
              "readback": False, "cache_state": "uncontrolled",
              "ok": False, "requests": []}
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def request(route, data=None, timeout=2):
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/{route}",
            data=None if data is None else json.dumps(data).encode(),
            headers={"Authorization": "Bearer " + secret, "Content-Type": "application/json"})
        with opener.open(req, timeout=timeout) as response:
            return json.load(response)

    started = time.monotonic()
    with log.open("w", encoding="utf-8") as out:
        proc = subprocess.Popen(args, cwd=opt.engine.parent,
                                env=environment(bar, host, opt),
                                stdout=out, stderr=subprocess.STDOUT)
        try:
            deadline = started + opt.timeout
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"owned server exited {proc.returncode} before ready")
                try:
                    if request("health").get("status") == "ok":
                        break
                except (OSError, ValueError):
                    pass
                time.sleep(0.05)
            else:
                raise RuntimeError("model readiness timeout")
            report["ready_ms"] = (time.monotonic() - started) * 1000
            for i in range(2):
                before = time.monotonic()
                result = request("completion", {
                    "prompt": PROMPT, "n_predict": opt.tokens, "temperature": 0,
                    "seed": 42, "cache_prompt": False, "return_tokens": True,
                    "stream": False}, timeout=opt.timeout)
                output = result.get("content")
                timings = result.get("timings", {})
                tokens = result.get("tokens")
                if (not isinstance(output, str) or not output.strip()
                        or not isinstance(tokens, list) or not tokens
                        or not all(isinstance(t, int) for t in tokens)):
                    raise RuntimeError("completion missing generated text or token IDs")
                if not isinstance(timings, dict) or not timings.get("predicted_n"):
                    raise RuntimeError("completion missing generated token timing")
                report["requests"].append({"iteration": i + 1,
                    "wall_ms": (time.monotonic() - before) * 1000,
                    "output": output, "tokens": tokens, "timings": timings})
            raw = log.read_text(encoding="utf-8", errors="replace")
            report["storage"] = storage(raw)
            report["host_prefetch"] = rows(raw, "WDS Vulkan host prefetch: ")
            report["offloads"] = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", raw)
            report["draft_acceptance_log"] = re.findall(r"accepted\s+(\d+)\s*/\s*(\d+) draft tokens", raw)
            if not report["offloads"]:
                raise RuntimeError("no observed GPU layer placement")
            offloaded, total = map(int, report["offloads"][0])
            if not 0 < offloaded < total:
                raise RuntimeError("expected partial target GPU placement")
            if spec == "draft-eagle3" and not (
                    len(report["offloads"]) >= 2 and int(report["offloads"][-1][0]) == 0):
                raise RuntimeError("CPU-only draft placement not observed")
            if report["storage"]["verified_bytes"]:
                raise RuntimeError("unexpected GPU weight readback")
            if bar and report["storage"]["fast_bytes"] <= 0:
                raise RuntimeError("native fast GPU loading was not observed")
            if host and not any(r.get("event") == "returned" for r in report["host_prefetch"]):
                raise RuntimeError("host prefetch was not observed; inspect available RAM and logs")
            report["ok"] = True
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            report["error"] = str(exc).replace(secret, "[redacted]")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            report["owned_process_exited"] = proc.poll() is not None
    if not report["ok"]:
        report["failure_tail"] = log.read_text(encoding="utf-8", errors="replace").replace(
            secret, "[redacted]").splitlines()[-50:]
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True, help="Local Devstral Small 2 24B GGUF, preferably Q6_K")
    p.add_argument("--eagle-draft", type=Path, help="Optional matching converted EAGLE-3 GGUF")
    p.add_argument("--device", default="Vulkan0")
    p.add_argument("--gpu-layers", type=int, default=24)
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--draft-threads", type=int, default=4)
    p.add_argument("--prefetch-mib", type=int, default=8192)
    p.add_argument("--queue-depth", type=int, default=16)
    p.add_argument("--chunk-kib", type=int, default=16384)
    p.add_argument("--inflight-mib", type=int, default=256)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--only", choices=("mapped", "nvme", "nvme-host", "nvme-ngram", "nvme-eagle-cpu"))
    opt = p.parse_args()
    if not (re.fullmatch(r"Vulkan\d+", opt.device) and 1 <= opt.gpu_layers <= 128
            and 512 <= opt.context <= 65536 and 1 <= opt.threads <= 256
            and 1 <= opt.draft_threads <= 256 and 1 <= opt.prefetch_mib <= 32768
            and 1 <= opt.queue_depth <= 32 and 4 <= opt.chunk_kib <= 65536
            and 64 <= opt.inflight_mib <= 256 and 1 <= opt.tokens <= 512
            and opt.tokens + 256 < opt.context and 1 <= opt.repeats <= 10 and opt.timeout > 0):
        p.error("invalid bounded benchmark parameters")
    if opt.only == "nvme-eagle-cpu" and not opt.eagle_draft:
        p.error("--eagle-draft required for EAGLE-3")
    opt.engine = opt.engine.resolve(strict=True)
    opt.model = opt.model.resolve(strict=True)
    if opt.model.stat().st_size < 12_000_000_000:
        p.error("expected a single local large-model GGUF (at least 12 GB)")
    if opt.eagle_draft:
        opt.eagle_draft = opt.eagle_draft.resolve(strict=True)
    env = environment(False, False, opt)
    def inspect(flag):
        r = subprocess.run([str(opt.engine), flag], cwd=opt.engine.parent,
                           env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, errors="replace", timeout=30)
        if r.returncode:
            p.error(f"engine {flag} failed: {r.stdout[-2000:]}")
        return r.stdout
    help_text = inspect("--help")
    if "wds-vulkan-host-prefetch-v1" not in help_text:
        p.error("rebuild patched b11960 Vulkan engine")
    devices = inspect("--list-devices")
    if not any(re.search(r"\b" + re.escape(opt.device) + r"\b", line)
               and "5080" in line for line in devices.splitlines()):
        p.error("selected device was not reported as RTX 5080:\n" + devices)
    root = Path(tempfile.mkdtemp(prefix="roots-devstral-hybrid-"))
    suite = profiles(bool(opt.eagle_draft))
    if opt.only:
        suite = [item for item in suite if item[0] == opt.only]
    reports = []
    for rep in range(opt.repeats):
        offset = rep % len(suite)
        for profile in suite[offset:] + suite[:offset]:
            folder = root / f"{rep+1}-{profile[0]}"
            folder.mkdir()
            print("Running", profile[0], "log", folder / "server.log", flush=True)
            result = run_profile(opt, profile, folder)
            reports.append(result)
            print(json.dumps({k: v for k, v in result.items() if k not in ("failure_tail", "requests")}), flush=True)
    summary = {"model": str(opt.model), "model_bytes": opt.model.stat().st_size,
               "device": opt.device, "runs": reports,
               "note": "No transfer byte verification; host prefetch is an OS hint, not a RAM residency guarantee. Static CPU/GPU layer placement, not dynamic dense streaming. OS cache uncontrolled; no physical DMA claim."}
    (root / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Report:", root / "report.json")
    return 0 if all(r["ok"] and r["owned_process_exited"] for r in reports) else 1

if __name__ == "__main__":
    raise SystemExit(main())
