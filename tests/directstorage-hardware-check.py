"""Windows NVIDIA hardware acceptance. Requires real GGUF on a local SSD.
Run when the desktop GPU is idle. No model download, no unrelated process termination.
Timing is observed for the current OS cache state; this does not flush the cache."""
import argparse
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

def request(port, route, payload=None, timeout=10):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(f"http://127.0.0.1:{port}/{route}", data=data,
                                 headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as response:
        return json.load(response)

def run(exe, model, log, mode, port, timeout):
    enabled = mode in ("staged", "final")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))
    env = dict(os.environ)
    env = {k: v for k, v in env.items() if not k.upper().startswith("LLAMA_ARG_")}
    env["WDS_LLAMA_DIRECTSTORAGE"] = "1" if enabled else "0"
    env["WDS_LLAMA_DIRECTSTORAGE_FINAL"] = "1" if mode == "final" else "0"
    env["WDS_LLAMA_DIRECTSTORAGE_VERIFY"] = "1" if enabled else "0"
    env["WDS_LLAMA_GDS_PROBE"] = "1" if mode == "gds-probe" else "0"
    args = [str(exe), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
            "--load-mode", "none" if mode == "final" else "mmap", "-ngl", "all",
            "--ctx-size", "2048", "--parallel", "1", "--no-warmup", "--fit", "off"]
    started = time.monotonic()
    with log.open("w", encoding="utf-8") as output:
        proc = subprocess.Popen(args, cwd=exe.parent, env=env, stdout=output, stderr=subprocess.STDOUT)
        try:
            while time.monotonic() - started < timeout:
                if proc.poll() is not None:
                    raise RuntimeError(f"Owned engine exited {proc.returncode}; see {log}")
                try:
                    if request(port, "health", timeout=2).get("status") == "ok":
                        if proc.poll() is not None:
                            raise RuntimeError(f"Engine exited during readiness; see {log}")
                        break
                except (OSError, urllib.error.URLError, json.JSONDecodeError):
                    time.sleep(0.25)
            else:
                raise TimeoutError(f"Owned engine not ready; see {log}")
            ready = time.monotonic() - started
            outputs = []
            for prompt in ["Complete the sentence: The sky is", "The sum of two and three is"]:
                result = request(port, "completion", {
                    "prompt": prompt, "n_predict": 24, "temperature": 0, "seed": 42,
                    "cache_prompt": False, "return_tokens": True, "stream": False
                }, timeout=120)
                tokens = result.get("tokens")
                if not isinstance(tokens, list) or not tokens or not all(isinstance(x, int) for x in tokens):
                    raise RuntimeError("The engine did not return actual token IDs")
                outputs.append({"tokens": tokens, "content": result.get("content"), "timings": result.get("timings")})
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    text = log.read_text(encoding="utf-8", errors="replace")
    matches = re.findall(r"WDS DirectStorage: completed (\d+) tensor\(s\), (\d+) bytes, ([\d.]+) ms", text)
    paths = re.findall(r"WDS DirectStorage: final allocation bytes=(\d+); staged bytes=(\d+)", text)
    final_bytes = sum(int(x[0]) for x in paths)
    staged_bytes = sum(int(x[1]) for x in paths)
    total_bytes = sum(int(x[1]) for x in matches)
    verified_bytes = sum(int(x) for x in re.findall(r"WDS DirectStorage: verified GPU bytes=(\d+)", text))
    if final_bytes + staged_bytes != total_bytes:
        raise RuntimeError(f"Inconsistent transfer counters; see {log}")
    probes = []
    for line in re.findall(r"WDS GDS probe: ([^\r\n]+)", text):
        fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
        if fields:
            probes.append({k: int(v) if re.fullmatch(r"-?\d+", v) else v for k, v in fields.items()})
    return {"mode": mode, "ready_seconds": ready, "outputs": outputs, "gds_probes": probes,
            "final_bytes": final_bytes, "staged_bytes": staged_bytes, "verified_bytes": verified_bytes,
            "directstorage_tensors": sum(int(x[0]) for x in matches),
            "directstorage_bytes": sum(int(x[1]) for x in matches),
            "directstorage_transfer_ms": sum(float(x[2]) for x in matches), "log": str(log)}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--port", default=18081, type=int)
    parser.add_argument("--timeout", default=180, type=int)
    parser.add_argument("--minimum-staged-mib", default=1, type=int,
                        help="Require at least this much staged transfer; increase for release qualification.")
    parser.add_argument("--gds-probe", action="store_true", help="Load actual CUDA model weights and query NVIDIA driver capabilities; never qualify native storage DMA.")
    opt = parser.parse_args()
    engine, model = opt.engine.resolve(strict=True), opt.model.resolve(strict=True)
    folder = Path(tempfile.mkdtemp(prefix="wds-dstorage-"))
    if opt.minimum_staged_mib < 1:
        parser.error("--minimum-staged-mib must be positive")
    if opt.gds_probe:
        # Only launch the ordinary mapped loader. The native hook asks the
        # CUDA driver about existing weight buffers; no DirectStorage transfer.
        probe = run(engine, model, folder / "gds-probe.log", "gds-probe", opt.port, opt.timeout)
        mapped = run(engine, model, folder / "mapped.log", "mapped", opt.port, opt.timeout)
        parity = [x["tokens"] for x in probe["outputs"]] == [x["tokens"] for x in mapped["outputs"]]
        records = probe["gds_probes"]
        observed = bool(records) and all(
            {"cuda", "context", "driver", "rdma", "vmm_rdma", "pointer_rdma", "confirmed_nvme", "provider", "native_peer_bytes"} <= set(p)
            and p["cuda"] == p["context"] and p["driver"] > 0
            and p["provider"] == "absent" and p["native_peer_bytes"] == 0 for p in records)
        ok = observed and parity and not mapped["gds_probes"] and not probe["directstorage_bytes"] and not mapped["directstorage_bytes"]
        report = {"probe_completed": ok, "native_peer_dma_qualified": False,
                  "greedy_token_parity": parity, "probe": probe, "mapped": mapped,
                  "note": "A completed probe is not a native DMA transfer. Windows storage-provider mapping is still unavailable."}
        (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        print("Report:", folder / "report.json")
        return 0 if ok else 1
    # First run has no intentional prewarming by another test.
    staged = run(engine, model, folder / "staged.log", "staged", opt.port, opt.timeout)
    mapped = run(engine, model, folder / "mapped.log", "mapped", opt.port, opt.timeout)
    tokens = lambda result: [x["tokens"] for x in result["outputs"]]
    parity = tokens(staged) == tokens(mapped)
    qualified = (staged["staged_bytes"] >= opt.minimum_staged_mib * 1024**2 and
                 staged["verified_bytes"] == staged["staged_bytes"] and
                 staged["final_bytes"] == 0 and mapped["directstorage_bytes"] == 0 and parity)
    report = {"qualified": qualified, "greedy_token_parity": parity,
              "minimum_staged_mib": opt.minimum_staged_mib, "staged": staged, "mapped": mapped,
              "note": "Observed cache state, not a controlled cold-cache benchmark or exhaustive numerical proof."}
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("Report:", folder / "report.json")
    return 0 if qualified else 1

if __name__ == "__main__":
    raise SystemExit(main())
