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
    enabled = mode != "mapped"
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))
    env = dict(os.environ)
    env = {k: v for k, v in env.items() if not k.upper().startswith("LLAMA_ARG_")}
    env["WDS_LLAMA_DIRECTSTORAGE"] = "1" if enabled else "0"
    env["WDS_LLAMA_DIRECTSTORAGE_FINAL"] = "1" if mode == "final" else "0"
    env["WDS_LLAMA_DIRECTSTORAGE_VERIFY"] = "1"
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
    return {"mode": mode, "ready_seconds": ready, "outputs": outputs,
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
    opt = parser.parse_args()
    engine, model = opt.engine.resolve(strict=True), opt.model.resolve(strict=True)
    folder = Path(tempfile.mkdtemp(prefix="wds-dstorage-"))
    if opt.minimum_staged_mib < 1:
        parser.error("--minimum-staged-mib must be positive")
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
