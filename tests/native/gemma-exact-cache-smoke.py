"""Qualify b11960 exact numerical KV restore using an installed Gemma 4 GGUF.

Run on the actual device, optionally with --gpu. Two sequential server
processes avoid requiring VRAM for two copies of the model. The first
creates two native slot revisions and an uninterrupted reference answer.
The second restores both revisions and must reuse the restored prompt and
produce identical greedy token IDs. No Roots sparse paging is enabled.
This is a real engine test, not a test of the authenticated Axon transport.
"""
import argparse
import json
import os
import re
from pathlib import Path
import secrets
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

MAX_STATE = 384 * 1024 * 1024

def check(ok, message):
    if not ok:
        raise RuntimeError(message)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--port", type=int, default=18349)
    args = parser.parse_args()
    engine, model = args.engine.resolve(strict=True), args.model.resolve(strict=True)
    check(1024 <= args.port <= 65535, "Invalid test port")
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith("LLAMA_ARG_")
           and k not in ("ROOTS_QUEST_PAGES", "ROOTS_KV_PAGE_MODE", "ROOTS_KV_PAGE_DIR")}
    version = subprocess.run([str(engine), "--version"], env=env,
                             cwd=engine.parent, capture_output=True, text=True, timeout=20)
    output = version.stdout + "\n" + version.stderr
    modern = re.search(r"(?im)^[ \t]*version[ \t]*:[ \t]*[^\r\n(]+[ \t]+\([ \t]*build[ \t]+([0-9]+)[ \t]*,[ \t]*commit[ \t]+[^\r\n)]+\)[ \t]*\r?$", output)
    pinned = (modern.group(1) == "11960" if modern else bool(re.search(
        r"(?im)^[ \t]*(?:version[ \t]*:[ \t]*11960(?:[ \t]+\([0-9a-f]+\))?|(?:version[ \t]*:[ \t]*)?b11960(?:-[0-9a-f]+)?)[ \t]*\r?$", output)))
    check(version.returncode == 0 and pinned, "Use pinned llama.cpp b11960:\n" + output[:2048])
    secret = secrets.token_hex(32)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def call(route, body=None, timeout=180):
        req = urllib.request.Request(
            f"http://127.0.0.1:{args.port}/{route}",
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + secret})
        with opener.open(req, timeout=timeout) as response:
            return json.load(response)

    def complete(tokens, predict):
        result = call("completion", {"prompt": tokens, "id_slot": 0, "n_predict": predict,
                                    "cache_prompt": True, "temperature": 0, "seed": 731,
                                    "return_tokens": True, "stream": False})
        check(not result["truncated"] and result["tokens_evaluated"] == len(tokens),
              "Engine did not evaluate the exact prompt")
        return result

    def start(directory, log):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", args.port))
        command = [str(engine), "-m", str(model), "--host", "127.0.0.1",
                   "--port", str(args.port), "--ctx-size", "4096", "-np", "1",
                   "-ngl", "99" if args.gpu else "0", "--cache-type-k", "f16",
                   "--cache-type-v", "f16", "--flash-attn", "auto", "--cache-reuse", "0",
                   "--no-context-shift", "--cache-ram", "0", "--ctx-checkpoints", "1",
                   "--spec-type", "none", "--reasoning", "off", "--sleep-idle-seconds", "-1",
                   "--slots", "--slot-save-path", str(directory) + os.sep, "--api-key", secret,
                   "--jinja", "--no-webui"]
        with log.open("wb") as output:
            process = subprocess.Popen(command, cwd=engine.parent, env=env,
                                       stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                check(process.poll() is None, "Engine stopped before readiness")
                try:
                    if call("health", timeout=2).get("status") == "ok":
                        return process
                except (OSError, urllib.error.URLError, ValueError):
                    pass
                time.sleep(0.25)
            raise RuntimeError("Engine did not become ready")
        except BaseException:
            stop(process)
            raise

    def stop(process):
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)

    def save(directory, filename, count):
        result = call("slots/0?action=save", {"filename": filename})
        size = (directory / filename).stat().st_size
        check(result["n_saved"] == count and result["n_written"] == size
              and 0 < size <= MAX_STATE, "Native checkpoint token/size mismatch or state limit")
        check(not (directory / (filename + ".pages")).exists(), "Unexpected sparse pages")
        return size

    def restore(directory, filename, count):
        result = call("slots/0?action=restore", {"filename": filename})
        check(result["n_restored"] == count
              and result["n_read"] == (directory / filename).stat().st_size,
              "Native restore did not consume the complete saved sequence")

    with tempfile.TemporaryDirectory(prefix="roots-gemma-qualification-") as tmp:
        root = Path(tmp)
        owner_dir, worker_dir = root / "owner", root / "worker"
        owner_dir.mkdir()
        worker_dir.mkdir()
        owner_log, worker_log = root / "owner.log", root / "worker.log"
        try:
            owner = start(owner_dir, owner_log)
            try:
                # Long enough to exercise a window boundary on E4B, and a
                # deterministic instruction revision with the same prefix.
                text = "The blue bird visited the river and returned to its cedar tree. " * 120
                prefix = call("tokenize", {"content": text, "add_special": True})["tokens"]
                suffix = call("tokenize", {"content": " Name five distinct words from the story:",
                                           "add_special": False})["tokens"]
                revised = prefix + suffix
                check(512 < len(prefix) < len(revised) < 3500,
                      "Test must cross E4B's sliding window without exceeding the slot")
                complete(prefix, 0)
                first_bytes = save(owner_dir, "state-1.bin", len(prefix))
                complete(revised, 0)
                second_bytes = save(owner_dir, "state-2.bin", len(revised))
                baseline = complete(revised, 8)
                check(baseline["timings"]["predicted_n"] > 0 and baseline.get("tokens"),
                      "Missing baseline generated tokens")
                call("slots/0?action=erase", {})
                restore(owner_dir, "state-2.bin", len(revised))
                local = complete(revised, 8)
                check(local["tokens"] == baseline["tokens"], "Local restored output differs")
                check(local["timings"]["cache_n"] >= len(revised) - 1,
                      "Local restore did not reuse the prefix")
            finally:
                stop(owner)
            import shutil
            for name in ("state-1.bin", "state-2.bin"):
                shutil.copyfile(owner_dir / name, worker_dir / name)
            worker = start(worker_dir, worker_log)
            try:
                restore(worker_dir, "state-1.bin", len(prefix))
                restore(worker_dir, "state-2.bin", len(revised))
                answer = complete(revised, 8)
                check(answer["tokens"] == baseline["tokens"]
                      and answer["content"] == baseline["content"], "Restored continuation differs")
                cached = answer["timings"]["cache_n"]
                check(cached >= len(revised) - 1, "Restored prompt was recomputed rather than reused")
                print(f"PASS Gemma exact cache: revisions={first_bytes:,}/{second_bytes:,} bytes; "
                      f"reused={cached}/{len(revised)} tokens; GPU requested={args.gpu}")
            finally:
                stop(worker)
        except BaseException:
            for log in (owner_log, worker_log):
                if log.exists():
                    print(f"--- {log.name} ---")
                    print(log.read_text(errors="replace")[-12000:])
            raise

if __name__ == "__main__":
    main()
