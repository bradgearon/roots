"""Fail-closed two-turn regression on the retained RAX API, including elastic KV."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "native/memory-fabric"))
from rax_http_backend import RaxDecoder

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--host", type=Path, default=ROOT / "build/rax-live/Release/roots-rax-host.exe")
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--tokens", type=int, default=512)
    p.add_argument("--log", type=Path, default=ROOT / "build/rax-live-chat.log")
    p.add_argument("--min-tps", type=float, default=0)
    p.add_argument("--max-next-first-ms", type=float, default=3000)
    a = p.parse_args()
    a.log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, ROOTS_RAX_KV_VMM="1", ROOTS_RAX_PROMPT_MEMO_MIB="0")
    args = SimpleNamespace(exe=a.host, gguf=a.model, gpu_layers=30, context=a.context,
                           threads=20, threads_batch=24, selection="gpu@auto+elastic+workers")
    history, results = [], []
    with a.log.open("w", encoding="utf-8") as log:
        decoder = RaxDecoder(args, env=env, diagnostic_stream=log)
        try:
            assert decoder.status_data.get("model_route") == "paged_routed", decoder.status_data
            assert decoder.status_data.get("persistent_cache") == "yes", decoder.status_data
            for prompt in ("Write a C# class that collects a series of times.",
                           "Write a calendar class that uses the preceding class."):
                history.append(dict(role="user", content=prompt))
                first = []
                start = time.monotonic()
                def token(chunk):
                    if not first:
                        first.append((time.monotonic()-start)*1000)
                result = decoder.complete(dict(messages=history, prompt_mode="chat",
                                               n_predict=a.tokens, temperature=0), on_token=token)
                history.append(dict(role="assistant", content=result["content"]))
                telemetry = dict(result["telemetry"], first_token_ms=first[0] if first else None,
                                 tokens_evaluated=result["tokens_evaluated"])
                results.append(telemetry)
                print(json.dumps(telemetry), flush=True)
            # A live continuation legitimately has new activations and may
            # not hit the exact operation cache. Replaying an independent
            # identical request must hit without exiting or restoring disk.
            request = dict(prompt="Write a C++ class with an integer counter.", prompt_mode="chat",
                           n_predict=min(64, a.tokens), temperature=0)
            cold = decoder.complete(request)
            warm = decoder.complete(request)
            assert cold["tokens"] == warm["tokens"], "operation memo replay changed tokens"
            metrics = warm["telemetry"]
            assert metrics.get("operation_memo_lookups", 0) > 0, "operation memo not active"
            assert metrics.get("operation_memo_hits", 0) > 0, "no live operation memo replay hits"
            print(json.dumps(dict(operation_memo_replay=metrics, same_process=True, token_parity=True)), flush=True)
        finally:
            decoder.close()
    log_text = a.log.read_text(encoding="utf-8", errors="replace")
    reuse = results[1].get("live_chat_reused", 0)
    assert reuse > 0, "second turn replayed conversation; inspect " + str(a.log)
    assert "rax_expert_profile_warm=yes phase=post_request" in log_text, "live profile not applied"
    assert results[1]["first_token_ms"] is not None and results[1]["first_token_ms"] <= a.max_next_first_ms, results[1]
    assert results[1]["tokens_per_second"] >= a.min_tps, results[1]
    print("rax_live_chat_qualified=yes same_process=yes kv_reused=" + str(reuse), flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
