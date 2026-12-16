"""Independent native stock/recursive/mesh KV smoke across actual model types."""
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


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def emit(**data):
    print(json.dumps(data, sort_keys=True), flush=True)


def run_model(a, model, policy, ordinal):
    # Child-only settings; no persistent files are deleted or modified.
    env = dict(os.environ, ROOTS_RAX_ATTENTION=policy, ROOTS_RAX_KV_VMM="1",
               ROOTS_RAX_PROMPT_MEMO_MIB="0", ROOTS_RAX_OPERATION_MEMO_MIB="0",
               ROOTS_RAX_PARTIAL_MEMO_MIB="0", ROOTS_RAX_PERSIST_DIR="0",
               ROOTS_RAX_FIXED_PROFILE="stock")
    env.pop("ROOTS_RAX_PERSIST_ARCHIVE", None)
    args = SimpleNamespace(exe=a.host, gguf=model, gpu_layers=a.gpu_layers,
                           context=a.context, threads=a.threads,
                           threads_batch=a.threads, selection=a.selection)
    log_path = a.log_dir / (str(ordinal) + "-" + model.stem + "-" + policy + ".log")
    emit(model=str(model), policy=policy, phase="loading", log=str(log_path))
    with log_path.open("w", encoding="utf-8") as log:
        start = time.monotonic()
        decoder = RaxDecoder(args, env=env, diagnostic_stream=log,
                             startup_progress=lambda line: print(line, flush=True))
        try:
            status = decoder.status_data
            route = status.get("model_route")
            require(route in ("dense", "routed_resident", "paged_routed"), "unsupported model route")
            require(status.get("rax_attention_policy") == policy, "wrong attention policy")
            require(status.get("kv_owner") == "rax_vmm", "elastic KV owner missing")
            require(status.get("live_chat_kv") == "yes", "live KV capability missing")
            require(status.get("prompt_memo_enabled") == "no", "host snapshots not isolated")
            require(not int(status.get("operation_memo_bytes", 0)) and
                    not int(status.get("dense_memo_bytes", 0)), "projection memo not isolated")
            emit(model=str(model), policy=policy, phase="ready",
                 startup_s=time.monotonic()-start, route=route,
                 kv_reserved_bytes=int(status["kv_reserved_bytes"]),
                 kv_committed_bytes=int(status["kv_committed_bytes"]),
                 projection_admission=status.get("rax_admission_reason", "paged_routed"))
            history, results = [], []
            for prompt in (a.prompt, "Summarize the previous answer in three concise sentences."):
                history.append(dict(role="user", content=prompt))
                first = []
                begin = time.monotonic()
                def token(chunk):
                    if chunk and not first:
                        first.append((time.monotonic()-begin)*1000)
                result = decoder.complete(dict(messages=history, prompt_mode="chat",
                                               n_predict=a.tokens, temperature=0), on_token=token)
                t = result["telemetry"]
                require(t.get("rax_attention_policy") == policy, "attention telemetry missing")
                require(t.get("kv_owner") == "rax_vmm", "lost elastic KV during completion")
                require(not t.get("prompt_memo_enabled"), "unexpected prompt snapshot")
                require(t.get("kv_prepared_cells", 0) >= result["tokens_evaluated"],
                        "KV backing watermark below prompt")
                require(result["tokens"], "empty response cannot qualify attention")
                history.append(dict(role="assistant", content=result["content"]))
                results.append(result)
                emit(model=str(model), policy=policy, phase="turn", turn=len(results),
                     first_token_ms=first[0] if first else None, telemetry=t)
            require(results[1]["telemetry"].get("live_chat_reused", 0) > 0,
                    "second turn did not reuse resident KV")
            def count(key):
                return sum(x["telemetry"].get(key, 0) for x in results)
            nodes = count("rax_attention_host_submissions")
            pages = count("rax_attention_submitted_pages")
            mesh_nodes = count("rax_kv_mesh_nodes")
            if policy == "stock":
                require(nodes == pages == mesh_nodes == 0, "stock submitted RAX attention")
            else:
                require(nodes > 0 and pages >= nodes,
                        "no RAX attention host dispatch during requests (selection is not execution)")
                if policy == "mesh":
                    require(mesh_nodes > 0 and count("rax_kv_mesh_segments") > 0,
                            "mesh route never submitted")
            return route, results
        finally:
            decoder.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, action="append", required=True)
    p.add_argument("--host", type=Path, default=ROOT / "build/rax-live/Release/roots-rax-host.exe")
    p.add_argument("--attention", choices=("recursive", "mesh"), default="recursive")
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--gpu-layers", type=int, default=30)
    p.add_argument("--threads", type=int, default=20)
    p.add_argument("--selection", default="gpu@auto+elastic+workers")
    p.add_argument("--log-dir", type=Path, default=ROOT / "build/rax-kv-cross-model")
    p.add_argument("--prompt", default="Explain how trees transport water and nutrients from roots to leaves.")
    p.add_argument("--min-relative-tps", type=float, default=0,
                   help="Optional candidate/stock decode throughput floor")
    a = p.parse_args()
    require(1 <= a.tokens < a.context, "invalid token/context budget")
    require(a.min_relative_tps >= 0, "invalid throughput floor")
    a.log_dir.mkdir(parents=True, exist_ok=True)
    failures = 0
    for i, model in enumerate(a.model, 1):
        try:
            route, stock = run_model(a, model, "stock", i)
            actual, candidate = run_model(a, model, a.attention, i)
            require(route == actual, "model route changed")
            same = [s["tokens"] == c["tokens"] for s, c in zip(stock, candidate)]
            ratios = [c["telemetry"]["tokens_per_second"]/s["telemetry"]["tokens_per_second"]
                      if s["telemetry"]["tokens_per_second"] > 0 else 0
                      for s, c in zip(stock, candidate)]
            emit(model=str(model), route=route, same_tokens=same, relative_tps=ratios,
                 phase="comparison", full_logit_parity="not_tested",
                 projection_memo="isolated_off")
            require(all(same), "greedy token parity failed; keep candidate experimental")
            require(min(ratios) >= a.min_relative_tps, "attention throughput below requested floor")
            emit(model=str(model), route=route, cross_model_kv_smoke="pass")
        except Exception as e:
            failures += 1
            emit(model=str(model), cross_model_kv_smoke="fail", reason=str(e))
    return int(failures != 0)


if __name__ == "__main__":
    sys.exit(main())
