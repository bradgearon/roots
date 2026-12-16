#!/usr/bin/env python3
"""Actual GGUF benchmark of Roots CUDA attention + RAX native projection memo.

Only orchestration is Python; inference stays in the native roots-rax-host.
The same greedy model, prompts, context, placement request and token horizon
are used for each phase. Every child is retired before the next child loads.
Archives are isolated from user caches. Trace runs are never timed for ranking.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "native/memory-fabric"))
from rax_http_backend import RaxDecoder

# attention, TMA, MMA, residency proof, projection policy, exact memo
ROUTES = {
    "stock": ("stock", "0", "0", "0", "stock", False),
    "recursive": ("recursive", "0", "0", "0", "stock", False),
    "mesh": ("mesh", "0", "0", "0", "stock", False),
    "tma-guarded": ("mesh", "1", "0", "0", "stock", False),
    "tma-resident": ("mesh", "1", "0", "1", "stock", False),
    "tma-auto": ("mesh", "1", "auto", "1", "stock", False),
    "rax-no-memo": ("mesh", "1", "auto", "1", "auto", False),
    "rax-exact": ("mesh", "1", "auto", "1", "auto", True),
}
DEFAULT_PHASES = tuple(ROUTES)
TRACE_FIELDS = ("rax_kv_tma_bulk_tiles_total", "rax_kv_tma_guarded_tiles_total",
                "rax_kv_tma_mma_tiles_total", "rax_kv_tma_masked_rows_total",
                "rax_kv_tma_masked_bulk_tiles_total")


def emit(tag, payload):
    print(tag + "=" + json.dumps(payload, sort_keys=True, ensure_ascii=True), flush=True)


def sig(row):
    return (row["tokens"], row["stop"])


def signature_hash(row):
    return hashlib.sha256(json.dumps(sig(row), separators=(",", ":")).encode()).hexdigest()


def first_difference(expected, row):
    a, b = expected["tokens"], row["tokens"]
    if sig(expected) == sig(row):
        return None
    i = next((i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1]), min(len(a), len(b)))
    return {"index": i, "stock_token": a[i] if i < len(a) else None,
            "actual_token": b[i] if i < len(b) else None,
            "stock_stop": expected["stop"], "actual_stop": row["stop"]}


def env_for(a, route, archive, trace=False):
    att, tma, mma, residence, profile, memo = ROUTES[route]
    env = dict(os.environ)
    # Avoid inheriting an incompatible persisted archive, intervention,
    # stock cache, graph disable or experimental route from the user's shell.
    for name in tuple(env):
        if name.startswith("ROOTS_RAX_") or name in ("GGML_CUDA_DISABLE_GRAPHS", "GGML_CUDA_DISABLE_FUSION"):
            env.pop(name, None)
    env.update(
        ROOTS_RAX_PERSIST_DIR=str(archive),
        ROOTS_RAX_KV_VMM="1",
        ROOTS_RAX_ATTENTION=att,
        ROOTS_RAX_MESH_TMA=tma,
        ROOTS_RAX_MESH_TMA_MMA=mma,
        ROOTS_RAX_MESH_RESIDENCY=residence,
        ROOTS_RAX_MESH_TRACE="1" if trace else "0",
        ROOTS_RAX_FIXED_PROFILE=profile,
        ROOTS_RAX_STOCK_MEMO="0",
        ROOTS_RAX_OPERATION_MEMO_MIB=str(a.memo_mib if memo else 0),
        ROOTS_RAX_DENSE_MEMO_POLICY="exact" if memo else "performance",
        ROOTS_RAX_DENSE_MEMO_STORAGE="gpu",
        ROOTS_RAX_DENSE_MEMO_GROWTH="elastic" if memo else "fixed",
        ROOTS_RAX_SPARSE_CACHE_MIB="0",
        ROOTS_RAX_PROMPT_MEMO_MIB="0",
        ROOTS_RAX_REQUALIFY="1",
        ROOTS_RAX_FIXED_VERIFY_PROMPT=a.prompt,
        ROOTS_RAX_FIXED_VERIFY_MODE=a.prompt_mode,
        ROOTS_RAX_FIXED_VERIFY_TOKENS=str(max(4, min(24, a.tokens))),
        ROOTS_RAX_DENSE_PREFILL_WIDTH=str(a.prefill_width),
    )
    return env


def placement(status):
    return {k: status.get(k) for k in ("model_route", "gpu_layers", "cpu_layers",
                                       "context_capacity", "dense_prefill_width",
                                       "dense_decode_threads", "elastic_pool",
                                       "kv_owner")}


def complete(decoder, a, prompt):
    body = dict(prompt=prompt, prompt_mode=a.prompt_mode, temperature=0, n_predict=a.tokens)
    start = time.monotonic()
    row = decoder.complete(body)
    wall_ms = (time.monotonic() - start) * 1000
    return row, wall_ms


def phase(a, name, route, archive, prompts, baseline, trace=False):
    start = time.monotonic()
    samples, issues, rows = [], [], {}
    emit("rax_model_bench_phase_begin", dict(phase=name, route=route, trace=trace))
    decoder = RaxDecoder(a, env=env_for(a, route, archive, trace), diagnostic_stream=sys.stderr)
    try:
        status = dict(decoder.status_data)
        startup_ms = (time.monotonic() - start) * 1000
        if status.get("model_route") not in ("dense", "routed_resident"):
            raise RuntimeError("fixed-resident dense/routed-resident model required for this benchmark")
        if status.get("kv_owner") != "rax_vmm":
            raise RuntimeError("actual elastic KV owner not admitted")
        if ROUTES[route][4] == "stock" and status.get("rax_admitted") != "no":
            raise RuntimeError("stock projection control was not honored")
        if ROUTES[route][4] == "auto" and status.get("rax_admitted") != "yes":
            issues.append("RAX projections not admitted: " + str(status.get("rax_admission_reason")))
        if ROUTES[route][1] == "1" and status.get("rax_kv_tma_requested") != "yes":
            issues.append("TMA requested policy not reported; rebuild native host")
        if ROUTES[route][5] and (status.get("dense_memo_enabled") != "yes" or
                                 status.get("dense_memo_storage") != "gpu" or
                                 status.get("dense_memo_persistent") != "yes"):
            issues.append("persistent GPU projection memo not admitted")
        restored = max(int(status.get("dense_memo_restored_records", 0)),
                       int(status.get("dense_memo_records_restored", 0)))
        if name == "rax-exact-restart" and restored <= 0:
            issues.append("fresh process restored zero projection records")
        emit("rax_model_bench_ready", dict(phase=name, startup_ms=startup_ms, status=status))
        for label, prompt in prompts.items():
            repeat = 2 if trace else a.repeat
            for i in range(repeat):
                row, wall_ms = complete(decoder, a, prompt)
                t = row["telemetry"]
                if not row["tokens"] or t["decoded_tokens"] <= 0:
                    issues.append(label + ": no measurable decode work")
                if label not in rows:
                    rows[label] = row
                reference = baseline.get(label, rows[label])
                diff = first_difference(reference, row)
                record = dict(phase=name, prompt=label, sample=i,
                              sample_kind="first_request" if i == 0 else "repeat",
                              prompt_tokens=row["tokens_evaluated"], generated=row["tokens_predicted"],
                              token_hash=signature_hash(row), parity=diff is None, difference=diff,
                              wall_ms=wall_ms, placement=placement(decoder.status_data),
                              telemetry=t)
                samples.append(record)
                emit("rax_model_bench_sample", record)
        final_status = decoder.refresh()
        start_place, end_place = placement(status), placement(final_status)
        if start_place != end_place or any(s["placement"] != start_place for s in samples):
            issues.append("GPU placement or prefill width changed during phase")
        if any(not s["parity"] for s in samples):
            issues.append("greedy output diverges from stock or repeat")
        mesh_submissions = sum(s["telemetry"].get("rax_kv_mesh_nodes", 0) for s in samples)
        # A graph may already have been captured during startup. In the
        # trace process, only an increase during measured requests proves
        # execution; host-submission counters alone cannot establish this.
        if trace:
            first, last = samples[0]["telemetry"], samples[-1]["telemetry"]
            trace_delta = {k: last.get(k, 0) - first.get(k, 0) for k in TRACE_FIELDS}
            if any(v < 0 for v in trace_delta.values()):
                issues.append("trace counters reset across requests")
            if trace_delta["rax_kv_tma_bulk_tiles_total"] <= 0:
                issues.append("no actual hardware TMA tiles observed during replay")
            emit("rax_model_bench_trace", dict(phase=name, actual_replay_delta=trace_delta))
        else:
            trace_delta = None
        if ROUTES[route][5]:
            lookups = sum(s["telemetry"].get("dense_memo_lookups", 0) for s in samples)
            hits = sum(s["telemetry"].get("dense_memo_hits", 0) for s in samples)
            warm_hits = sum(s["telemetry"].get("dense_memo_hits", 0) for s in samples if s["sample"] > 0)
            warm_lookups = sum(s["telemetry"].get("dense_memo_lookups", 0) for s in samples if s["sample"] > 0)
            warm_hit_rate = warm_hits / warm_lookups if warm_lookups else 0.0
            emit("rax_model_bench_memo_coverage", dict(phase=name, lookups=lookups, hits=hits,
                 warm_lookups=warm_lookups, warm_hits=warm_hits, warm_hit_rate=warm_hit_rate,
                 restored=restored, records_per_tensor=status.get("dense_memo_records_per_tensor")))
            if not lookups or not hits or not warm_hits:
                issues.append("no verified live projection memo reuse")
            elif warm_hit_rate < 0.5:
                issues.append("warm operation coverage below 50%; not a high-reuse benchmark")
        else:
            lookups = hits = warm_hits = 0
        result = dict(phase=name, route=route, trace=trace, startup_ms=startup_ms, status=status,
                      final_status=final_status, placement=start_place, issues=sorted(set(issues)),
                      mesh_host_submissions=mesh_submissions,
                      restored_projection_records=restored, projection_lookups=lookups,
                      projection_hits=hits, warm_projection_hits=warm_hits,
                      trace_delta=trace_delta, samples=samples)
        emit("rax_model_bench_phase_end", {k: v for k, v in result.items() if k not in ("samples", "status", "final_status")})
        return result, rows
    finally:
        decoder.close()


def summary(result, label):
    rows = [s for s in result["samples"] if s["prompt"] == label]
    if not rows:
        return None
    def median(field, data=rows):
        return statistics.median(s["telemetry"][field] for s in data)
    warm = [s for s in rows if s["sample"] > 0] or rows
    return dict(first_tps=rows[0]["telemetry"]["tokens_per_second"],
                median_tps=median("tokens_per_second", warm),
                median_prefill_ms=median("prefill_ms", warm),
                median_decode_ms=median("decode_ms", warm),
                median_wall_ms=statistics.median(s["wall_ms"] for s in warm),
                prompt_tokens=rows[0]["prompt_tokens"], generated=rows[0]["generated"],
                token_parity=all(s["parity"] for s in rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--host", type=Path, required=True)
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--gpu-layers", type=int, default=30)
    p.add_argument("--threads", type=int, default=20)
    p.add_argument("--threads-batch", type=int, default=24)
    p.add_argument("--prefill-width", type=int, default=32)
    p.add_argument("--memo-mib", type=int, default=256, help="Initial dense memo allocation in MiB; exact route grows with demand and physical headroom")
    p.add_argument("--selection", default="gpu@auto+elastic+workers")
    p.add_argument("--prompt-mode", choices=("raw", "chat", "formatted"), default="chat")
    p.add_argument("--prompt", default="Explain how a mechanical clock works, step by step, in a detailed technical explanation.")
    p.add_argument("--long-prompt-file", type=Path)
    p.add_argument("--long-repeat", type=int, help="Number of deterministic document paragraphs; default scales with context")
    p.add_argument("--short-only", action="store_true")
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--phases", nargs="+", choices=DEFAULT_PHASES, default=list(DEFAULT_PHASES))
    p.add_argument("--skip-trace", action="store_true")
    p.add_argument("--skip-restart", action="store_true")
    archives = p.add_mutually_exclusive_group()
    archives.add_argument("--archive-root", type=Path, help="Keep isolated benchmark caches in a new subdirectory here")
    archives.add_argument("--reuse-archive", type=Path, help="Explicitly reuse one existing isolated benchmark archive (same model and numerical route)")
    p.add_argument("--output", type=Path, default=Path("build/rax-kv-model-bench.json"))
    a = p.parse_args()
    if not (128 <= a.context <= 131072 and 4 <= a.tokens < a.context and
            1 <= a.repeat <= 20 and 1 <= a.gpu_layers <= 256 and
            1 <= a.threads <= 128 and 1 <= a.threads_batch <= 128 and
            1 <= a.prefill_width <= 128 and a.memo_mib >= 1):
        p.error("invalid benchmark bounds")
    a.gguf = a.model.resolve(strict=True)
    a.exe = a.host.resolve(strict=True)
    a.verbose = True
    phases = list(dict.fromkeys(["stock"] + a.phases))
    if "rax-exact" in phases and a.repeat < 2:
        p.error("rax-exact requires --repeat >= 2: a single cold request cannot measure same-session reuse")
    prompts = {"short": a.prompt}
    if not a.short_only:
        count = a.long_repeat if a.long_repeat is not None else min(160, max(1, (a.context-a.tokens-128)//64))
        if not 1 <= count <= 512:
            p.error("invalid long prompt paragraph count")
        notes = "\n".join(
            f"Record {i:04d}. The escapement releases one tooth per oscillation. "
            "The gear train transfers torque from the spring to the regulator. "
            "A jewelled bearing reduces friction; temperature and lubrication influence the rate."
            for i in range(count))
        long_prompt = a.long_prompt_file.read_text(encoding="utf-8") if a.long_prompt_file else (
            "Review the following mechanical clock maintenance notes.\n" + notes +
            "\nSummarize the operating principles, possible faults, and maintenance recommendations in detail.")
        if not long_prompt or len(long_prompt.encode("utf-8")) > 65536:
            p.error("long prompt exceeds native protocol extent")
        prompts["long"] = long_prompt
    # A different, real prompt tests transfer/generalization, not simply
    # replaying the exact same token sequence.
    if "rax-exact" in phases:
        prompts["novel"] = "Explain how a flywheel stores mechanical energy and how it differs from a pendulum."
    if a.reuse_archive:
        archive = a.reuse_archive.resolve(strict=True)
        if not archive.is_dir() or not archive.name.startswith("roots-kv-model-bench-"):
            p.error("--reuse-archive must point to a previous isolated roots-kv-model-bench directory")
    else:
        if a.archive_root:
            a.archive_root.mkdir(parents=True, exist_ok=True)
        archive = Path(tempfile.mkdtemp(prefix="roots-kv-model-bench-", dir=a.archive_root)).resolve()
    emit("rax_model_bench_archive", dict(path=str(archive), reused=bool(a.reuse_archive)))
    results, baseline = [], {}
    report = dict(model=str(a.gguf), model_bytes=a.gguf.stat().st_size, context=a.context,
                  tokens=a.tokens, requested_gpu_layers=a.gpu_layers, threads=a.threads,
                  threads_batch=a.threads_batch, memo_mib=a.memo_mib,
                  archive=str(archive), phases=results, comparisons=[],
                  live_attention_memo="not_bound", live_persistent_arc="not_bound")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        tmp = a.output.with_suffix(a.output.suffix + ".tmp")
        tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        tmp.replace(a.output)
    def execute(name, route, cache, trace=False):
        nonlocal baseline
        try:
            result, rows = phase(a, name, route, cache, prompts, baseline, trace)
            if route == "stock":
                baseline = rows
            results.append(result)
        except Exception as exc:
            results.append(dict(phase=name, route=route, trace=trace, issues=[str(exc)], samples=[]))
            emit("rax_model_bench_error", dict(phase=name, error=str(exc)))
        save()
    try:
        for route in phases:
            execute(route, route, archive / route)
            if route == "stock" and not baseline:
                raise RuntimeError("stock baseline failed; no valid model comparison")
            if route == "rax-exact" and not a.skip_restart:
                execute("rax-exact-restart", route, archive / route)
        if not a.skip_trace:
            for route in ("tma-guarded", "tma-resident", "tma-auto", "rax-no-memo", "rax-exact"):
                if route in phases:
                    # Keep trace out of the measured archive, except the exact
                    # combined route where we want the restored operation memo.
                    cache = archive / (route if route == "rax-exact" else route + "-trace")
                    execute(route + "-trace", route, cache, True)
        traces = {r["route"]: r for r in results if r.get("trace")}
        for result in results:
            if result.get("trace") or not result.get("samples"):
                continue
            route = result["route"]
            trace = traces.get(route)
            if ROUTES[route][1] == "1":
                result["hardware_trace_verified"] = bool(trace and not trace["issues"] and
                    (trace.get("trace_delta") or {}).get("rax_kv_tma_bulk_tiles_total", 0) > 0)
                if not result["hardware_trace_verified"]:
                    result["issues"].append("actual TMA hardware execution not independently verified")
            elif route == "mesh" and not result.get("mesh_host_submissions"):
                result["issues"].append("no observed mesh submission; captured replay not instrumented")
        stock = results[0]
        for label in prompts:
            control = summary(stock, label)
            if not control:
                continue
            for result in results:
                if result.get("trace"):
                    continue
                measured = summary(result, label)
                if not measured:
                    continue
                same = result.get("placement") == stock.get("placement")
                comparable = same and not stock["issues"] and not result["issues"] and measured["token_parity"]
                ratio = measured["median_tps"] / control["median_tps"] if comparable and control["median_tps"] > 0 else None
                comparison = dict(phase=result["phase"], prompt=label, same_placement=same,
                                  qualified=comparable, speedup_vs_stock=ratio, **measured)
                report["comparisons"].append(comparison)
                emit("rax_model_bench_comparison", comparison)
        # Don't silently rank a fallback, an altered placement or a token
        # mismatch as an optimization. Preserve all raw observations.
        report["qualified"] = bool(results) and all(not r["issues"] for r in results)
        emit("rax_model_bench_result", dict(qualified=report["qualified"], output=str(a.output),
                                            archive=str(archive), phases=len(results),
                                            live_attention_memo="not_bound", live_persistent_arc="not_bound"))
        return 0 if report["qualified"] else 2
    finally:
        save()
        if not a.archive_root and not a.reuse_archive:
            import shutil
            shutil.rmtree(archive, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
