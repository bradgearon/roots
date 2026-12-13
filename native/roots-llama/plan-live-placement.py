#!/usr/bin/env python3
"""Read-only placement estimates from roots-llama's observed weight trace."""
import argparse
import csv
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

FIELDS = ("kind model round phase decode node op weight type buffer host bytes "
          "nodes host_weight_bytes device_weight_bytes").split()
MIB = 1 << 20


def integer(value, field, minimum=0):
    try:
        n = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {field}: {value!r}") from exc
    if n < minimum:
        raise ValueError(f"invalid {field}: {n}")
    return n


def read_trace(stream):
    reader = csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
    if reader.fieldnames != FIELDS:
        raise ValueError("unexpected live-weight-trace header")
    catalog = {}
    decodes = []
    pending = Counter()
    current = None
    completed = set()
    node = 0
    for row in reader:
        if None in row or any(v is None for v in row.values()):
            raise ValueError(f"malformed TSV row {reader.line_num}")
        model = row["model"]
        round_no = integer(row["round"], "round", 1)
        index = integer(row["decode"], "decode", 1)
        phase = row["phase"]
        if not model or phase not in ("prefill", "decode"):
            raise ValueError("invalid model or phase")
        identity = (model, round_no, phase, index)
        if current is None:
            current = identity
        if current != identity or identity in completed:
            raise ValueError("noncontiguous or repeated decode record")
        if row["kind"] == "weight":
            n = integer(row["node"], "node", 1)
            if n < node:
                raise ValueError("weight node order regressed")
            node = n
            size = integer(row["bytes"], "bytes", 1)
            if row["host"] not in ("0", "1") or not row["buffer"] or not row["type"]:
                raise ValueError("invalid weight metadata")
            # Names are not guaranteed allocation identities. Keep repeated
            # identical descriptions together and exclude them from pinning.
            key = (model, row["weight"], row["type"], row["buffer"],
                   row["host"] == "1", size)
            pending[key] += 1
            info = catalog.setdefault(key, {"max_instances": 0, "calls": 0,
                                            "observed_bytes": 0, "first_node": n})
            info["first_node"] = min(info["first_node"], n)
        elif row["kind"] == "decode":
            host = sum(k[5]*v for k, v in pending.items() if k[4])
            device = sum(k[5]*v for k, v in pending.items() if not k[4])
            nodes = integer(row["nodes"], "nodes", 1)
            if nodes < node or host != integer(row["host_weight_bytes"], "host bytes") or device != integer(row["device_weight_bytes"], "device bytes"):
                raise ValueError("decode summary does not match weight rows")
            for key, count in pending.items():
                info = catalog[key]
                info["max_instances"] = max(info["max_instances"], count)
                info["calls"] += 1
                info["observed_bytes"] += key[5]*count
            decodes.append({"model": model, "round": round_no, "phase": phase,
                            "decode": index, "nodes": nodes, "host_bytes": host,
                            "device_bytes": device, "weights": pending})
            completed.add(identity)
            pending = Counter()
            current = None
            node = 0
        else:
            raise ValueError("unknown trace row kind")
    if current is not None or not decodes or not catalog:
        raise ValueError("empty or incomplete trace")
    if not any(d["device_bytes"] for d in decodes):
        raise ValueError("no non-host weight dependencies observed; check trace coverage")
    return catalog, decodes


def report(catalog, decodes, budgets, gbps):
    # Only consider weights already observed in non-host buffers.
    # Host placement (e.g. embeddings) is not evidence of GPU eligibility.
    device = {k: v for k, v in catalog.items() if not k[4]}
    candidates = {k: v for k, v in device.items()
                  if k[1] and v["max_instances"] == 1}
    ranked = sorted(candidates, key=lambda k: (-candidates[k]["calls"], -k[5], k))
    total = sum(d["device_bytes"] for d in decodes)
    unique = sum(k[5]*v["max_instances"] for k, v in device.items())
    models = {}
    for model in sorted({d["model"] for d in decodes}):
        ds = [d for d in decodes if d["model"] == model]
        models[model] = {
            "decode_calls": len(ds),
            "prefill_calls": sum(d["phase"] == "prefill" for d in ds),
            "observed_device_catalog_bytes": sum(k[5]*v["max_instances"] for k,v in device.items() if k[0] == model),
            "observed_host_catalog_bytes": sum(k[5]*v["max_instances"] for k,v in catalog.items() if k[0] == model and k[4]),
            "min_device_bytes_per_decode": min(d["device_bytes"] for d in ds),
            "max_device_bytes_per_decode": max(d["device_bytes"] for d in ds),
            "empty_weight_calls": sum(not d["weights"] for d in ds),
        }
    plans = []
    for budget in sorted(set(budgets)):
        pinned = set()
        used = 0
        # Greedy frequency-per-byte policy: saved bytes / cost bytes
        # equals observed call count for unambiguous descriptors.
        for key in ranked:
            if key[5] <= budget - used:
                pinned.add(key)
                used += key[5]
        remaining = total - sum(candidates[k]["observed_bytes"] for k in pinned)
        peak = max(sum(k[5]*count for k,count in d["weights"].items()
                       if not k[4] and k not in pinned) for d in decodes)
        largest = max((k[5] for k in device if k not in pinned), default=0)
        plans.append({
            "weight_budget_bytes": budget, "pinned_bytes": used,
            "pinned_descriptors": len(pinned), "stream_bytes_estimate": remaining,
            "stream_reduction_pct": 100*(1-remaining/total),
            "copy_only_ms_estimate": remaining/(gbps*1e6),
            "initial_pin_copy_ms_estimate": used/(gbps*1e6),
            "peak_unpinned_bytes_per_call": peak,
            "largest_unpinned_tensor_bytes": largest,
            "pinned": [{"model": k[0], "name": k[1], "type": k[2], "buffer": k[3],
                        "bytes": k[5], "calls": candidates[k]["calls"]}
                       for k in sorted(pinned)],
        })
    return {"schema": "roots-observed-placement-v1", "copy_gbps_assumption": gbps,
            "models": models, "decode_calls": len(decodes),
            "observed_device_catalog_bytes": unique,
            "forced_stream_bytes_estimate": total,
            "ambiguous_device_descriptors": len(device)-len(candidates),
            "plans": plans,
            "limitations": [
                "Offline estimate, not measured traffic or live placement.",
                "Observed first uses only; missing temporary copies and aliases possible.",
                "One transfer per unpinned observed instance per call assumed; no lifetime or overlap guarantee.",
                "Budget is for permanent observed weights only; reserve KV, scratch, driver and streaming slots separately.",
                "Non-host buffer is treated as device in this single-GPU trace; host weights are never promoted by this planner.",
                "Names are not allocation handles; pin list is advisory and must be resolved and checked by a future backend."
            ]}


def self_test():
    def row(*values):
        return "\t".join(str(x) for x in values) + "\n"
    trace = row(*FIELDS)
    for model, index, names in [("a",1,[("x",8),("y",4)]),
                                 ("b",1,[("x",8)]),
                                 ("a",2,[("x",8),("y",4)])]:
        for node, (name, size) in enumerate(names, 1):
            trace += row("weight",model,1,"decode",index,node,"MUL_MAT",name,
                         "q6_K","CUDA0",0,size,"","","")
        trace += row("decode",model,1,"decode",index,"","","","","","","",
                     len(names),0,sum(s for _,s in names))
    catalog, calls = read_trace(io.StringIO(trace))
    out = report(catalog,calls,[0,8,20],25.0)
    assert out["forced_stream_bytes_estimate"] == 32
    assert [p["stream_bytes_estimate"] for p in out["plans"]] == [32,16,0]
    assert out["plans"][1]["pinned"][0]["model"] == "a"
    try:
        read_trace(io.StringIO(trace[:-5]))
    except ValueError:
        pass
    else:
        raise AssertionError("truncated trace accepted")
    print("placement self-test validated=yes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, nargs="?")
    parser.add_argument("--budget-mib", nargs="+", type=int,
                        default=[1024,2048,4096,6144,8192,12288])
    parser.add_argument("--copy-gbps", type=float, default=25.43)
    parser.add_argument("--output", type=Path, help="new JSON report (never overwrite)")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        if args.trace is None:
            return
    if args.trace is None:
        parser.error("trace required")
    if any(x < 0 for x in args.budget_mib) or not math.isfinite(args.copy_gbps) or args.copy_gbps <= 0:
        parser.error("nonnegative budgets and finite positive copy bandwidth required")
    with args.trace.open(encoding="utf-8-sig", newline="") as stream:
        catalog, calls = read_trace(stream)
    result = report(catalog,calls,[x*MIB for x in args.budget_mib],args.copy_gbps)
    for model, info in result["models"].items():
        print("live_catalog model={} calls={} device_mib={:.3f} host_mib={:.3f} empty_calls={}".format(
            model,info["decode_calls"],info["observed_device_catalog_bytes"]/MIB,
            info["observed_host_catalog_bytes"]/MIB,info["empty_weight_calls"]))
    print("live_placement calls={} observed_device_mib={:.3f} forced_stream_mib={:.3f} ambiguous={}".format(
        result["decode_calls"],result["observed_device_catalog_bytes"]/MIB,
        result["forced_stream_bytes_estimate"]/MIB,result["ambiguous_device_descriptors"]))
    for plan in result["plans"]:
        print("placement budget_mib={:.0f} pinned_mib={:.3f} stream_mib={:.3f} reduction_pct={:.2f} copy_only_ms={:.3f} largest_unpinned_mib={:.3f}".format(
            plan["weight_budget_bytes"]/MIB,plan["pinned_bytes"]/MIB,
            plan["stream_bytes_estimate"]/MIB,plan["stream_reduction_pct"],
            plan["copy_only_ms_estimate"],plan["largest_unpinned_tensor_bytes"]/MIB))
    if args.output:
        with args.output.open("x",encoding="utf-8") as stream:
            json.dump(result,stream,indent=2)
            stream.write("\n")
    print("live placement estimate validated=yes (offline only)")


if __name__ == "__main__":
    main()
