#!/usr/bin/env python3
"""Summarize actual host spans. GPU time requires a CUDA profiler."""
import argparse
import csv
import math
from collections import defaultdict

def percentile(values, p):
    return sorted(values)[max(0, math.ceil(len(values)*p)-1)]

def analyze(path, phase_filter=None):
    starts, spans, unmatched = {}, [], []
    with open(path, encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            try:
                ident, t, thread = int(row["span"]), int(row["t_ns"]), row["thread"]
                if row["edge"] == "begin":
                    starts[ident] = (t, thread, row["phase"], row["stage"], row["position"])
                elif row["edge"] == "end":
                    begin = starts.pop(ident, None)
                    if begin is None:
                        unmatched.append(ident)
                    elif t >= begin[0]:
                        spans.append((*begin, t))
            except (ValueError, KeyError, TypeError):
                print("Skipped incomplete trace row:", row)
    # Nested host spans are inclusive; compute same-thread exclusive time
    # by subtracting the union of direct child intervals.
    grouped = defaultdict(list)
    for start, thread, phase, stage, pos, end in spans:
        grouped[thread].append([start, end, phase, stage, pos, 0])
    totals, slow = defaultdict(list), []
    for thread, items in grouped.items():
        items.sort(key=lambda v: (v[0], -v[1]))
        stack = []
        for item in items:
            start, end, phase, stage, pos, child = item
            while stack and start >= stack[-1][1]:
                stack.pop()
            if stack and end <= stack[-1][1]:
                stack[-1][5] += end-start
            stack.append(item)
        for start, end, phase, stage, pos, child in items:
            if phase_filter and phase != phase_filter:
                continue
            inclusive = (end-start)/1e6
            exclusive = max(0, end-start-child)/1e6
            totals[(phase, stage)].append((inclusive, exclusive))
            slow.append((inclusive, start/1e6, phase, pos, stage, thread))
    print("CPU host spans, not GPU kernel durations")
    print("phase | stage | count | incl_ms | excl_ms | mean_ms | p50_ms | p95_ms | max_ms")
    for (phase, stage), values in sorted(totals.items(), key=lambda kv: -sum(x[1] for x in kv[1])):
        incl = [x[0] for x in values]
        print(f"{phase} | {stage} | {len(incl)} | {sum(incl):.3f} | {sum(x[1] for x in values):.3f} | {sum(incl)/len(incl):.3f} | {percentile(incl,.50):.3f} | {percentile(incl,.95):.3f} | {max(incl):.3f}")
    print("\nSlowest individual spans (inclusive):")
    for duration, start, phase, pos, stage, thread in sorted(slow, reverse=True)[:25]:
        print(f"{duration:10.3f} ms at {start:10.3f} ms | {phase} pos={pos} | {stage} | thread={thread}")
    print(f"\nUnclosed spans: {len(starts)}; unmatched ends: {len(unmatched)}")
    for ident, info in list(starts.items())[:20]:
        print("unclosed", ident, info)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace")
    parser.add_argument("--phase", choices=["decode", "prefill", "prefill_batch", "sample", "startup_or_boundary"])
    args = parser.parse_args()
    analyze(args.trace, args.phase)
