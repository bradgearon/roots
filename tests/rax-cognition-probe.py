#!/usr/bin/env python3
"""Sequential queries through the EXISTING Roots RAX HTTP API; analyze its trace.
Candidates are observations, never executable programs or admitted shortcuts.
No third-party dependencies. Set ROOTS_RAX_COGNITION_TRACE on the server.
"""
import argparse
import collections
import itertools
import json
import math
import os
import pathlib
import statistics
import urllib.request

CASES = [
    ("larger", "train", "A=2, B=5. Which value is larger? Answer A or B only.", "B"),
    ("larger", "train", "A=9, B=3. Which value is larger? Answer A or B only.", "A"),
    ("smaller", "train", "A=2, B=5. Which value is smaller? Answer A or B only.", "A"),
    ("smaller", "train", "A=9, B=3. Which value is smaller? Answer A or B only.", "B"),
    ("larger", "heldout", "A=6, B=8. Which value is larger? Answer A or B only.", "B"),
    ("larger", "heldout", "A=7, B=1. Which value is larger? Answer A or B only.", "A"),
    ("smaller", "heldout", "A=6, B=8. Which value is smaller? Answer A or B only.", "A"),
    ("smaller", "heldout", "A=7, B=1. Which value is smaller? Answer A or B only.", "B"),
    ("control", "heldout", "A is a bird. B is a stone. Which can fly? Answer A or B only.", "A"),
    ("control", "heldout", "A is a rock. B is a cat. Which is alive? Answer A or B only.", "B"),
]

def query(url, prompt, count):
    body = json.dumps({"prompt": prompt, "prompt_mode": "chat",
                       "n_predict": count, "temperature": 0}).encode()
    headers = {"Content-Type": "application/json"}
    if os.getenv("ROOTS_RESIDENT_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["ROOTS_RESIDENT_API_KEY"]
    with urllib.request.urlopen(urllib.request.Request(url, body, headers), timeout=300) as response:
        return json.load(response)

def collect(args):
    rows = []
    trace = pathlib.Path(args.trace)
    partial = pathlib.Path(args.out)/"queries-partial.jsonl"
    partial.parent.mkdir(parents=True,exist_ok=True)
    partial.write_text("",encoding="utf-8")
    for cycle in range(args.cycles):
        for label, split, prompt, expected in CASES:
            start = trace.stat().st_size if trace.exists() else 0
            reply = query(args.api, prompt, args.tokens)
            if not trace.exists():
                raise RuntimeError("server did not emit a cognition trace; check its environment and build")
            with trace.open("rb") as f:
                f.seek(start)
                lines = f.read().splitlines()
            if not lines:
                raise RuntimeError("HTTP completion succeeded but no trace was appended. Restart the rebuilt server with ROOTS_RAX_COGNITION_TRACE set in its environment; the old runner did not instrument mapped MoE completions.")
            if len(lines) != 1:
                raise RuntimeError(f"expected one trace per successful query, got {len(lines)}; use an isolated server and no concurrent clients")
            record = json.loads(lines[0])
            if record.get("schema") != "roots.rax.cognition.v1":
                raise RuntimeError("unexpected trace schema")
            answer = reply.get("content", "")
            if not isinstance(answer, str):
                raise RuntimeError("completion API did not return text")
            row = {"label": label, "split": split, "expected": expected,
                   "prompt": prompt, "answer": answer, "cycle": cycle,
                   "correct": answer.strip().rstrip(".").strip() == expected,
                   "trace": record}
            rows.append(row)
            with partial.open("a",encoding="utf-8") as journal:
                journal.write(json.dumps(row)+"\n")
            print("rax_cognition_query", cycle, label, split,
                  "events="+str(len(record["events"])),
                  "native="+str(sum(bool(e["executable"]) for e in record["events"])),
                  "answer="+repr(answer), flush=True)
            if not record.get("admitted"):
                print("rax_cognition_admission=no reason="+record.get("admission_reason","unknown; see server startup log"),flush=True)
                return rows
    return rows

def valid(t):
    events=t.get("events", [])
    return (t.get("admitted") and not t.get("dropped") and not t.get("routing_failures") and
            t.get("submissions")==len(events) and bool(events) and
            all(not e.get("route_slots") or (e.get("routing_ready") and len(e.get("expert_ids",[]))==e["route_slots"] and all(0<=i<e["experts"] for i in e["expert_ids"])) for e in events) and
            all(e["order"]==i and 0<=e["position"]<t["steps"] for i,e in enumerate(events)) and
            all(a["position"]<=b["position"] for a,b in zip(events,events[1:])))

def site(e):
    # Binding is local to one model; ABI is generic. Never equate shapes with meanings.
    return (e["binding"], e["type"], e["rows"], e["cols"], e["route"])

def boundary(t):
    return [e for e in t["events"] if e["position"]==t["prompt_tokens"]-1]

def sampled(t):
    seen=collections.Counter()
    out={}
    for e in boundary(t):
        key=site(e)
        index=seen[key];seen[key]+=1
        if "x" in e and "y" in e:
            # For routed calls, align samples by expert ID, not by rank.
            # Retain duplicate occurrence indices, never equate different weights.
            if e.get("route_slots") and "expert_y" in e:
                counts=collections.Counter()
                for expert,y in zip(e["expert_ids"],e["expert_y"]):
                    occurrence=counts[expert];counts[expert]+=1
                    out[key+(index,expert,occurrence)]=e["x"]+y
            else:
                out[key+(index,)]=e["x"]+e["y"]
    return out

def cosine(a,b):
    if len(a)!=len(b) or not a:
        return 0.0
    aa=sum(x*x for x in a);bb=sum(x*x for x in b)
    return sum(x*y for x,y in zip(a,b))/math.sqrt(aa*bb) if aa and bb else 0.0

def analyze(rows, cache_dir=None):
    good=[r for r in rows if valid(r["trace"])]
    # Do not compare binding names or activations across model identities.
    models={r["trace"]["model"] for r in good}
    if len(models)>1:
        raise ValueError("analyze one model at a time; cross-model bindings need explicit adapters")
    schedules=collections.Counter()
    groups=collections.Counter()
    transitions=collections.Counter()
    edges=collections.Counter()
    step_schedules=collections.Counter()
    routed_schedules=collections.Counter()
    routed_patterns=collections.Counter()
    routed_by_label=collections.defaultdict(collections.Counter)
    route_transitions=collections.Counter()
    executables=collections.Counter()
    for r in good:
        t=r["trace"];ev=boundary(t)
        schedules[tuple(site(e) for e in ev)]+=1
        for a,b in zip(ev,ev[1:]):
            transitions[(site(a),site(b))]+=1
        # A slot is the ordinal of a GGML tensor object within this token,
        # not a pointer, address, global identity, or alias proof.
        by_input=collections.defaultdict(list)
        producer={}
        for e in ev:
            i=e.get("input_slot",0);o=e.get("output_slot",0)
            if i:
                by_input[(i,e["cols"])].append(site(e))
                if i in producer:
                    edges[(producer[i],site(e))]+=1
            if o:
                producer[o]=site(e)
        for members in by_input.values():
            if len(members)>1:
                groups[tuple(members)]+=1
        routed=[e for e in ev if e.get("route_slots")]
        route_signature=tuple((site(e),tuple(e["expert_ids"])) for e in routed)
        if route_signature:
            routed_schedules[route_signature]+=1
            for key in route_signature:
                routed_patterns[key]+=1
                routed_by_label[r["label"]][key]+=1
            for a,b in zip(route_signature,route_signature[1:]):
                route_transitions[(a,b)]+=1
        for _,step in itertools.groupby(t["events"],key=lambda e:e["position"]):
            step_schedules[tuple(site(e) for e in step)]+=1
        executables.update(e["executable"] for e in t["events"] if e["executable"])
    # Select discriminative sites on train ONLY, then report held-out separation.
    train=[(r["label"],sampled(r["trace"])) for r in good if r["split"]=="train" and r["correct"]]
    held=[(r["label"],sampled(r["trace"])) for r in good if r["split"]=="heldout" and r["correct"] and r["label"]!="control"]
    def contrast(data,k):
        same=[];different=[]
        for (la,a),(lb,b) in itertools.combinations(data,2):
            if k in a and k in b:
                (same if la==lb else different).append(cosine(a[k],b[k]))
        if not same or not different:
            return None
        return statistics.mean(same)-statistics.mean(different)
    keys=set.intersection(*(set(x) for _,x in train)) if train else set()
    ranked=[(score,k) for k in keys if (score:=contrast(train,k)) is not None]
    ranked.sort(key=lambda v:(-v[0],v[1]))
    candidates=[{"site":list(k),"train_separation":score,
                 "heldout_separation":contrast(held,k)}
                for score,k in ranked[:20]]
    artifacts=[{"key":k,"calls":n,
                "on_disk":(pathlib.Path(cache_dir)/(k+".rax")).is_file() if cache_dir else None}
               for k,n in executables.most_common()]
    return {
        "schema":"roots.rax.cognition.analysis.v1","model":next(iter(models),None),
        "requests":len(rows),"valid_traces":len(good),
        "observed_models":sorted({r["trace"]["model"] for r in rows}),
        "admission_rejections":dict(collections.Counter(r["trace"].get("admission_reason","unknown") for r in rows if not r["trace"].get("admitted"))),
        "teacher_correct":sum(r["correct"] for r in rows),
        "distinct_boundary_schedules":len(schedules),
        "boundary_schedule_support":sorted(schedules.values(),reverse=True),
        "distinct_token_schedules":len(step_schedules),
        "token_schedule_support":sorted(step_schedules.values(),reverse=True),
        "native_executables":artifacts,
        "routed_invocations":sum(bool(e.get("route_slots")) for r in good for e in r["trace"]["events"]),
        "routed_memo_hits":sum(bool(e.get("memo_hit")) for r in good for e in r["trace"]["events"]),
        "distinct_boundary_routed_schedules":len(routed_schedules),
        "boundary_routed_schedule_support":sorted(routed_schedules.values(),reverse=True),
        "ordered_expert_group_candidates":[{"site":list(k[0]),"expert_ids":list(k[1]),"support":n,
            "labels":{label:counts[k] for label,counts in routed_by_label.items() if counts[k]}} for k,n in routed_patterns.most_common(100)],
        "routed_transition_candidates":[{"from":{"site":list(a[0]),"expert_ids":list(a[1])},
            "to":{"site":list(b[0]),"expert_ids":list(b[1])},"support":n} for (a,b),n in route_transitions.most_common(100)],
        "static_or_unidentified_calls":sum(not e["executable"] for r in good for e in r["trace"]["events"]),
        "shared_tensor_group_candidates":[{"sites":[list(s) for s in k],"support":n} for k,n in groups.most_common(30)],
        "observed_tensor_edges":[{"from":list(a),"to":list(b),"support":n} for (a,b),n in edges.most_common(100)],
        "ordered_adjacency_candidates":[{"from":list(a),"to":list(b),"support":n} for (a,b),n in transitions.most_common(30)],
        "activation_candidates":candidates,
        "activation_sample_sites":len(keys),
        "admitted_cognitive_programs":0,
        "limitations":["Dense invocation schedules may be identical across all tasks.",
                       "Adjacency and shared tensor objects are partial evidence; stock ops and aliases are not traced.",
                       "Sampled values are 16 leading input/output floats, not complete activation state.",
                       "Small train/heldout sets are exploratory; no standalone computation or cross-model semantic transfer is demonstrated."]
    }

def self_test():
    def row(label,split,v):
        t={"model":"synthetic","prompt_tokens":1,"steps":1,"admitted":True,
           "dropped":0,"submissions":2,"events":[]}
        for i in range(2):
            t["events"].append({"order":i,"position":0,"binding":"weight"+str(i),
                "type":12,"rows":256,"cols":256,"route":6,"input":"shared",
                "output":"out"+str(i),"input_slot":1,"output_slot":i+2,
                "executable":"test-key","x":[v]*16,"y":[v]*16})
        return {"label":label,"split":split,"correct":True,"trace":t}
    rows=[row(label,split,v) for split in ("train","heldout") for label,v in (("a",1),("b",-1)) for _ in range(2)]
    result=analyze(rows)
    assert result["distinct_boundary_schedules"]==1
    assert result["valid_traces"]==8
    assert result["native_executables"][0]["calls"]==16
    assert result["shared_tensor_group_candidates"][0]["support"]==8
    assert result["activation_candidates"][0]["heldout_separation"]==2
    assert result["admitted_cognitive_programs"]==0
    assert not result["observed_tensor_edges"]
    chained=row("a","train",1)
    chained["trace"]["events"][1]["input_slot"]=2
    assert analyze([chained])["observed_tensor_edges"][0]["support"]==1
    rows[0]["trace"]["dropped"]=1
    assert analyze(rows)["valid_traces"]==7
    routed=row("a","train",1)
    for e in routed["trace"]["events"]:
        e.update(experts=128,route_slots=2,routing_ready=True,expert_ids=[7,3],
                 expert_y=[[1]*16,[-1]*16],memo_hit=False)
    assert valid(routed["trace"])
    result=analyze([routed])
    assert result["routed_invocations"]==2
    assert result["distinct_boundary_routed_schedules"]==1
    assert result["ordered_expert_group_candidates"][0]["expert_ids"]==[7,3]
    assert len(sampled(routed["trace"]))==4
    routed["trace"]["events"][0]["expert_ids"]=[7,128]
    assert not valid(routed["trace"])
    print("rax_cognition_analyzer_self_test=yes")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace")
    p.add_argument("--api",default="http://127.0.0.1:18083/completion")
    p.add_argument("--out",default="build/rax-cognition")
    p.add_argument("--cache-dir")
    p.add_argument("--cycles",type=int,default=2)
    p.add_argument("--tokens",type=int,default=8)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--analyze")
    args=p.parse_args()
    if args.self_test:
        self_test();return
    if args.analyze:
        rows=json.loads(pathlib.Path(args.analyze).read_text(encoding="utf-8"))
    else:
        if not args.trace or args.cycles<1 or not 1<=args.tokens<=32:
            p.error("--trace, positive --cycles and --tokens 1..32 required")
        rows=collect(args)
    root=pathlib.Path(args.out);root.mkdir(parents=True,exist_ok=True)
    (root/"queries.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    # Analyze the last cycle only, to separate cache warmup from repeated samples.
    last=max((r.get("cycle",0) for r in rows),default=0)
    report=analyze([r for r in rows if r.get("cycle",0)==last],args.cache_dir)
    (root/"analysis.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if not isinstance(v,list)},indent=2))
    print("rax_cognition_report="+str(root/"analysis.json"))
    if report["valid_traces"]==0:
        raise SystemExit("No complete admitted RAX traces; do not infer cognition from these runs.")

if __name__=="__main__":
    main()
