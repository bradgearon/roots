#!/usr/bin/env python3
"""Scan and causally swap the full input to a mapped RAX projection, with fixed routing."""
import argparse
import json
import math
import os
import pathlib
import statistics
import urllib.request

# Two pairs in each operand orientation. Both directions within every pair.
PAIRS = [
    ("A=41; B=18.", "Choose the greater value.", "Choose the lesser value.", "A"),
    ("A=6; B=43.", "Choose the greater value.", "Choose the lesser value.", "B"),
    ("A=-4; B=-19.", "Select the maximum.", "Select the minimum.", "A"),
    ("A=-21; B=-8.", "Select the maximum.", "Select the minimum.", "B"),
]

def other(answer):
    return "B" if answer == "A" else "A"

def cases():
    return [dict(pair=p, direction=direction, expected=answer if direction==0 else other(answer),
                 prompt=f"{operands} {greater if direction==0 else lesser} Answer A or B only.")
            for p,(operands,greater,lesser,answer) in enumerate(PAIRS) for direction in (0,1)]

def atomic_plan(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(text+"\n",encoding="ascii")
    os.replace(tmp,path)

def margins(v,answer):
    scores={}
    for x in v["first_logits"]:
        k=x["text"].strip()
        if k in ("A","B"):
            scores[k]=max(scores.get(k,-math.inf),x["logit"])
    return scores[answer]-scores[other(answer)] if len(scores)==2 else None

def request(args,case,binding=None,values=None):
    trace=pathlib.Path(args.trace)
    plan="scan" if binding is None else f"input {binding} {len(values)} "+" ".join(format(v,".9g") for v in values)
    atomic_plan(pathlib.Path(args.plan),plan)
    offset=trace.stat().st_size if trace.exists() else 0
    body=json.dumps(dict(prompt=case["prompt"],prompt_mode="chat",n_predict=8,temperature=0)).encode()
    headers={"Content-Type":"application/json"}
    if os.getenv("ROOTS_RESIDENT_API_KEY"):
        headers["Authorization"]="Bearer "+os.environ["ROOTS_RESIDENT_API_KEY"]
    with urllib.request.urlopen(urllib.request.Request(args.api,body,headers),timeout=300) as r:
        answer=json.load(r)["content"]
    with trace.open("rb") as f:
        f.seek(offset);lines=f.read().splitlines()
    if len(lines)!=1:raise RuntimeError(f"expected one trace, found {len(lines)}")
    t=json.loads(lines[0]);v=t.get("intervention",{})
    if not t.get("admitted") or any(t.get(k,0) for k in ("dropped","sample_failures","routing_failures")):
        raise RuntimeError("unqualified or incomplete trace")
    ev=t["events"]
    if not ev or len(ev)!=t["submissions"] or any(e.get("memo_hit") or not e.get("routing_ready") for e in ev):
        raise RuntimeError("trace coverage/routing/memo mismatch")
    boundary={e["binding"]:e for e in ev if e["position"]==t["prompt_tokens"]-1}
    if not v.get("first_logits"):raise RuntimeError("no first-token logits")
    if binding is None:
        if v.get("mode")!="scan" or v.get("input_applied") or v["visits"]!=len(boundary):
            raise RuntimeError("scan mode mismatch")
        vectors={x["binding"]:x["values"] for x in v["layer_inputs"]}
        if set(vectors)!=set(boundary) or any(len(x)!=boundary[k]["cols"] or not all(map(math.isfinite,x)) for k,x in vectors.items()):
            raise RuntimeError("scan coverage or geometry mismatch")
    else:
        if v.get("mode")!="input" or v.get("binding")!=binding or v.get("input_applied")!=1 or v["visits"]!=1:
            raise RuntimeError("input substitution did not execute")
        if v["replacement"]!=values or len(v["full_input"])!=boundary[binding]["cols"]:
            raise RuntimeError("replacement or original input mismatch")
        vectors={}
    return dict(model=t["model"],answer=answer,margin=margins(v,case["expected"]),vectors=vectors,
                first_logits=v["first_logits"],original_input=v.get("full_input",[]),
                routing={k:e["expert_ids"] for k,e in boundary.items()},
                executables={k:e["executable"] for k,e in boundary.items()})

def cosine(x,y):
    dot=sum(a*b for a,b in zip(x,y))
    return dot/math.sqrt(sum(a*a for a in x)*sum(b*b for b in y))

def layer_probe(cs,baselines,binding):
    # Leave BOTH directions from one operand pair out. No tuning on test pairs.
    hits=0;scores=[]
    for i,c in enumerate(cs):
        x=baselines[i]["vectors"][binding]
        pos=[];neg=[]
        for j,d in enumerate(cs):
            if d["pair"]!=c["pair"]:
                (pos if d["direction"]==0 else neg).append(baselines[j]["vectors"][binding])
        score=statistics.mean(cosine(x,y) for y in pos)-statistics.mean(cosine(x,y) for y in neg)
        hits+=int((score>0)==(c["direction"]==0));scores.append(score)
    return dict(correct=hits,total=len(cs),scores=scores)

def summarize(rows):
    groups={}
    for r in rows:
        key=(r["binding"],r["arm"])
        groups.setdefault(key,[]).append(r)
    out=[]
    for (binding,arm),rs in sorted(groups.items()):
        deltas=[r["result"]["margin"]-r["baseline_margin"] for r in rs
                if r["result"]["margin"] is not None and r["baseline_margin"] is not None]
        out.append(dict(binding=binding,arm=arm,queries=len(rs),paired_margins=len(deltas),
                        mean_margin_change=statistics.mean(deltas) if deltas else None,
                        changed_to_wrong=sum(r["result"]["answer"].strip().rstrip(".")!=r["expected"] for r in rs)))
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",required=True);p.add_argument("--trace",required=True);p.add_argument("--out",required=True)
    p.add_argument("--layers",default="19,21");p.add_argument("--api",default="http://127.0.0.1:18083/completion")
    a=p.parse_args()
    layers=[int(x) for x in a.layers.split(",")]
    if not layers or len(set(layers))!=len(layers) or any(x<0 or x>255 for x in layers):p.error("invalid layer list")
    bindings=[f"blk.{i}.ffn_gate_up_exps.weight" for i in layers]
    root=pathlib.Path(a.out);root.mkdir(parents=True,exist_ok=True)
    if any((root/n).exists() for n in ("baselines.jsonl","input-swaps.jsonl","input-swap-report.json")):p.error("use a fresh output directory")
    cs=cases();baselines=[];rows=[];probes={}
    def append(name,value):
        with (root/name).open("a",encoding="utf-8") as f:f.write(json.dumps(value)+"\n")
    try:
        for i,c in enumerate(cs):
            result=request(a,c)
            if result["answer"].strip().rstrip(".")!=c["expected"]:
                raise RuntimeError("baseline teacher was incorrect; do not interpret swaps")
            if baselines and (result["model"]!=baselines[0]["model"] or set(result["vectors"])!=set(baselines[0]["vectors"])):
                raise RuntimeError("model or scan geometry changed")
            baselines.append(result);append("baselines.jsonl",dict(case=c,result=result))
            print("scan",i+1,c["expected"],"layers",len(result["vectors"]),flush=True)
        probes={b:layer_probe(cs,baselines,b) for b in baselines[0]["vectors"]}
        for binding in bindings:
            if binding not in probes:raise RuntimeError("requested binding not observed")
            # Exact original-input replay checks substitution mechanics before contrasts.
            self_swap=request(a,cs[0],binding,baselines[0]["vectors"][binding])
            if (self_swap["answer"]!=baselines[0]["answer"] or self_swap["first_logits"]!=baselines[0]["first_logits"]
                    or self_swap["routing"]!=baselines[0]["routing"]
                    or self_swap["original_input"]!=baselines[0]["vectors"][binding]):
                raise RuntimeError("self-swap parity failed; no causal interpretation")
            append("input-swaps.jsonl",dict(binding=binding,arm="self",case=cs[0],result=self_swap))
            for i,c in enumerate(cs):
                donor_ids={
                    "opposite_operation_same_operands": i^1,
                    "same_operation_opposite_answer": ((c["pair"]^1)*2+c["direction"]),
                    "opposite_operation_same_answer": ((c["pair"]^1)*2+(1-c["direction"])),
                }
                for arm,j in donor_ids.items():
                    result=request(a,c,binding,baselines[j]["vectors"][binding])
                    if (result["model"]!=baselines[i]["model"] or result["original_input"]!=baselines[i]["vectors"][binding]
                            or result["routing"][binding]!=baselines[i]["routing"][binding]):
                        raise RuntimeError("recipient pre-intervention input or routing differs")
                    r=dict(binding=binding,arm=arm,case=c,donor=cs[j],expected=c["expected"],
                           baseline_margin=baselines[i]["margin"],result=result)
                    rows.append(r);append("input-swaps.jsonl",r)
                    print(binding,i+1,arm,"answer",repr(result["answer"]),"margin",result["margin"],flush=True)
    finally:
        atomic_plan(pathlib.Path(a.plan),"scan")
        report=dict(schema="roots.rax.cognition.input-swap.v1",baseline_queries=len(baselines),
                    layer_probes=probes,groups=summarize(rows),admitted_cognitive_programs=0,
                    limitations=["Only the mapped gate/up projection input is replaced; router, residual stream and other consumers remain unchanged.",
                                 "The four operand pairs are exploratory. Donor swaps can perturb features other than operation or answer.",
                                 "Layer probes detect information, not causal necessity."])
        (root/"input-swap-report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps({k:v for k,v in report.items() if k!="layer_probes"},indent=2))

if __name__=="__main__":main()
