#!/usr/bin/env python3
"""Paired RAX projection interventions through the existing local completion API."""
import argparse
import collections
import json
import os
import pathlib
import statistics
import urllib.request

BINDING = "blk.19.ffn_gate_up_exps.weight"
# New examples; balanced requested direction and answer label.
CASES = [
    ("larger", "A=23; B=16. Choose the greater number.", "A"),
    ("smaller", "A=23; B=16. Choose the lesser number.", "B"),
    ("larger", "A=4; B=26. Do not select the smaller number.", "B"),
    ("smaller", "A=4; B=26. Do not select the larger number.", "A"),
    ("larger", "A=-3; B=-12. Which value is greater?", "A"),
    ("smaller", "A=-3; B=-12. Which value is less?", "B"),
    ("larger", "A=-17; B=-5. Which is farther right on the number line?", "B"),
    ("smaller", "A=-17; B=-5. Which is farther left on the number line?", "A"),
    ("larger", "A=0.15; B=0.7. Select the maximum.", "B"),
    ("smaller", "A=0.15; B=0.7. Select the minimum.", "A"),
    ("control", "A=23; B=16. Which is even?", "B"),
    ("control", "A=4; B=26. Which equals 4?", "A"),
    ("control", "A is a dog. B is a stone. Which is alive?", "A"),
    ("control", "A is green. B is yellow. Which is yellow?", "B"),
]

def write_plan(path, mode, binding, expert):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(f"{mode} {binding} {expert}\n",encoding="utf-8")
    os.replace(tmp,path)

def query(args,prompt,mode,expert):
    plan=pathlib.Path(args.plan)
    trace=pathlib.Path(args.trace)
    write_plan(plan,mode,args.binding,expert)
    before=trace.stat().st_size if trace.exists() else 0
    body=json.dumps(dict(prompt=prompt+" Answer A or B only.",prompt_mode="chat",n_predict=8,temperature=0)).encode()
    headers={"Content-Type":"application/json"}
    if os.getenv("ROOTS_RESIDENT_API_KEY"):
        headers["Authorization"]="Bearer "+os.environ["ROOTS_RESIDENT_API_KEY"]
    with urllib.request.urlopen(urllib.request.Request(args.api,body,headers),timeout=300) as response:
        reply=json.load(response)
    with trace.open("rb") as f:
        f.seek(before); lines=f.read().splitlines()
    if len(lines)!=1:
        raise RuntimeError(f"expected one new trace, found {len(lines)}")
    t=json.loads(lines[0]); v=t.get("intervention",{})
    if (not t.get("admitted") or t.get("dropped") or t.get("routing_failures")
            or v.get("binding")!=args.binding or v.get("mode")!=mode
            or v.get("expert")!=expert or v.get("visits")!=1):
        raise RuntimeError("wrong or incomplete intervention trace; check server build and local plan path")
    if not t.get("events") or t.get("submissions")!=len(t["events"]):
        raise RuntimeError("incomplete RAX invocation history")
    if v.get("zeroed_slots")!=(len(v["slots"]) if mode=="zero" else 0):
        raise RuntimeError("intervention application mismatch")
    if any(e.get("memo_hit") for e in t["events"]):
        raise RuntimeError("unexpected operation memo hit")
    target=[e for e in t["events"] if e["binding"]==args.binding and e["position"]==t["prompt_tokens"]-1]
    if len(target)!=1 or v["slots"]!=[j for j,i in enumerate(target[0]["expert_ids"]) if i==expert]:
        raise RuntimeError("target expert routing mismatch")
    e=target[0]
    if v["slots"] and (len(v["full_input"])!=e["cols"] or len(v["full_output_before_intervention"])!=e["rows"]*len(v["slots"])):
        raise RuntimeError("incomplete activation capture")
    if not v.get("first_logits"):
        raise RuntimeError("missing first-token logits")
    return dict(answer=reply["content"],model=t["model"],intervention=v,
                executable=e["executable"],routing=e["expert_ids"])

def margin(v,expected):
    # The top-32 list is not the complete vocabulary. Only report the
    # measured answer-class margin when both A and B are represented.
    scores={}
    for item in v["first_logits"]:
        text=item["text"].strip()
        if text in ("A","B"):
            scores[text]=max(scores.get(text,float("-inf")),item["logit"])
    if len(scores)!=2:return None
    return scores[expected]-scores["B" if expected=="A" else "A"]

def correct(row,expected):
    return row["answer"].strip().rstrip(".").strip()==expected

def summarize(rows):
    groups={}
    for name in ("comparison","negative","control"):
        subset=[r for r in rows if (r["label"]=="control" if name=="control" else r["label"]!="control" and (name!="negative" or "A=-" in r["prompt"]))]
        stats={}
        for arm in ("candidate","control"):
            qualified=[r for r in subset if correct(r["baseline"],r["expected"]) and r[arm]["intervention"]["zeroed_slots"]>0]
            paired=[]
            for r in qualified:
                a=margin(r["baseline"]["intervention"],r["expected"])
                b=margin(r[arm]["intervention"],r["expected"])
                if a is not None and b is not None:paired.append(b-a)
            stats[arm]=dict(applied=len(qualified),changed_to_wrong=sum(not correct(r[arm],r["expected"]) for r in qualified),
                            paired_answer_margins=len(paired),mean_margin_change=statistics.mean(paired) if paired else None)
        groups[name]=dict(queries=len(subset),baseline_correct=sum(correct(r["baseline"],r["expected"]) for r in subset),arms=stats)
    return groups

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",required=True);p.add_argument("--trace",required=True);p.add_argument("--out",required=True)
    p.add_argument("--api",default="http://127.0.0.1:18083/completion")
    p.add_argument("--binding",default=BINDING);p.add_argument("--expert",type=int,default=118);p.add_argument("--control",type=int,default=7)
    args=p.parse_args()
    if args.expert==args.control:p.error("candidate and control must differ")
    root=pathlib.Path(args.out);root.mkdir(parents=True,exist_ok=True)
    journal=root/"interventions.jsonl"
    if journal.exists() and journal.stat().st_size:p.error("use a fresh output directory")
    rows=[]
    try:
        for index,(label,prompt,expected) in enumerate(CASES):
            result=dict(label=label,prompt=prompt,expected=expected)
            result["baseline"]=query(args,prompt,"observe",args.expert)
            arms=[("candidate",args.expert),("control",args.control)]
            if index%2:arms.reverse()
            for arm,expert in arms:
                result[arm]=query(args,prompt,"zero",expert)
            if len({result[k]["model"] for k in ("baseline","candidate","control")})!=1:
                raise RuntimeError("model identity changed")
            # No intervention has happened before the target in a request.
            if any(result[k]["routing"]!=result["baseline"]["routing"] for k in ("candidate","control")):
                raise RuntimeError("target routing changed before intervention")
            if result["baseline"]["intervention"]["full_input"]!=result["candidate"]["intervention"]["full_input"] or result["baseline"]["intervention"]["full_output_before_intervention"]!=result["candidate"]["intervention"]["full_output_before_intervention"]:
                raise RuntimeError("candidate pre-intervention activation differs from baseline")
            with journal.open("a",encoding="utf-8") as f:f.write(json.dumps(result)+"\n")
            rows.append(result)
            print(index+1,label,"baseline",repr(result["baseline"]["answer"]),"candidate",repr(result["candidate"]["answer"]),"control",repr(result["control"]["answer"]),flush=True)
    finally:
        # Restore observe-only mode even if the client encounters a failure.
        write_plan(pathlib.Path(args.plan),"observe",args.binding,args.expert)
        report=dict(schema="roots.rax.cognition.intervention.v1",groups=summarize(rows),
                    binding=args.binding,candidate=args.expert,control=args.control,admitted_cognitive_programs=0)
        (root/"intervention-report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
