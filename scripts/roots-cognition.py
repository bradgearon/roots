#!/usr/bin/env python3
"""Autonomous discovery, intervention and exact replay of admitted RAX projections.

The model is a teacher, not the source of ground-truth labels. Replay-qualified
fragments still require their typed activation input and (for MoE) routing IDs.
"""
import argparse
import collections
import json
import math
import os
import pathlib
import random
import runpy
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from roots_cognition_curriculum import collect, operand_key
import roots_cognition_groups as groups

ROOT = pathlib.Path(__file__).resolve().parents[1]
P = pathlib.Path
FORMATS = {6:(32,22),8:(32,34),12:(256,144),13:(256,176),14:(256,210)}
PACKAGE = ROOT/"tests/rax-cognition-package.py"
SKILLS = ("comparison","arithmetic","parity")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def write_json(path, value):
    tmp = path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(tmp,path)


def journal(path, value):
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps(value,allow_nan=False)+"\n")


def plan(path, text):
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(text+"\n",encoding="ascii")
    os.replace(tmp,path)


def cases(skill, n, seed):
    # Each operand pair has two opposing operations and answers.
    # Both train/test splits balance A/B and greater/less (or equivalent).
    rng=random.Random(seed)
    result=[]
    for split in ("discovery","validation"):
        for i in range(n):
            base=10 if split=="discovery" else 100*(n+1)
            lo=base+i*100+rng.randrange(1,40)
            hi=lo+rng.randrange(2,45)
            if skill=="comparison":
                if i%4 in (2,3):
                    lo,hi=-hi,-lo
                if i%4==1:
                    lo,hi=lo/10,hi/10
                a,b=(hi,lo) if i%2==0 else (lo,hi)
                questions=("Which value is greater?","Which value is less?") if split=="discovery" else (
                    ("Select the maximum.","Select the minimum.") if (i//2)%2==0 else
                    ("Choose the number farther right on the number line.","Choose the number farther left on the number line."))
                prefix=f"A={a}; B={b}."
                first="A" if a>b else "B"
                key=operand_key(skill,(a,b))
            elif skill=="arithmetic":
                x,y=hi,lo
                a,b=(x+y,x-y) if i%2==0 else (x-y,x+y)
                prefix=f"For x={x} and y={y}, options are A={a}; B={b}."
                questions=("Which equals x+y?","Which equals x-y?") if split=="discovery" else (
                    "Choose their sum.","Choose the result of subtracting y from x.")
                first="A" if a==x+y else "B"
                key=operand_key(skill,(x,y))
            elif skill=="parity":
                even,odd=2*lo,2*hi+1
                a,b=(even,odd) if i%2==0 else (odd,even)
                prefix=f"A={a}; B={b}."
                questions=("Which is even?","Which is odd?") if split=="discovery" else (
                    "Choose the number divisible by two without remainder.","Choose the number with remainder one when divided by two.")
                first="A" if a%2==0 else "B"
                key=operand_key(skill,(a,b))
            else:
                raise ValueError("unsupported task generator")
            for op,q in enumerate(questions):
                answer=first if op==0 else ("B" if first=="A" else "A")
                result.append(dict(id=f"{skill}-{split}-{i}-{op}",skill=skill,split=split,pair=i,
                    op=op,expected=answer,operand_key=key,curriculum="original",
                    prompt=f"{prefix} {q} Answer A or B only."))
    return result


def correct(reply, c):
    return reply["answer"].strip().rstrip(".").strip()==c["expected"]


def margin(logits, answer):
    scores={}
    for item in logits:
        k=item["text"].strip()
        if k in ("A","B"):
            scores[k]=max(scores.get(k,-math.inf),item["logit"])
    return scores[answer]-scores["B" if answer=="A" else "A"] if len(scores)==2 else None


def finite(v):
    return all(math.isfinite(x) for x in v)


def fp32(v):
    return struct.pack(f"<{len(v)}f",*v)


def equal(a,b):
    return len(a)==len(b) and fp32(a)==fp32(b)


def geometry(e):
    return (e["type"],e["rows"],e["cols"],e.get("experts",1),e.get("route_slots",1),e["route"])


def ids(e):
    return e.get("expert_ids",[0])


def event_inventory(t):
    require(t.get("schema")=="roots.rax.cognition.v1","unknown trace schema")
    require(t.get("admitted"),"RAX admission rejected: "+str(t.get("admission_reason","unknown")))
    require(not any(t.get(k,0) for k in ("dropped","routing_failures","sample_failures")),"incomplete trace")
    events=t["events"]
    require(events and t["submissions"]==len(events),"invalid submission count")
    require(all(e["order"]==i and not e.get("memo_hit") and not e.get("memo_enabled")
                for i,e in enumerate(events)),"trace order or memoization")
    require(all(0<=e["position"]<t["steps"] for e in events) and
            all(a["position"]<=b["position"] for a,b in zip(events,events[1:])),"invalid trace positions")
    for e in events:
        if e.get("route_slots"):
            require(e.get("routing_ready") and len(ids(e))==e["route_slots"] and
                all(0<=i<e["experts"] for i in ids(e)),"invalid routed binding")
    boundary=[e for e in events if e["position"]==t["prompt_tokens"]-1]
    require(boundary,"no final prompt boundary")
    counts=collections.Counter(e["binding"] for e in boundary)
    # An ambiguous binding is not a valid single-site intervention target.
    return {e["binding"]:e for e in boundary if counts[e["binding"]]==1}


def capture(decoder, root, c, model, binding=None, replacement=None, tokens=8, bridge=False):
    trace=root/"trace.jsonl"
    require(not bridge or binding is None,"bridge capture cannot substitute activations")
    text=("bridge" if bridge else "scan") if binding is None else f"input {binding} {len(replacement)} "+" ".join(format(x,".9g") for x in replacement)
    plan(root/"intervention.txt",text)
    offset=trace.stat().st_size if trace.exists() else 0
    reply=decoder.complete(dict(prompt=c["prompt"],prompt_mode="chat",n_predict=tokens,temperature=0))
    require(trace.is_file(),"native host did not write a trace; rebuild roots-rax-host")
    with trace.open("rb") as f:
        f.seek(offset);lines=f.read().splitlines()
    require(len(lines)==1,f"expected one trace, got {len(lines)}")
    t=json.loads(lines[0]);v=t.get("intervention",{})
    require(t["model"]==model.name,"trace model does not match owned source file")
    # Preserve exact labels even when a validation check subsequently fails.
    journal(root/"requests.jsonl",dict(case=c,binding=binding,bridge=bridge,trace_offset=offset,
        trace_bytes=len(lines[0])+1,answer=reply["content"],admission_reason=t.get("admission_reason")))
    sites=event_inventory(t)
    require(v.get("first_logits"),"missing first-token logits")
    vectors={}
    if binding is None:
        require(v.get("mode")==("bridge" if bridge else "scan") and not v.get("input_applied"),"scan plan not observed")
        count=collections.Counter(x["binding"] for x in v["layer_inputs"])
        require(v["visits"]==len(v["layer_inputs"]),"scan coverage count")
        vectors={x["binding"]:x["values"] for x in v["layer_inputs"] if count[x["binding"]]==1 and x["binding"] in sites}
        require(set(vectors)==set(sites),"unique projection scan coverage")
        require(all(len(x)==sites[b]["cols"] and finite(x) for b,x in vectors.items()),"scan vector extent")
    else:
        require(v.get("mode")=="input" and v.get("binding")==binding and v.get("input_applied")==1
            and v.get("visits")==1 and binding in sites,"input substitution not applied exactly once")
        e=sites[binding]
        require(equal(v["replacement"],replacement) and len(v["full_input"])==e["cols"],"replacement extent or value")
        y=v["full_output_before_intervention"]
        require(len(y)==e["rows"]*len(ids(e)) and finite(y),"complete projection output missing")
        if e["rows"]>=16:
            prefix=e.get("expert_y",[e.get("y",[])])
            require(len(prefix)==len(ids(e)) and all(equal(p,y[j*e["rows"]:j*e["rows"]+16])
                for j,p in enumerate(prefix)),"full output disagrees with observed prefix")
    # Only directly observed tensor edges; adjacency is not a dependency proof.
    producers={e["output_slot"]:e["binding"] for e in sites.values() if e.get("output_slot")}
    edges=sorted({(producers[e["input_slot"]],b) for b,e in sites.items()
                  if e.get("input_slot") in producers and producers[e["input_slot"]]!=b})
    return dict(answer=reply["content"],margin=margin(v["first_logits"],c["expected"]),logits=v["first_logits"],
        vectors=vectors,sites=sites,edges=edges,intervention=v)


def unit(x):
    norm=math.sqrt(sum(v*v for v in x))
    return [v/norm for v in x] if norm else [0.0]*len(x)


def similarity(a,b):
    return sum(x*y for x,y in zip(a,b))


def probe(cs, scans, binding, label):
    vectors=[unit(s["vectors"][binding]) for s in scans]
    diffs=[]
    for i,c in enumerate(cs):
        same=[similarity(vectors[i],vectors[j]) for j,d in enumerate(cs)
              if c["pair"]!=d["pair"] and c[label]==d[label]]
        other=[similarity(vectors[i],vectors[j]) for j,d in enumerate(cs)
               if c["pair"]!=d["pair"] and c[label]!=d[label]]
        require(same and other,"insufficient balanced discovery pairs")
        diffs.append(statistics.mean(same)-statistics.mean(other))
    return dict(accuracy=sum(x>0 for x in diffs)/len(diffs),separation=statistics.mean(diffs))


def frozen_probe(train,train_scans,test,test_scans,binding,label):
    refs=[unit(s["vectors"][binding]) for s in train_scans]
    diffs=[]
    for c,s in zip(test,test_scans):
        x=unit(s["vectors"][binding])
        same=[similarity(x,y) for d,y in zip(train,refs) if d[label]==c[label]]
        other=[similarity(x,y) for d,y in zip(train,refs) if d[label]!=c[label]]
        require(same and other,"missing frozen discovery class")
        diffs.append(statistics.mean(same)-statistics.mean(other))
    return dict(accuracy=sum(x>0 for x in diffs)/len(diffs),separation=statistics.mean(diffs),
                reference="discovery_only")


def rank(cs, scans, budget):
    common=set.intersection(*(set(s["vectors"]) for s in scans))
    ranked=[]
    for b in sorted(common):
        events=[s["sites"][b] for s in scans]
        g=geometry(events[0])
        typ,rows,cols,experts,slots,route=g
        if any(geometry(e)!=g for e in events) or typ not in FORMATS or rows<16 or cols<16 or cols>65536:
            continue
        if (events[0].get("route_slots") and (typ not in (12,13) or route not in (5,6))) or (
            not events[0].get("route_slots") and route not in (3,4,5,6)):
            continue
        used=sorted({i for e in events for i in ids(e)})
        block,stride=FORMATS[typ]
        weight=rows*(cols//block)*stride*len(used)
        if weight>budget:continue
        op,answer=probe(cs,scans,b,"op"),probe(cs,scans,b,"expected")
        ranked.append(dict(binding=b,geometry=g,discovery_operation=op,discovery_answer=answer,
                           discovery_experts=used,discovery_weight_bytes=weight))
    return sorted(ranked,key=lambda r:(-max(r["discovery_operation"]["accuracy"],r["discovery_answer"]["accuracy"]),
        -max(r["discovery_operation"]["separation"],r["discovery_answer"]["separation"]),
        r["discovery_weight_bytes"],r["binding"]))


def donor_indexes(cs,i):
    c=cs[i]
    def find(pred):
        return next(j for j,d in enumerate(cs) if pred(d))
    return {
        "opposite_operation_same_operands":find(lambda d:d["pair"]==c["pair"] and d["op"]!=c["op"]),
        "same_operation_opposite_answer":find(lambda d:d["pair"]!=c["pair"] and d["op"]==c["op"] and d["expected"]!=c["expected"]),
        "opposite_operation_same_answer":find(lambda d:d["pair"]!=c["pair"] and d["op"]!=c["op"] and d["expected"]==c["expected"])
    }


def replay_case(c,arm,donor,r,b):
    e=r["sites"][b];v=r["intervention"];rows=e["rows"]
    return dict(case_id=c["id"],arm=arm,donor_id=donor["id"],expert_ids=ids(e),
                input=v["replacement"],expected_output_prefixes=[
                    v["full_output_before_intervention"][j*rows:(j+1)*rows] for j in range(len(ids(e)))],
                executable=e.get("executable",""))


def paired_effect(rows):
    # Each held-out query contributes one matched contrast.
    by=collections.defaultdict(dict)
    for r in rows:by[r["case_id"]][r["arm"]]=r
    contrasts=[];reversals=0
    for arms in by.values():
        same=arms.get("opposite_operation_same_answer")
        different=[arms.get(k) for k in ("opposite_operation_same_operands","same_operation_opposite_answer")]
        if same and all(x is not None for x in different):
            reversals+=sum(x["changed_to_wrong"] for x in different)
            if same["delta"] is not None and all(x["delta"] is not None for x in different):
                contrasts.append(same["delta"]-statistics.mean(x["delta"] for x in different))
    return dict(paired_queries=len(contrasts),answer_specific_mean=statistics.mean(contrasts) if contrasts else None,
                positive_pairs=sum(x>0 for x in contrasts),answer_reversals=reversals)


def candidate(decoder,root,model,cs,scans,item,tokens,budget):
    b=item["binding"];g=tuple(item["geometry"])
    require(all(b in s["vectors"] and geometry(s["sites"][b])==g for s in scans),"held-out binding not stable")
    fixtures=[];effects=[]
    # Validation recognition was already measured against frozen discovery
    # references. No fitting on the intervention recipients.
    for i,c in enumerate(cs):
        base=scans[i]
        # Every held-out recipient gets an original-input replay control.
        replay=capture(decoder,root,c,model,b,base["vectors"][b],tokens)
        require(replay["answer"]==base["answer"] and replay["logits"]==base["logits"]
            and equal(replay["intervention"]["full_input"],base["vectors"][b])
            and {k:ids(e) for k,e in replay["sites"].items()}=={k:ids(e) for k,e in base["sites"].items()},
            "original-input replay parity failed")
        fixtures.append(replay_case(c,"self",c,replay,b))
        for arm,j in donor_indexes(cs,i).items():
            r=capture(decoder,root,c,model,b,scans[j]["vectors"][b],tokens)
            require(geometry(r["sites"][b])==g and ids(r["sites"][b])==ids(base["sites"][b])
                and equal(r["intervention"]["full_input"],base["vectors"][b]),"recipient geometry/routing/input changed")
            fixtures.append(replay_case(c,arm,cs[j],r,b))
            delta=r["margin"]-base["margin"] if r["margin"] is not None and base["margin"] is not None else None
            effects.append(dict(case_id=c["id"],arm=arm,donor_id=cs[j]["id"],delta=delta,
                answer=r["answer"],changed_to_wrong=not correct(r,c)))
        print(f"rax_cognition_intervention binding={b} completed={i+1}/{len(cs)}",flush=True)
    typ,rows,cols,experts,slots,route=g
    used=sorted({i for f in fixtures for i in f["expert_ids"]})
    block,stride=FORMATS[typ]
    require(rows*(cols//block)*stride*len(used)<=budget,"held-out expert union exceeds package budget")
    # Preserve all output coordinates. The legacy field name now carries full rows.
    fixture=dict(schema="roots.rax.cognition.replay-fixture.v1",model=model.name,binding=b,
        execution_kind="routed" if scans[0]["sites"][b].get("route_slots") else "dense",
        type=typ,rows=rows,cols=cols,experts=experts,slots=slots,route=route,sample_width=rows,
        expert_ids=used,observed_executable_key=next((f["executable"] for f in fixtures if f["executable"]),""),
        cases=fixtures)
    effect=paired_effect(effects)
    # Descriptive predeclared threshold, not a statistical or causal sufficiency claim.
    causal=(effect["paired_queries"]>=4 and effect["positive_pairs"]>=math.ceil(.75*effect["paired_queries"])
            and effect["answer_specific_mean"] is not None and effect["answer_specific_mean"]>=0.5)
    item.update(heldout_effect=effect,effects=effects,
        answer_specific_evidence="candidate" if causal else "not_demonstrated",
        evidence_threshold=dict(min_paired_queries=4,min_positive_fraction=.75,min_mean_logit_contrast=.5),
        observed_direct_edges=sorted({tuple(edge) for s in scans for edge in s["edges"] if b in edge}),
        observed_experts=used,qualification="intervention_observed")
    return fixture


def cache_value(directory,key):
    path=directory/"CMakeCache.txt"
    if path.is_file():
        for line in path.read_text(encoding="utf-8",errors="replace").splitlines():
            if line.startswith(key+":") and "=" in line:
                return line.split("=",1)[1]
    return ""


def build(a):
    hostdir=a.host_build.resolve();replaydir=a.replay_build.resolve()
    arch=a.cuda_arch or cache_value(hostdir,"CMAKE_CUDA_ARCHITECTURES") or "native"
    def cmake(*args):
        subprocess.run(["cmake",*map(str,args)],cwd=ROOT,check=True)
    if a.host_exe is None:
        if not (hostdir/"CMakeCache.txt").is_file():
            require(a.llama_source,"provide --llama-source (clean pinned checkout) or an existing --host-build")
            cmake("-S",ROOT/"native/roots-llama","-B",hostdir,
                "-DROOTS_LLAMA_SOURCE="+str(a.llama_source.resolve()),"-DROOTS_LLAMA_CUDA=ON",
                "-DROOTS_LLAMA_VMM=ON","-DROOTS_LLAMA_LIVE_GRAPH=ON","-DROOTS_LLAMA_RAX_PROBE=ON",
                "-DCMAKE_CUDA_ARCHITECTURES="+arch)
        ext=cache_value(hostdir,"ROOTS_LLAMA_RAX_RUNTIME_LIB")
        if ext and not ext.endswith("-NOTFOUND"):
            lib=P(ext)
            owner=next((d for d in lib.parents if (d/"CMakeCache.txt").is_file()),None)
            require(owner,"external RAX static library build directory not found; rebuild it explicitly")
            cmake("--build",owner,"--config","Release","--target","roots-rax-runtime")
        cmake("--build",hostdir,"--config","Release","--target","roots-rax-host")
    if not (replaydir/"CMakeCache.txt").is_file():
        cmake("-S",ROOT/"native/rax-reference","-B",replaydir,"-DROOTS_RAX_CUDA=ON",
            "-DCMAKE_CUDA_ARCHITECTURES="+arch)
    cmake("--build",replaydir,"--config","Release","--target","rax-cognition-replay")
    def executable(directory,name):
        suffix=".exe" if os.name=="nt" else ""
        candidates=[directory/"Release"/(name+suffix),directory/(name+suffix)]
        return next((p for p in candidates if p.is_file()),None)
    host=a.host_exe.resolve() if a.host_exe else executable(hostdir,"roots-rax-host")
    replay=executable(replaydir,"rax-cognition-replay")
    require(host and host.is_file() and replay,"native build outputs not found")
    return host,replay


def qualification(a,root,model,replay,fixture_path,env):
    package=runpy.run_path(str(PACKAGE))["package"]
    dest=fixture_path.parent/"fragment.rxc"
    manifest=package(fixture_path,model,dest)
    replay_env=dict(env,ROOTS_RAX_NATIVE_CACHE_TEST_WAIT="1")
    proc=subprocess.run([str(replay),str(dest)],env=replay_env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                        text=True,encoding="utf-8",errors="replace",timeout=900)
    (dest.parent/"replay.log").write_text(proc.stdout,encoding="utf-8")
    summaries=[line for line in proc.stdout.splitlines() if line.startswith("rax_cognition_projection_replay=")]
    fields=dict(x.split("=",1) for x in summaries[-1].split() if "=" in x) if summaries else {}
    n=manifest["sample_coordinates"]
    passed=proc.returncode==0 and fields.get("rax_cognition_projection_replay")=="yes" and (
        fields.get("exact_samples")==f"{n}/{n}" and fields.get("full_output_oracle")=="yes"
        and fields.get("model_loaded")=="no")
    keys=sorted({word.split("=",1)[1] for line in proc.stdout.splitlines()
        if line.startswith("rax_cognition_replay_case=") for word in line.split()
        if word.startswith("executable=") and word!="executable=static"})
    # Cache entries contain compiled code only; keep exact keys beside weights.
    cache=P(env["ROOTS_RAX_NATIVE_CACHE_DIR"]);artifacts=[]
    for key in keys:
        require(P(key).name==key,"invalid executable key")
        source=cache/(key+".rax")
        if source.is_file():
            target=dest.parent/"executables"/source.name
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(source,target)
            artifacts.append(str(target.relative_to(root)))
    # Exercise the callable interface separately from the embedded test loop.
    # It receives only typed activations/IDs, not expected outputs.
    invoked=False
    if passed:
        fixture=json.loads(fixture_path.read_text(encoding="utf-8"))
        sample=fixture["cases"][-1]
        incoming=dest.parent/"invoke-input.bin";outgoing=dest.parent/"invoke-output.f32"
        incoming.write_bytes(struct.pack(f"<{len(sample['expert_ids'])}i",*sample["expert_ids"])+fp32(sample["input"]))
        expected=fp32([v for slot in sample["expected_output_prefixes"] for v in slot])
        call=subprocess.run([str(replay),str(dest),"--invoke",str(incoming),str(outgoing)],env=replay_env,
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",timeout=900)
        (dest.parent/"invoke.log").write_text(call.stdout,encoding="utf-8")
        invoked=call.returncode==0 and outgoing.is_file() and outgoing.read_bytes()==expected
    native=passed and invoked and int(fields.get("native_calls","0"))>0 and len(artifacts)==len(keys)>0
    return dict(package=str(dest.relative_to(root)),manifest=manifest,replay=fields,
        full_projection_replay_qualified=passed,callable_interface_qualified=invoked,
        native_artifacts_qualified=native,executables=artifacts,
        interface=dict(input="float32[input_vectors,cols]",input_vectors=manifest.get("input_vectors",1),
            output="float32[slots,rows]",expert_ids="int32[slots]",
            input_record="little-endian int32[slots] then float32[input_vectors,cols]; dense ID is 0",
            invocation="rax-cognition-replay PACKAGE --invoke INPUT.bin OUTPUT.f32"),
        independently_solves_task=False)


def run(a):
    model=a.model.resolve(strict=True)
    root=a.out.resolve();root.mkdir(parents=True,exist_ok=True)
    require(not any(root.iterdir()),"use a fresh output directory")
    report=dict(schema="roots.rax.cognition.compiler.v1",model=str(model),seed=a.seed,stage="inspect",
        fragments=[],skills={},admitted_cognitive_programs=0,limitations=[
            "Only actual admitted RAX projection bindings can be scanned; stock/unsupported operations are not extracted.",
            "The held-out donor substitution is a causal probe, not proof that a fragment computes the task.",
            "Fragments require typed activations and, for routed projections, selected expert IDs. No independent text-to-answer circuit is admitted."])
    path=root/"compiler-report.json";write_json(path,report)
    decoder=None
    pending=[]
    group_graphs={}
    try:
        catalog=runpy.run_path(str(PACKAGE))["CATALOG"]
        stat=model.stat()
        size,base,tensors,meta=catalog(model)
        require(meta.get("split.count",1)==1,"single-file GGUF required for original expert extraction")
        report["source"]=dict(bytes=size,mtime_ns=stat.st_mtime_ns,metadata=meta,tensors=len(tensors),
            quantization_counts=dict(collections.Counter(str(v[1]) for v in tensors.values())))
        report["stage"]="build";write_json(path,report)
        host,replay=build(a)
        report.update(host=str(host),replay_executable=str(replay),stage="teacher");write_json(path,report)
        env=os.environ.copy()
        for key in ("ROOTS_RAX_OPERATION_MEMO_MIB","ROOTS_RAX_PROMPT_MEMO_MIB","ROOTS_RAX_PERSIST_DIR",
                    "ROOTS_RAX_PERSIST_ARCHIVE","ROOTS_RAX_NATIVE_CACHE_TEST_WAIT","ROOTS_RAX_FIXED_PROFILE"):
            env.pop(key,None)
        cache=(a.cache_dir or root/"executables").resolve();cache.mkdir(parents=True,exist_ok=True)
        env.update(ROOTS_RAX_COGNITION_TRACE=str(root/"trace.jsonl"),ROOTS_RAX_COGNITION_VALUES="1",
                   ROOTS_RAX_COGNITION_INTERVENTION=str(root/"intervention.txt"),ROOTS_RAX_NATIVE_CACHE_DIR=str(cache),
                   ROOTS_RAX_NATIVE_CACHE="1")
        plan(root/"intervention.txt","scan")
        # Same transport and request validation as the existing HTTP API,
        # but the compiler owns the native child; no separate service or port.
        sys.path.insert(0,str(ROOT/"native/memory-fabric"))
        from rax_http_backend import RaxDecoder
        decoder=RaxDecoder(SimpleNamespace(exe=host,gguf=model,gpu_layers=a.gpu_layers,context=a.context,
            threads=a.threads,threads_batch=a.threads_batch,selection=a.selection),env=env)
        report["teacher_status"]=decoder.status_data
        if decoder.status_data.get("rax_admitted")=="no":
            raise RuntimeError("teacher RAX admission failed: "+str(decoder.status_data.get("rax_admission_reason","see native startup log")))
        budget=a.max_weight_mib*1024**2
        for skill in a.skills:
            info={};report["skills"][skill]=info;report["stage"]="discover:"+skill;write_json(path,report)
            all_cases=cases(skill,a.pairs,a.seed)
            def observe(c):
                r=capture(decoder,root,c,model,tokens=a.tokens)
                print(f"rax_cognition_scan id={c['id']} correct={correct(r,c)} bindings={len(r['vectors'])}",flush=True)
                return r
            selected,teacher=collect(all_cases,observe,correct,a.pairs,a.max_extra_pairs,a.seed)
            info["curriculum"]=teacher
            info["teacher_correct"]=sum(t["correct"] for t in teacher.values())
            info["teacher_queries"]=sum(t["queries"] for t in teacher.values())
            train,train_s=selected["discovery"];test,test_s=selected["validation"]
            info["retained_discovery_queries"]=len(train)
            info["retained_validation_queries"]=len(test)
            if min(len(train),len(test))<a.min_teacher_pairs*2:
                info["status"]="insufficient_balanced_teacher_pairs";write_json(path,report);continue
            ranked=rank(train,train_s,budget)
            discovery_graph=groups.relations(train_s)
            validation_graph=groups.relations(test_s)
            graph=groups.joint_relations(discovery_graph,validation_graph)
            group_graphs[skill]=graph
            info["observed_graph"]=dict(discovery=discovery_graph,validation=validation_graph,stable=graph)
            selected=groups.expand_candidates(ranked,ranked[:a.max_candidates],discovery_graph,a.max_group_companions)
            info["ranked_bindings"]=ranked;info["selected_bindings"]=[x["binding"] for x in selected]
            info["status"]="testing";write_json(path,report)
            for i,item in enumerate(selected):
                item=dict(item)
                folder=root/"fragments"/skill/f"{i:03d}";folder.mkdir(parents=True)
                item.update(skill=skill,directory=str(folder.relative_to(root)))
                report["fragments"].append(item)
                try:
                    b=item["binding"]
                    require(all(b in s["vectors"] for s in test_s),"held-out binding missing")
                    item["validation_operation"]=frozen_probe(train,train_s,test,test_s,b,"op")
                    item["validation_answer"]=frozen_probe(train,train_s,test,test_s,b,"expected")
                    fixture=candidate(decoder,root,model,test,test_s,item,a.tokens,budget)
                    output=folder/"fixture.json";write_json(output,fixture)
                    pending.append((item,output))
                except (RuntimeError,ValueError,KeyError) as exc:
                    item.update(qualification="candidate_rejected",reason=str(exc))
                    if decoder.proc.poll() is not None:raise
                write_json(folder/"candidate.json",item);write_json(path,report)
            info["status"]="tested" if ranked else "no_supported_candidates"
        report["stage"]="retire_teacher";write_json(path,report)
        decoder.close();decoder=None
        now=model.stat()
        require((now.st_size,now.st_mtime_ns)==(stat.st_size,stat.st_mtime_ns),"source changed while discovering")
        report["stage"]="standalone_replay";write_json(path,report)
        for item,fixture_path in pending:
            try:
                q=qualification(a,root,model,replay,fixture_path,env)
                item.update(q,qualification="projection_replay_qualified" if q["full_projection_replay_qualified"] else "replay_rejected")
                print("rax_cognition_fragment="+item["qualification"]+" binding="+item["binding"],flush=True)
            except (RuntimeError,ValueError,OSError,subprocess.SubprocessError,KeyError) as exc:
                item.update(qualification="replay_rejected",reason=str(exc))
            write_json(fixture_path.parent/"candidate.json",item);write_json(path,report)
        report["qualified_projections"]=sum(f.get("full_projection_replay_qualified",False) for f in report["fragments"])
        report["qualified_native_fragments"]=sum(f.get("native_artifacts_qualified",False) for f in report["fragments"])
        report["stage"]="compose_groups";report["groups"]=[];write_json(path,report)
        for skill,graph in group_graphs.items():
            items=[f for f in report["fragments"] if f["skill"]==skill]
            report["groups"].extend(groups.qualify(root,skill,items,graph,replay,env,
                a.max_group_weight_mib*1024**2,a.max_groups))
            write_json(path,report)
        report["qualified_groups"]=sum(g.get("native_group_qualified",False) for g in report["groups"])
        write_json(root/"catalog.json",dict(schema="roots.rax.fragment-catalog.v1",
            fragments=[f for f in report["fragments"] if f.get("native_artifacts_qualified")],
            groups=[g for g in report["groups"] if g.get("native_group_qualified")],
            admitted_cognitive_programs=0))
        report["stage"]="complete" if report["qualified_projections"] else "no_qualified_projection"
        return 0 if report["qualified_projections"] else 2
    except BaseException as exc:
        report.update(stage="failed",reason=str(exc));raise
    finally:
        if decoder is not None:decoder.close()
        plan(root/"intervention.txt","scan")
        write_json(path,report)
        print("rax_cognition_report="+str(path),flush=True)


def self_test():
    for skill in SKILLS:
        cs=cases(skill,4,17)
        assert len(cs)==16 and len({c["prompt"] for c in cs})==16
        for split in ("discovery","validation"):
            group=[c for c in cs if c["split"]==split]
            for i,c in enumerate(group):
                d=donor_indexes(group,i)
                assert group[d["same_operation_opposite_answer"]]["expected"]!=c["expected"]
                assert group[d["opposite_operation_same_answer"]]["expected"]==c["expected"]
                assert group[d["opposite_operation_same_operands"]]["pair"]==c["pair"]
        group=cs[:8]
        scans=[dict(vectors={"learned":[1.0 if c["op"]==0 else -1.0,0.0]},sites={}) for c in group]
        assert probe(group,scans,"learned","op")["accuracy"]==1
    assert equal([0.1], [struct.unpack("<f",struct.pack("<f",0.1))[0]])
    cs=cases("comparison",4,17)
    scans=[dict(vectors={"learned":[1.0 if c["op"]==0 else -1.0,0.0]}) for c in cs]
    assert frozen_probe(cs[:8],scans[:8],cs[8:],scans[8:],"learned","op")["accuracy"]==1
    from roots_cognition_curriculum import self_test as curriculum_test
    curriculum_test()
    groups.self_test()
    runpy.run_path(str(PACKAGE))["self_test"]()
    print("roots_cognition_self_test=yes")
    return 0


def main(argv=None):
    args=sys.argv[1:] if argv is None else argv
    if args[:1]==["invoke-group"]:
        return groups.invoke(args[1:])
    if args[:1]==["consolidate"]:
        from roots_cognition_consolidate import main as consolidate_main
        return consolidate_main(args[1:])
    if args[:1]==["bridges"]:
        from roots_cognition_bridges import main as bridge_main
        return bridge_main(args[1:],globals())
    if args[:1]==["compose-bridges"]:
        from roots_cognition_mixed import main as mixed_main
        return mixed_main(args[1:],globals())
    if args[:1]==["compose-routed"]:
        from roots_cognition_routed import main as routed_main
        return routed_main(args[1:],globals())
    if args[:1]==["link-routed"]:
        from roots_cognition_routed_chain import main as chain_main
        return chain_main(args[1:],globals())
    if args[:1]==["merge-executables"]:
        from roots_cognition_library import merge
        return merge(args[1:],globals())
    if args[:1]==["invoke-executable"]:
        from roots_cognition_library import invoke
        return invoke(args[1:],globals())
    if args[:1]==["test-executable"]:
        from roots_cognition_library import smoke
        return smoke(args[1:],globals())
    if args[:1]==["learn-cognition"]:
        from roots_cognition_learn import learn
        return learn(args[1:],globals())
    if args[:1]==["adapt-activation"]:
        from roots_cognition_learn import adapt
        return adapt(args[1:],globals())
    if args[:1]==["ask-cognition"]:
        from roots_cognition_learn import ask
        return ask(args[1:],globals())
    if args[:1]==["diagnose-cognition"]:
        from roots_cognition_diagnose import main as diagnose_main
        return diagnose_main(args[1:],globals())
    if args[:1]==["refine-cognition"]:
        from roots_cognition_refine import main as refine_main
        return refine_main(args[1:],globals())
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=P,nargs="?");p.add_argument("--out",type=P)
    p.add_argument("--skills",default="comparison",help="comma separated: "+",".join(SKILLS))
    p.add_argument("--pairs",type=int,default=4,help="balanced operand pairs in each of discovery and validation")
    p.add_argument("--max-extra-pairs",type=int,default=8,help="additional attempts per orientation per split")
    p.add_argument("--min-teacher-pairs",type=int,default=2,help="minimum balanced complete pairs per split")
    p.add_argument("--max-candidates",type=int,default=2);p.add_argument("--max-weight-mib",type=int,default=256)
    p.add_argument("--max-group-companions",type=int,default=2)
    p.add_argument("--max-group-weight-mib",type=int,default=448)
    p.add_argument("--max-groups",type=int,default=4,help="group attempts per skill")
    p.add_argument("--seed",type=int,default=20261215)
    p.add_argument("--host-build",type=P,default=ROOT/"build/rax-live");p.add_argument("--host-exe",type=P)
    p.add_argument("--replay-build",type=P,default=ROOT/"build/rax-cognition-replay")
    p.add_argument("--llama-source",type=P);p.add_argument("--cuda-arch")
    p.add_argument("--cache-dir",type=P)
    p.add_argument("--gpu-layers",type=int,default=256);p.add_argument("--context",type=int,default=512)
    p.add_argument("--threads",type=int,default=20);p.add_argument("--threads-batch",type=int,default=24)
    p.add_argument("--tokens",type=int,default=8);p.add_argument("--selection",default="gpu@auto+elastic+workers")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args(argv)
    if a.self_test:return self_test()
    a.skills=a.skills.split(",")
    if (not a.model or not a.out or not a.skills or set(a.skills)-set(SKILLS) or len(a.skills)!=len(set(a.skills))
        or not 4<=a.pairs<=32 or a.pairs%2 or not 0<=a.max_extra_pairs<=32
        or not 2<=a.min_teacher_pairs<=a.pairs or a.min_teacher_pairs%2 or not 1<=a.max_candidates<=16
        or not 0<=a.max_group_companions<=8 or not 0<=a.max_groups<=16 or not 1<=a.max_group_weight_mib<=480
        or not 1<=a.max_weight_mib<=512 or not 1<=a.gpu_layers<=256 or not 128<=a.context<=8192
        or not 1<=a.tokens<=64 or not 1<=a.threads<=128 or not 1<=a.threads_batch<=128):
        p.error("invalid model or discovery bounds")
    return run(a)


if __name__=="__main__":
    try:sys.exit(main())
    except (RuntimeError,ValueError,OSError,KeyError,subprocess.SubprocessError) as e:
        print("roots-cognition: "+str(e),file=sys.stderr);sys.exit(1)
