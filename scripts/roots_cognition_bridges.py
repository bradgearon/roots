"""Capture actual bridge operations and replay them on the existing CUDA backend.

A normal scan is the control. Singleton scheduler windows can change fusion;
compare the complete admitted inputs, routing, answer and first logits before
interpreting the bridge archive. No independently cognitive program is admitted.
"""
import argparse
import collections
import gzip
import shutil
import tempfile
import json
import os
import pathlib
import struct
import subprocess
import sys
from types import SimpleNamespace

P=pathlib.Path


def need(ok,msg):
    if not ok:raise RuntimeError(msg)


# The old reports predate capture_options. These are the original bridge
# driver's defaults, not inferred settings from the model or replay outputs.
CAPTURE_DEFAULTS=dict(gpu_layers=256,context=512,threads=20,threads_batch=24,
    selection="gpu@auto+elastic+workers",tokens=8,seed=20261216,capture_mode="auto",routed_capture="off")


def original_cases(report,model):
    need(report.get("schema")=="roots.rax.cognition.bridge-report.v1","unsupported source bridge report")
    recorded=pathlib.PureWindowsPath(report["model"]).name
    need(recorded==model.name,"source bridge report model differs from selected GGUF")
    cases=[row["case"] for row in report["cases"]]
    # Explicit paired training curricula may contain more than the ordinary
    # four-query probe. Bound the journal and never implicitly generate extras.
    need(1<=len(cases)<=128,"source bridge case count")
    need(all(isinstance(c,dict) and isinstance(c.get("id"),str) and c["id"]
        and isinstance(c.get("prompt"),str) and 0<len(c["prompt"])<=65536
        and c.get("expected") in ("A","B") for c in cases),"invalid recorded bridge case")
    need(len({c["id"] for c in cases})==len(cases),"duplicate recorded bridge case ID")
    return cases


def capture_options(report):
    recorded=report.get("capture_options",{})
    need(isinstance(recorded,dict),"invalid recorded capture settings")
    return {k:recorded.get(k,v) for k,v in CAPTURE_DEFAULTS.items()}


def archive_trace(root):
    """Losslessly preserve all trace records and uncompressed journal offsets."""
    source=root/"trace.jsonl"
    if not source.is_file():return None
    dest=root/"trace.jsonl.gz";tmp=root/"trace.jsonl.gz.tmp"
    try:
        with source.open("rb") as inp,gzip.open(tmp,"wb",compresslevel=3) as out:
            shutil.copyfileobj(inp,out,1024*1024)
        os.replace(tmp,dest)
    finally:
        if tmp.exists():tmp.unlink()
    return dict(path=dest.name,bytes=dest.stat().st_size,uncompressed_bytes=source.stat().st_size)


def compare(base,observed):
    a,b=base["vectors"],observed["vectors"]
    common=set(a)&set(b)
    changed=[k for k in sorted(common) if len(a[k])!=len(b[k]) or
             struct.pack(f"<{len(a[k])}f",*a[k])!=struct.pack(f"<{len(b[k])}f",*b[k])]
    routes=[k for k in sorted(set(base["sites"])&set(observed["sites"]))
            if base["sites"][k].get("expert_ids")!=observed["sites"][k].get("expert_ids")]
    result=dict(answer_equal=base["answer"]==observed["answer"],logits_equal=base["logits"]==observed["logits"],
        common_projection_inputs=len(common),missing_inputs=sorted(set(a)-set(b)),
        additional_inputs=sorted(set(b)-set(a)),changed_inputs=changed,changed_routes=routes)
    result["baseline_preserved"]=bool(common) and result["answer_equal"] and result["logits_equal"] and not any(
        result[k] for k in ("missing_inputs","changed_inputs","changed_routes"))
    result["exact"]=result["baseline_preserved"] and not result["additional_inputs"]
    result["coverage_expanded"]=result["baseline_preserved"] and bool(result["additional_inputs"])
    return result


def parse_replay(log,expected):
    def fields(line):return dict(x.split("=",1) for x in line.split() if "=" in x)
    rows=[fields(l) for l in log.splitlines() if l.startswith("rax_cognition_bridge_case=")]
    summary=[fields(l) for l in log.splitlines() if l.startswith("rax_cognition_bridge_replay=")]
    ops=collections.defaultdict(lambda:dict(records=0,exact_records=0,coordinates=0,exact_coordinates=0))
    for row in rows:
        n,total=map(int,row["exact"].split("/"))
        need(0<=n<=total and total>0,"invalid bridge replay coordinate count")
        item=ops[row["op"]];item["records"]+=1;item["exact_records"]+=int(n==total)
        item["coordinates"]+=total;item["exact_coordinates"]+=n
    complete=(len(rows)==expected and len(summary)==1 and
              int(summary[0]["records"])==expected and summary[0]["model_loaded"]=="no")
    exact=complete and summary[0]["rax_cognition_bridge_replay"]=="yes" and all(
        x["records"]==x["exact_records"] for x in ops.values())
    return dict(complete=complete,exact=exact,operations=dict(ops),summary=summary[-1] if summary else {},records=rows)


def links(rows,sites):
    # Slot relationships within a single token are evidence of symbolic
    # adjacency, not proof of complete dataflow or immutable buffer contents.
    inputs={e["input_slot"]:k for k,e in sites.items() if e.get("input_slot")}
    outputs={e["output_slot"]:k for k,e in sites.items() if e.get("output_slot")}
    return [dict(op=r["op"],output_slot=int(r["slot"]),
        input_from_projection=[outputs[int(i)] for i in r["inputs"].split(",") if int(i) in outputs],
        output_to_projection=inputs.get(int(r["slot"])),
        exact=r["exact"].split("/")[0]==r["exact"].split("/")[1])
        for r in rows if int(r["slot"]) in inputs or any(int(i) in outputs for i in r["inputs"].split(","))]


def main(argv,api):
    root_dir=api["ROOT"]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=P);p.add_argument("--out",type=P,required=True)
    p.add_argument("--skill",choices=api["SKILLS"],default="comparison")
    p.add_argument("--queries",type=int,default=4);p.add_argument("--seed",type=int,default=20261216)
    p.add_argument("--cases-from",type=P,help="recapture exact questions from an earlier bridge-report.json")
    p.add_argument("--match",default="",help="optional tensor-name substring; empty captures all eligible ops")
    p.add_argument("--routed-capture",choices=("off","on"),default="off",
        help="capture full routed operands, outputs, and expert IDs at actual dispatch")
    p.add_argument("--capture-mode",choices=("auto","native","split"),default="auto",
        help="auto preserves mapped MoE windows; dense retains the existing split capture")
    p.add_argument("--host-build",type=P,default=root_dir/"build/rax-live");p.add_argument("--host-exe",type=P)
    p.add_argument("--replay-build",type=P,default=root_dir/"build/rax-cognition-replay")
    p.add_argument("--llama-source",type=P);p.add_argument("--cuda-arch");p.add_argument("--cache-dir",type=P)
    p.add_argument("--gpu-layers",type=int,default=256);p.add_argument("--context",type=int,default=512)
    p.add_argument("--threads",type=int,default=20);p.add_argument("--threads-batch",type=int,default=24)
    p.add_argument("--selection",default="gpu@auto+elastic+workers");p.add_argument("--tokens",type=int,default=8)
    a=p.parse_args(argv)
    if not (1<=a.queries<=16 and 1<=a.tokens<=64 and 1<=a.gpu_layers<=256 and
            128<=a.context<=8192 and 1<=a.threads<=128 and 1<=a.threads_batch<=128):
        p.error("invalid bridge research bounds")
    model=a.model.resolve(strict=True)
    if a.cases_from:
        original=json.loads(a.cases_from.read_text(encoding="utf-8"))
        selected=original_cases(original,model)
        a.skill=original.get("skill",a.skill);a.match=original.get("match",a.match)
        need(a.skill in api["SKILLS"] and isinstance(a.match,str),"invalid source bridge skill or match")
    else:
        selected=api["cases"](a.skill,4,a.seed)[:a.queries]
    root=a.out.resolve();root.mkdir(parents=True,exist_ok=True)
    need(not any(root.iterdir()),"use a fresh bridge run directory")
    folder=root/"archives";folder.mkdir()
    report=dict(schema="roots.rax.cognition.bridge-report.v1",model=str(model),stage="build",
        skill=a.skill,match=a.match,cases=[],admitted_cognitive_programs=0,
        capture_options={k:getattr(a,k) for k in CAPTURE_DEFAULTS},
        cases_from=str(a.cases_from.resolve()) if a.cases_from else None,
        limitations=["Only backed contiguous FP32 stock operations are captured.",
            "Independent replay uses the existing GGML CUDA backend, not a newly compiled RAX kernel.",
            "Captured scheduler windows can change normal model computation; exact baseline controls are required.",
            "Slot adjacency is observational; no complete bridge chain or cognitive task is admitted."])
    report_path=root/"bridge-report.json"
    def persist():api["write_json"](report_path,report)
    persist();decoder=None;pending=[]
    try:
        host,replay=api["build"](a)
        report["host_exe"]=str(host);report["replay_exe"]=str(replay)
        env=os.environ.copy()
        for key in ("ROOTS_RAX_OPERATION_MEMO_MIB","ROOTS_RAX_PROMPT_MEMO_MIB","ROOTS_RAX_PERSIST_DIR",
                    "ROOTS_RAX_PERSIST_ARCHIVE","ROOTS_RAX_NATIVE_CACHE_TEST_WAIT","ROOTS_RAX_FIXED_PROFILE"):
            env.pop(key,None)
        cache=(a.cache_dir or root/"executables").resolve();cache.mkdir(parents=True,exist_ok=True)
        env.update(ROOTS_RAX_COGNITION_TRACE=str(root/"trace.jsonl"),ROOTS_RAX_COGNITION_VALUES="1",
            ROOTS_RAX_COGNITION_INTERVENTION=str(root/"intervention.txt"),ROOTS_RAX_COGNITION_BRIDGE_DIR=str(folder),
            ROOTS_RAX_COGNITION_BRIDGE_MATCH=a.match,ROOTS_RAX_COGNITION_BRIDGE_MODE=a.capture_mode,
            ROOTS_RAX_COGNITION_ROUTED_CAPTURE=a.routed_capture,
            ROOTS_RAX_NATIVE_CACHE_DIR=str(cache),ROOTS_RAX_NATIVE_CACHE="1")
        api["plan"](root/"intervention.txt","scan")
        sys.path.insert(0,str(root_dir/"native/memory-fabric"))
        from rax_http_backend import RaxDecoder
        decoder=RaxDecoder(SimpleNamespace(exe=host,gguf=model,gpu_layers=a.gpu_layers,context=a.context,
            threads=a.threads,threads_batch=a.threads_batch,selection=a.selection),env=env)
        report.update(stage="capture",teacher_status=decoder.status_data);persist()
        for case in selected:
            row=dict(case=case,qualified=False);report["cases"].append(row)
            try:
                baseline=api["capture"](decoder,root,case,model,tokens=a.tokens)
                observed=api["capture"](decoder,root,case,model,tokens=a.tokens,bridge=True)
                row["normal_scan_parity"]=compare(baseline,observed)
                row["baseline_answer"]=baseline["answer"];row["capture_answer"]=observed["answer"]
                row["teacher_correct"]=api["correct"](baseline,case)
                v=observed["intervention"]
                name=v["bridge_file"];count=v["bridge_records"]
                need(name and P(name).name==name and name.endswith(".rxb") and count>0,"no eligible bridge archive captured")
                path=folder/name
                need(path.is_file() and path.stat().st_size==v["bridge_bytes"],"bridge archive extent mismatch")
                row.update(archive=str(path.relative_to(root)),records=count,skips=v["bridge_budget_skips"],bytes=v["bridge_bytes"])
                row["routed_boundary_count"]=len(v.get("routed_boundaries",[]))
                row["routed_boundary_skips"]=v.get("routed_capture_skips",0)
                row["routed_boundary_bytes"]=v.get("routed_capture_bytes",0)
                pending.append((row,path,observed["sites"]))
            except (RuntimeError,ValueError,KeyError,OSError) as e:
                row["reason"]=str(e)
                if decoder.proc.poll() is not None:raise
            persist()
            print("rax_cognition_bridge_capture="+str(row.get("records",0))+" case="+case["id"]
                  +" baseline_exact="+str(row.get("normal_scan_parity",{}).get("exact",False))
                  +" baseline_preserved="+str(row.get("normal_scan_parity",{}).get("baseline_preserved",False))
                  +" capture_mode="+a.capture_mode,flush=True)
        decoder.close();decoder=None
        report["stage"]="archive_trace";persist()
        try:
            report["trace_archive"]=archive_trace(root)
        except OSError as e:
            # Keep the full original evidence if the extra compressed copy fails.
            report["trace_archive_error"]=str(e)
        report["stage"]="standalone_replay";persist()
        for row,path,sites in pending:
            proc=subprocess.run([str(host),"--replay-bridges",str(path)],env=env,
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",timeout=900)
            path.with_suffix(".log").write_text(proc.stdout,encoding="utf-8")
            result=parse_replay(proc.stdout,row["records"])
            row["projection_adjacency"]=links(result.pop("records"),sites)
            row["replay"]=result
            row["qualified"]=proc.returncode==0 and result["exact"] and row["normal_scan_parity"]["baseline_preserved"]
            persist()
            print("rax_cognition_bridge_archive_qualified="+("yes" if row["qualified"] else "no")
                  +" records="+str(row["records"]),flush=True)
        report["qualified_archives"]=sum(r["qualified"] for r in report["cases"])
        report["qualified_records"]=sum(r.get("records",0) for r in report["cases"] if r["qualified"])
        report["stage"]="complete" if report["qualified_archives"] else "no_qualified_archive"
        return 0 if report["qualified_archives"] else 2
    except BaseException as e:
        report.update(stage="failed",reason=str(e));raise
    finally:
        if decoder is not None:decoder.close()
        api["plan"](root/"intervention.txt","scan")
        persist()
        print("rax_cognition_bridge_report="+str(report_path),flush=True)


def self_test():
    x=dict(answer="A",logits=[{"token":1,"logit":2.0}],vectors={"x":[1.,2.]},
           sites={"x":{"expert_ids":[1],"input_slot":3,"output_slot":1}})
    assert compare(x,x)["exact"]
    assert not compare(x,dict(x,vectors={"x":[1.,3.]}))["baseline_preserved"]
    expanded=compare(x,dict(x,vectors={"x":[1.,2.],"y":[3.,4.]},
        sites=dict(x["sites"],y={"input_slot":3,"output_slot":4})))
    assert expanded["baseline_preserved"] and expanded["coverage_expanded"] and not expanded["exact"]
    log=("rax_cognition_bridge_case=0 slot=3 op=MUL inputs=1,2 exact=2/2 max_abs=0\n"
         "rax_cognition_bridge_replay=yes records=1 exact_records=1 exact_coordinates=2/2 backend=existing_ggml_cuda model_loaded=no admitted_cognitive_programs=0\n")
    parsed=parse_replay(log,1);assert parsed["exact"] and parsed["operations"]["MUL"]["coordinates"]==2
    edge=links(parsed["records"],x["sites"])[0]
    assert edge["input_from_projection"]==["x"] and edge["output_to_projection"]=="x"
    assert not parse_replay(log,2)["complete"]
    report=dict(schema="roots.rax.cognition.bridge-report.v1",model=r"R:\models\teacher.gguf",
        cases=[dict(case=dict(id="one",prompt="Original prompt",expected="A"))])
    assert original_cases(report,P("teacher.gguf"))[0]["prompt"]=="Original prompt"
    assert capture_options(report)==CAPTURE_DEFAULTS
    report["capture_options"]={"gpu_layers":30}
    assert capture_options(report)["gpu_layers"]==30 and capture_options(report)["context"]==512
    try:original_cases(report,P("different.gguf"))
    except RuntimeError:pass
    else:raise AssertionError("accepted different teacher")
    with tempfile.TemporaryDirectory() as temp:
        root=P(temp);raw=b'{"one":1}\n{"two":2}\n'
        (root/"trace.jsonl").write_bytes(raw)
        receipt=archive_trace(root)
        assert receipt["uncompressed_bytes"]==len(raw)
        with gzip.open(root/receipt["path"],"rb") as f:
            f.seek(raw.index(b'{"two"'));assert f.readline()==b'{"two":2}\n'
        assert (root/"trace.jsonl").read_bytes()==raw
    print("roots_cognition_bridge_driver_self_test=yes")


if __name__=="__main__":self_test()
