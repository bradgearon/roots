"""Re-extract task-relevant executable blocks from a completed diagnostic.

The old held-out results are development evidence once used for selection.
This command never admits reasoning and never loads the teacher for capture.
It reads original GGUF tensor extents only, then runs standalone qualification.
"""
import argparse
import json
import pathlib

from roots_cognition_library import add_build_args,read_json

P=pathlib.Path

def need(ok,msg):
    if not ok:raise ValueError(msg)

def choose(section,suffix,override=None):
    rows=[r for r in section["frozen_heldout_results"] if r["binding"].endswith(suffix)]
    if override is not None:
        rows=[r for r in rows if r["binding"]==override]
    need(rows,"no compatible diagnostic candidate")
    # This is a development choice: both old splits have been seen.
    def key(r):
        h=r["heldout"];d=r["discovery_leave_pair_out"]
        return (-h["complete_correct_pairs"],-h["correct"],-d["complete_correct_pairs"],
                -d["correct"],r["binding"])
    return sorted(rows,key=key)[0]

def main(argv,api):
    from roots_cognition_mixed import main as mixed
    from roots_cognition_routed import main as routed
    from roots_cognition_routed_chain import main as link
    from roots_cognition_library import merge
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=P,required=True)
    p.add_argument("--diagnostic",type=P,required=True)
    p.add_argument("--spark",type=P,required=True);p.add_argument("--gemma",type=P,required=True)
    p.add_argument("--out",type=P,required=True)
    p.add_argument("--source-binding");p.add_argument("--target-binding")
    add_build_args(p,api);a=p.parse_args(argv)
    run=a.run.resolve(strict=True);diagnostic=a.diagnostic.resolve(strict=True)
    original=read_json(run/"learning-report.json");diag=read_json(diagnostic)
    need(original["schema"]=="roots.rax.learned-cognition-report.v1" and
        diag["schema"]=="roots.rax.cognition-diagnostic.v1" and diag["stage"]=="complete",
        "completed learning and diagnostic reports required")
    need(P(diag["source_run"]).resolve()==run,"diagnostic belongs to another run")
    spark=a.spark.resolve(strict=True);gemma=a.gemma.resolve(strict=True)
    need(spark.name==original["source"]["model"] and gemma.name==original["target"]["model"],
        "source teacher identity differs")
    s=choose(diag["spark_sites"],".ffn_down.weight",a.source_binding)
    g=choose(diag["gemma_sites"],".ffn_gate_up_exps.weight",a.target_binding)
    src=s["binding"];dst=g["binding"]
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    need(not any(out.iterdir()),"use fresh refinement directory")
    report=dict(schema="roots.rax.cognition-refinement.v1",stage="select",
        source_run=str(run),diagnostic=str(diagnostic),
        source_candidate=s,target_candidate=g,old_evaluation_is_development=True,
        excluded_curriculum=str(run/"curriculum.json"),teacher_model_loaded=False,
        admitted_cognitive_programs=0)
    def save():api["write_json"](out/"refinement-report.json",report)
    save()
    try:
        host,replay=api["build"](a)
        common=["--host-exe",str(host),"--host-build",str(a.host_build),
            "--replay-build",str(a.replay_build)]
        if a.llama_source:common+=["--llama-source",str(a.llama_source)]
        if a.cuda_arch:common+=["--cuda-arch",a.cuda_arch]
        spark_run=P(original["source_capture"]).resolve(strict=True)
        gemma_run=P(original["target_capture"]).resolve(strict=True)
        report["stage"]="source_extract";save()
        print("rax_cognition_refine_source="+src,flush=True)
        sm=out/"spark-mixed"
        mixed(["--run",str(spark_run),"--model",str(spark),"--out",str(sm),
            "--match",src,"--max-chains","1","--no-recapture"]+common,api)
        sc=read_json(sm/"catalog.json")
        need(len(sc["groups"])==1 and src in sc["groups"][0]["bindings"],"selected dense chain not native-qualified")
        report["stage"]="target_extract";save()
        print("rax_cognition_refine_target="+dst,flush=True)
        gr=out/"gemma-routed"
        routed(["--run",str(gemma_run),"--model",str(gemma),"--out",str(gr),
            "--match",dst,"--max-pairs","1","--no-recapture"]+common,api)
        rr=read_json(gr/"routed-report.json")
        need(any(q["up"]==dst and q["both_native_replay_qualified"] for q in rr["pairs"]),
            "selected routed pair not native-qualified")
        report["stage"]="target_link";save()
        gc=out/"gemma-chain"
        link(["--run",str(gr),"--out",str(gc),"--max-pairs","1"]+common,api)
        gcat=read_json(gc/"catalog.json")
        need(len(gcat["groups"])==1 and gcat["groups"][0]["up"]==dst,"selected routed chain not native-qualified")
        report["stage"]="merge";save()
        lib=out/"library"
        merge(["--catalog",str(sm/"catalog.json"),"--catalog",str(gc/"catalog.json"),
            "--out",str(lib)]+common,api)
        programs=read_json(lib/"catalog.json")["programs"]
        need(len(programs)==2,"both selected programs must qualify")
        source=[x for x in programs if src in x["bindings"]]
        target=[x for x in programs if dst in x["bindings"]]
        need(len(source)==len(target)==1,"merged binding identity")
        report.update(stage="complete",catalog=str(lib/"catalog.json"),source_id=source[0]["id"],
            target_id=target[0]["id"],qualified_activation_programs=2)
        print("rax_cognition_refine=yes source="+source[0]["id"]+" target="+target[0]["id"],flush=True)
        return 0
    except BaseException as e:
        report.update(stage="failed",reason=str(e));raise
    finally:
        save();print("rax_cognition_refinement_report="+str(out/"refinement-report.json"),flush=True)

def self_test():
    def row(name,h,d):
        return dict(binding=name,heldout=dict(correct=h,complete_correct_pairs=h//2),
            discovery_leave_pair_out=dict(correct=d,complete_correct_pairs=d//2))
    sec={"frozen_heldout_results":[row("blk.0.ffn_down.weight",8,3),row("blk.19.ffn_down.weight",12,13),
        row("blk.20.ffn_down.weight",10,13),row("blk.22.attn_gate.weight",16,16)]}
    assert choose(sec,".ffn_down.weight")["binding"]=="blk.19.ffn_down.weight"
    assert choose(sec,".ffn_down.weight","blk.20.ffn_down.weight")["binding"]=="blk.20.ffn_down.weight"
    print("roots_cognition_refinement_self_test=yes")
if __name__=="__main__":self_test()
