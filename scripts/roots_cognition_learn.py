"""Learn and test an explicit Spark-output -> Gemma-input interface.

Two local teachers are used sequentially for aligned discovery and held-out
reference data. All predicted activation paths and the final text test run
after both teachers exit. A failed experiment remains inspectable but does not
enter the qualified executable library. No task solver is hand-coded.
"""
import argparse
import json
import os
import pathlib
import struct
import subprocess
import tempfile
from types import SimpleNamespace

from roots_cognition_adapter import (np,need,fp32,text_features,fit,apply,route_labels,
    select_ids,target_records,route_recall,sse,ratio,feature_scale,combine,score,full_pairs,
    store_maps,read_maps,TEXT_DIM,TEXT_FEATURES,text_feature_dim)
from roots_cognition_curriculum import matched_comparison
from roots_cognition_library import (SCHEMA,read_json,check_program,extent,qualified_batch,add_build_args,file_sha)
from roots_cognition_mixed import iter_run,candidates
from roots_cognition_routed import validate_item
from roots_cognition_routed_chain import view_contract

P=pathlib.Path
CAP=512*1024**2

def select_program(catalog,model,kind,id=None):
    found=[g for g in catalog["programs"] if g["kind"]==kind and
        g["model"]==model and (id is None or g["id"]==id)]
    need(found,"no qualified "+kind+" program for "+model)
    # Prefer the widest available expert inventory, then stable ID ordering.
    return sorted(found,key=lambda g:(-len(g["inputs"][0].get("allowed_ids",[])),g["id"]))[0]

def contract(g):
    return {k:g[k] for k in ("id","kind","model","bindings","package_sha256",
        "inputs","output","input_record_bytes","output_record_bytes","mode")}

def dimensions(source,target):
    need(source["kind"]=="dense_mixed" and target["kind"]=="routed_chain" and
        all(p["dtype"]=="float32" for p in source["inputs"]),"source contract")
    a,b=target["inputs"]
    need(a["dtype"]=="int32" and b["dtype"]=="float32" and len(a["shape"])==len(b["shape"])==1,
         "target routed contract")
    slots=a["shape"][0];allowed=sorted(a["allowed_ids"])
    need(len(set(allowed))==len(allowed) and len(allowed)>=slots and
        target["output"]["shape"][0]==slots,"target expert inventory")
    n=source["input_record_bytes"]//4
    h=source["output_record_bytes"]//4
    k=b["shape"][0];y=target["output_record_bytes"]//4
    need(y%slots==0 and target["input_record_bytes"]==4*(slots+k),"target extent")
    return n,h,k,y,slots,allowed

def runtime_env(root):
    return dict(os.environ,ROOTS_RAX_NATIVE_CACHE_DIR=str(root/"executables"),
        ROOTS_RAX_NATIVE_CACHE="1",ROOTS_RAX_NATIVE_CACHE_TEST_WAIT="1")

def execute(host,root,g,raw,folder,env):
    data,receipt=qualified_batch(host,root,g,raw,folder,env)
    return fp32(data).reshape(receipt["requested_records"],g["output_record_bytes"]//4),data

def capture_run(a,api,host,model,cases,directory,mode,reuse=None):
    if reuse:
        root=reuse.resolve(strict=True)
    else:
        from roots_cognition_bridges import main as bridge_main
        source=directory.parent/(directory.name+"-curriculum.json")
        api["write_json"](source,dict(schema="roots.rax.cognition.bridge-report.v1",
            model=str(model),skill=a.skill,match="",cases=[dict(case=c) for c in cases]))
        args=[str(model),"--out",str(directory),"--cases-from",str(source),
            "--capture-mode",mode,"--routed-capture","on" if mode=="native" else "off",
            "--host-exe",str(host),"--host-build",str(a.host_build),"--replay-build",str(a.replay_build),
            "--cache-dir",str(a.catalog.resolve().parent/"executables"),"--gpu-layers",str(a.gpu_layers),
            "--context",str(a.context),"--threads",str(a.threads),"--threads-batch",str(a.threads_batch),
            "--selection",a.selection,"--tokens",str(a.tokens)]
        if a.cuda_arch:args.extend(["--cuda-arch",a.cuda_arch])
        if a.llama_source:args.extend(["--llama-source",str(a.llama_source)])
        bridge_main(args,api);root=directory
    report=read_json(root/"bridge-report.json")
    expected=json.loads(json.dumps(cases))
    need([x["case"] for x in report["cases"]]==expected,"reused capture curriculum differs")
    return root

def source_record(item,g):
    found=candidates(item)
    c=found[tuple(g["bindings"])]
    parts=[]
    for p in g["inputs"]:
        i=int(p["name"].removeprefix("input-"))
        t=c["roots"][i]
        need(list(t.shape)==p["shape"] and len(t.raw)==extent(p["shape"]),"source activation contract")
        parts.append(t.raw)
    raw=b"".join(parts);result=c["nodes"][-1]["expected"]
    need(len(raw)==g["input_record_bytes"] and len(result)==g["output_record_bytes"],"source record extent")
    return dict(input=raw,output=result,answer=item["observed"]["answer"])

def target_record(item,g,pkg):
    rows=validate_item(item);up,down=(rows[b] for b in g["bindings"])
    graph={x["slot"]:x for x in item["observed"]["intervention"]["graph_nodes"]}
    c=view_contract(up,down,graph)
    with pkg.open("rb") as f:magic=f.read(8);variant,gate,uv=struct.unpack("<I2Q",f.read(20))
    need(magic==b"RAXCHN01" and [gate,uv]==c["offsets"] and variant in c["activation_candidates"],
        "target GLU contract differs")
    ids=up["expert_ids"]
    need(len(ids)==len(set(ids))==g["inputs"][0]["shape"][0] and
        len(up["input"])==g["inputs"][1]["shape"][0] and
        len(down["output"])*4==g["output_record_bytes"],"target record extent")
    return dict(input=np.asarray(up["input"],dtype="<f4"),ids=ids,
        output=np.asarray(down["output"],dtype="<f4"),answer=item["observed"]["answer"])

def extract(root,model,api,fn):
    records={};rejected=[]
    for item,error in iter_run(root,model,api):
        if error is not None:rejected.append(error);continue
        try:records[item["id"]]=fn(item)
        except (OSError,ValueError,RuntimeError,KeyError,IndexError,struct.error) as exc:
            rejected.append(dict(id=item["id"],reason=str(exc)))
    return records,rejected

def transfer_quality(predicted,control,shuffled,actual,ids,oracle,slots):
    err=base=perm=0.;matched=0
    for p,c,s,truth,pid,t in zip(predicted,control,shuffled,actual,ids,oracle):
        p=p.reshape(slots,-1);c=c.reshape(slots,-1);s=s.reshape(slots,-1);t=t.reshape(slots,-1)
        index={int(e):j for j,e in enumerate(truth)}
        for i,e in enumerate(pid):
            if int(e) not in index:continue
            y=t[index[int(e)]];matched+=1
            err+=sse(p[i],y);base+=sse(c[i],y);perm+=sse(s[i],y)
    return dict(matched_slots=matched,total_slots=len(ids)*slots,
        relative_error_to_mean=ratio(err,base),relative_error_to_shuffled=ratio(err,perm))

def less(value,bound):return value is not None and value<bound

def learn(argv,api):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog",type=P,required=True);p.add_argument("--spark",type=P,required=True)
    p.add_argument("--gemma",type=P,required=True);p.add_argument("--out",type=P,required=True)
    p.add_argument("--source-id");p.add_argument("--target-id")
    p.add_argument("--skill",choices=api["SKILLS"],default="comparison")
    p.add_argument("--pairs",type=int,default=8);p.add_argument("--seed",type=int,default=20261229)
    p.add_argument("--curriculum",choices=("original","matched-v2"),default="original")
    p.add_argument("--exclude-curriculum",type=P,action="append",default=[],
        help="prior development curricula; no operand pair or prompt may be reused")
    p.add_argument("--text-features",choices=TEXT_FEATURES,default="bag-v1")
    p.add_argument("--reuse-spark-run",type=P);p.add_argument("--reuse-gemma-run",type=P)
    p.add_argument("--gpu-layers",type=int,default=256);p.add_argument("--context",type=int,default=512)
    p.add_argument("--threads",type=int,default=20);p.add_argument("--threads-batch",type=int,default=24)
    p.add_argument("--tokens",type=int,default=8);p.add_argument("--selection",default="gpu@auto+elastic+workers")
    add_build_args(p,api);a=p.parse_args(argv)
    need(8<=a.pairs<=32,"use 8..32 operand pairs per split")
    a.catalog=a.catalog.resolve(strict=True);root=a.catalog.parent
    catalog=read_json(a.catalog);need(catalog["schema"]==SCHEMA,"unsupported library")
    a.spark=a.spark.resolve(strict=True);a.gemma=a.gemma.resolve(strict=True)
    need(a.spark!=a.gemma,"source and target teachers must differ")
    source=select_program(catalog,a.spark.name,"dense_mixed",a.source_id)
    target=select_program(catalog,a.gemma.name,"routed_chain",a.target_id)
    check_program(root,source);target_pkg=check_program(root,target)
    n,h,k,y,slots,allowed=dimensions(source,target)
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);need(not any(out.iterdir()),"use fresh learning directory")
    report=dict(schema="roots.rax.learned-cognition-report.v1",stage="capture",
        source=contract(source),target=contract(target),skill=a.skill,seed=a.seed,pairs=a.pairs,
        curriculum=a.curriculum,text_features=a.text_features,excluded_curricula=[str(x) for x in a.exclude_curriculum],
        qualified_cross_model_adapter=False,qualified_bounded_text=False,admitted_cognitive_programs=0,
        limitations=["Sparse target inventory; router predicts only installed experts.",
            "Learned CPU FP32 adapters surround existing native RAX programs.",
            "The readout is bounded A/B classification, not general language generation or proof of reasoning."])
    def save():api["write_json"](out/"learning-report.json",report)
    save()
    try:
        host=a.host_exe.resolve(strict=True) if a.host_exe else api["build"](a)[0]
        env=runtime_env(root)
        excluded=[]
        for path in a.exclude_curriculum:
            prior=read_json(path)
            need(isinstance(prior,list) and len(prior)<=128,"excluded curriculum extent")
            excluded.extend(prior)
        if a.curriculum=="matched-v2":
            need(a.skill=="comparison","matched-v2 currently supports comparison")
            cases=matched_comparison(a.pairs,a.seed,excluded)
        else:cases=api["cases"](a.skill,a.pairs,a.seed)
        need(not {tuple(c["operand_key"]) for c in cases}&{tuple(c["operand_key"]) for c in excluded}
            and not {c["prompt"] for c in cases}&{c["prompt"] for c in excluded},
            "curriculum overlaps prior development; use a fresh seed or matched-v2")
        need(len(cases)==4*a.pairs and len({c["id"] for c in cases})==len(cases),"curriculum extent")
        train=[i for i,c in enumerate(cases) if c["split"]=="discovery"]
        test=[i for i,c in enumerate(cases) if c["split"]=="validation"]
        # Never reuse an operand pair or exact prompt across splits.
        need(len(train)==len(test)==2*a.pairs and
            not {tuple(cases[i]["operand_key"]) for i in train}&{tuple(cases[i]["operand_key"]) for i in test} and
            not {cases[i]["prompt"] for i in train}&{cases[i]["prompt"] for i in test},"train/test overlap")
        api["write_json"](out/"curriculum.json",cases)
        spark_root=capture_run(a,api,host,a.spark,cases,out/"spark-capture","split",a.reuse_spark_run)
        src,src_bad=extract(spark_root,a.spark,api,lambda item:source_record(item,source))
        report.update(source_capture=str(spark_root),source_rejected=src_bad);save()
        gemma_root=capture_run(a,api,host,a.gemma,cases,out/"gemma-capture","native",a.reuse_gemma_run)
        dst,dst_bad=extract(gemma_root,a.gemma,api,lambda item:target_record(item,target,target_pkg))
        report.update(target_capture=str(gemma_root),target_rejected=dst_bad,stage="verify_teacher_boundaries");save()
        # Both teacher processes have exited. From here on all computations
        # use the standalone executable packages and small learned matrices.
        paired=[i for i,c in enumerate(cases) if c["id"] in src and c["id"] in dst]
        need(paired,"no paired baseline-preserving captures")
        get=lambda store,i:store[cases[i]["id"]]
        source_values,raw=execute(host,root,source,b"".join(get(src,i)["input"] for i in paired),
            out/"source-boundary-replay",env)
        exact=[i for j,i in enumerate(paired) if raw[j*4*h:(j+1)*4*h]==get(src,i)["output"]]
        by={i:source_values[j] for j,i in enumerate(paired)}
        train_valid=full_pairs([i for i in exact if i in train],cases)
        test_valid=[i for i in exact if i in test]
        report.update(paired_captures=len(paired),exact_source_boundaries=len(exact),
            train_records=len(train_valid),heldout_reference_records=len(test_valid),
            source_teacher_answers_correct=sum(get(src,i)["answer"].strip().rstrip(".")==cases[i]["expected"] for i in paired),
            target_teacher_answers_correct=sum(get(dst,i)["answer"].strip().rstrip(".")==cases[i]["expected"] for i in paired))
        covered=[i for i in exact if set(get(dst,i)["ids"])<=set(allowed)]
        covered_test=[i for i in test_valid if i in covered];target_exact=0
        if covered:
            actual=[get(dst,i) for i in covered]
            _,got=execute(host,root,target,target_records([r["input"] for r in actual],[r["ids"] for r in actual]),
                out/"target-boundary-replay",env)
            target_exact=sum(got[j*4*y:(j+1)*4*y]==r["output"].tobytes() for j,r in enumerate(actual))
        report.update(target_supported_routes=len(covered),target_supported_heldout_routes=len(covered_test),
            exact_target_boundaries=target_exact,installed_experts=allowed,stage="fit");save()
        need(len(train_valid)>=12 and len(test_valid)>=12,"insufficient complete discovery or held-out references")
        X=np.stack([by[i] for i in train_valid]);Y=np.stack([get(dst,i)["input"] for i in train_valid])
        R=route_labels([get(dst,i)["ids"] for i in train_valid],allowed)
        adapter=fit(X,Y);router=fit(X,R)
        permuted=fit(X,np.roll(Y,1,axis=0))
        text=text_features([c["prompt"] for c in cases],a.text_features)
        encoder=fit(text[train_valid],np.stack([fp32(get(src,i)["input"]) for i in train_valid]))
        # Cross-model activation evaluation uses real standalone Spark outputs.
        # No target activation or teacher IDs are fed into the predicted path.
        Xtest=np.stack([by[i] for i in test_valid]);Ytest=np.stack([get(dst,i)["input"] for i in test_valid])
        actual_ids=[get(dst,i)["ids"] for i in test_valid]
        pred=apply(adapter,Xtest);shuffle=apply(permuted,Xtest)
        mean=np.repeat(adapter["bias"][None,:],len(test_valid),axis=0)
        ids=select_ids(apply(router,Xtest),allowed,slots)
        prior=select_ids(np.repeat(R.mean(axis=0)[None,:],len(test_valid),axis=0),allowed,slots)
        generated,_=execute(host,root,target,target_records(pred,ids),out/"transfer-predicted",env)
        control,_=execute(host,root,target,target_records(mean,ids),out/"transfer-mean",env)
        random_control,_=execute(host,root,target,target_records(shuffle,ids),out/"transfer-shuffled",env)
        metrics=dict(heldout_records=len(test_valid),requested_heldout_records=len(test),
            input_relative_error_to_mean=ratio(sse(pred,Ytest),sse(mean,Ytest)),
            input_relative_error_to_shuffled=ratio(sse(pred,Ytest),sse(shuffle,Ytest)),
            expert_recall=route_recall(ids,actual_ids),frequency_prior_recall=route_recall(prior,actual_ids),
            exact_expert_sets=sum(set(map(int,x))==set(z) for x,z in zip(ids,actual_ids)),
            supported_teacher_route_fraction=len(covered_test)/len(test_valid))
        metrics["output"]=transfer_quality(generated,control,random_control,actual_ids,ids,
            [get(dst,i)["output"] for i in test_valid],slots)
        q=metrics["output"]
        boundary_ok=bool(covered) and target_exact==len(covered) and len(exact)==len(paired)
        adapter_ok=(boundary_ok and len(test_valid)>=0.8*len(test) and len(covered_test)>=0.5*len(test)
            and less(metrics["input_relative_error_to_mean"],0.9)
            and less(metrics["input_relative_error_to_shuffled"],0.9)
            and metrics["expert_recall"]>=max(0.75,metrics["frequency_prior_recall"])
            and q["matched_slots"]>=0.75*q["total_slots"]
            and less(q["relative_error_to_mean"],0.9) and less(q["relative_error_to_shuffled"],0.9))
        report.update(cross_model=metrics,qualified_cross_model_adapter=adapter_ok,stage="independent_text");save()
        print("rax_cognition_cross_model="+("yes" if adapter_ok else "no")+" "+json.dumps(metrics),flush=True)
        # The independent test accepts only text; even the test prompts whose
        # reference captures failed are counted. There is no oracle routing.
        encoded=apply(encoder,text)
        sx,_=execute(host,root,source,encoded.tobytes(),out/"text-source",env)
        gx=apply(adapter,sx);gids=select_ids(apply(router,sx),allowed,slots)
        gy,_=execute(host,root,target,target_records(gx,gids),out/"text-target",env)
        scales=[feature_scale(sx[train_valid]),feature_scale(gy[train_valid].reshape(len(train_valid),slots,-1).mean(axis=1))]
        features=combine(sx,gy,slots,scales)
        labels=np.asarray([1. if cases[i]["expected"]=="A" else -1. for i in train_valid],dtype="<f4")
        readout=fit(features[train_valid],labels)
        text_only=fit(text[train_valid],labels)
        source_only=fit(sx[train_valid],labels)
        encoded_only=fit(encoded[train_valid],labels)
        # Independent Gemma-only control with the same text features,
        # training examples, installed experts and target computation.
        direct_encoder=fit(text[train_valid],Y)
        direct_router=fit(text[train_valid],R)
        direct_ids=select_ids(apply(direct_router,text),allowed,slots)
        direct_y,_=execute(host,root,target,target_records(apply(direct_encoder,text),direct_ids),
            out/"text-target-only",env)
        direct_features=direct_y.reshape(len(cases),slots,-1).mean(axis=1)
        direct_readout=fit(direct_features[train_valid],labels)
        held=[cases[i] for i in test]
        evaluations=dict(composed=score(apply(readout,features[test]),held),
            text_only=score(apply(text_only,text[test]),held),
            source_only=score(apply(source_only,sx[test]),held),
            target_only=score(apply(direct_readout,direct_features[test]),held),
            encoder_only=score(apply(encoded_only,encoded[test]),held),
            shuffled_target=score(apply(readout,combine(sx[test],np.roll(gy[test],1,axis=0),slots,scales)),held))
        best=max(v["complete_correct_pairs"] for name,v in evaluations.items() if name!="composed")
        best_count=max(v["correct"] for name,v in evaluations.items() if name!="composed")
        composed=evaluations["composed"]
        text_ok=bool(adapter_ok and composed["accuracy"]>=0.8 and
            composed["complete_correct_pairs"]>=best+2 and composed["correct"]>=best_count+2)
        report.update(text_evaluation=evaluations,qualified_bounded_text=text_ok,
            text_encoder_relative_error_to_mean=ratio(sse(encoded[test_valid],np.stack([fp32(get(src,i)["input"]) for i in test_valid])),
                sse(np.stack([fp32(get(src,i)["input"]) for i in train_valid]).mean(axis=0),
                    np.stack([fp32(get(src,i)["input"]) for i in test_valid]))),
            admitted_cognitive_programs=int(text_ok),heldout_ids=[cases[i]["id"] for i in test],
            heldout_teacher_inputs_used_by_text=False,stage="publish");save()
        maps=dict(encoder=encoder,adapter=adapter,router=router,readout=readout)
        weights=out/"learned.npz";store_maps(weights,maps,scales)
        manifest=dict(schema="roots.rax.learned-cognition.v1",catalog=str(a.catalog),
            source=contract(source),target=contract(target),skill=a.skill,text_features=a.text_features,
            weights=weights.name,weights_sha256=file_sha(weights),weights_bytes=weights.stat().st_size,
            map_dimensions={name:[len(m["mean"]),len(m["bias"])] for name,m in maps.items()},
            qualified_cross_model_adapter=adapter_ok,qualified_bounded_text=text_ok,
            scope="experimental A/B "+a.skill+" classification; no general reasoning claim",
            admitted_cognitive_programs=int(text_ok))
        api["write_json"](out/"program.json",manifest)
        report.update(stage="complete" if text_ok else "experimental_not_admitted",program=str(out/"program.json"))
        print("rax_cognition_text_program="+("yes" if text_ok else "no")+" "+json.dumps(
            {key:{k:v for k,v in val.items() if k!="predictions"} for key,val in evaluations.items()}),flush=True)
        # Successful completion of a scientific experiment is distinct from
        # passing the hypothesis. A rejected model is never admitted.
        return 0 if text_ok else 2
    except BaseException as exc:
        report.update(stage="failed",reason=str(exc));raise
    finally:
        save();print("rax_cognition_learning_report="+str(out/"learning-report.json"),flush=True)

def load_program(a):
    manifest=read_json(a.program.resolve(strict=True))
    need(manifest["schema"]=="roots.rax.learned-cognition.v1","unsupported learned program")
    catalog=(a.catalog or P(manifest["catalog"])).resolve(strict=True);root=catalog.parent
    lib=read_json(catalog);need(lib["schema"]==SCHEMA,"unsupported library")
    def find(key):
        found=[g for g in lib["programs"] if g["id"]==manifest[key]["id"]]
        need(len(found)==1 and contract(found[0])==manifest[key],"bound executable contract differs")
        check_program(root,found[0]);return found[0]
    source,target=find("source"),find("target")
    n,h,k,y,slots,allowed=dimensions(source,target)
    expected=dict(encoder=[text_feature_dim(manifest.get("text_features","bag-v1")),n],
        adapter=[h,k],router=[h,len(allowed)],readout=[h+y//slots,1])
    need(manifest["map_dimensions"]==expected,"learned program dimension mismatch")
    base=a.program.resolve().parent;weights=(base/manifest["weights"]).resolve(strict=True)
    need(weights.parent==base and weights.stat().st_size==manifest["weights_bytes"]<=CAP and
         file_sha(weights)==manifest["weights_sha256"],"learned weights identity")
    maps,scales=read_maps(weights,manifest)
    return manifest,root,source,target,maps,scales,slots,allowed

def add_program_args(p):
    p.add_argument("--program",type=P,required=True);p.add_argument("--catalog",type=P)
    p.add_argument("--experimental",action="store_true",help="allow a rejected research candidate")

def adapt(argv,api):
    p=argparse.ArgumentParser(description="Transform a native source output into typed target input records")
    add_program_args(p);p.add_argument("--input",type=P,required=True);p.add_argument("--out",type=P,required=True)
    a=p.parse_args(argv)
    m,root,source,target,maps,scales,slots,allowed=load_program(a)
    need(m["qualified_cross_model_adapter"] or a.experimental,"adapter not qualified; use --experimental only for diagnostics")
    size=a.input.stat().st_size;stride=source["output_record_bytes"]
    need(0<size<=CAP and size%stride==0 and size//stride<=4096 and not a.out.exists(),"adapter input/output extent")
    x=fp32(a.input.read_bytes()).reshape(size//stride,stride//4)
    ids=select_ids(apply(maps["router"],x),allowed,slots)
    data=target_records(apply(maps["adapter"],x),ids)
    need(len(data)==len(x)*target["input_record_bytes"],"adapted output extent")
    with a.out.open("xb") as f:f.write(data)
    print(json.dumps(dict(rax_cognition_adapter_invoked=True,cases=len(x),target=target["id"],
        qualified=m["qualified_cross_model_adapter"],model_loaded=False,expert_ids=ids.tolist())),flush=True)
    return 0

def ask(argv,api):
    p=argparse.ArgumentParser(description="Run the learned A/B text interface with no teacher model")
    add_program_args(p);p.add_argument("--prompt",required=True);p.add_argument("--out",type=P,required=True)
    add_build_args(p,api);a=p.parse_args(argv)
    m,root,source,target,maps,scales,slots,allowed=load_program(a)
    need(m["qualified_bounded_text"] or a.experimental,"text candidate not admitted; use --experimental to inspect")
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);need(not any(out.iterdir()),"use fresh invocation directory")
    host=a.host_exe.resolve(strict=True) if a.host_exe else api["build"](a)[0];env=runtime_env(root)
    x=apply(maps["encoder"],text_features([a.prompt],m.get("text_features","bag-v1")))
    sx,_=execute(host,root,source,x.tobytes(),out/"source",env)
    ids=select_ids(apply(maps["router"],sx),allowed,slots)
    y,_=execute(host,root,target,target_records(apply(maps["adapter"],sx),ids),out/"target",env)
    logit=float(apply(maps["readout"],combine(sx,y,slots,scales))[0,0])
    result=dict(answer="A" if logit>=0 else "B",score=logit,qualified=m["qualified_bounded_text"],
        scope=m["scope"],model_loaded=False,source=source["id"],target=target["id"],expert_ids=ids[0].tolist())
    api["write_json"](out/"answer.json",result);print(json.dumps(result),flush=True);return 0

def self_test():
    from roots_cognition_adapter import self_test as adapter_test
    adapter_test()
    slots=2
    a=np.asarray([[1.,2.,3.,4.]],dtype="<f4")
    m=np.asarray([[5.,6.,7.,8.]],dtype="<f4")
    s=np.asarray([[9.,10.,11.,12.]],dtype="<f4")
    q=transfer_quality(a,m,s,[[9,5]],[[5,9]],
        [np.asarray([3.,4.,1.,2.],dtype="<f4")],slots)
    assert q["matched_slots"]==q["total_slots"]==2
    assert q["relative_error_to_mean"]==q["relative_error_to_shuffled"]==0.
    # The immutable serialized parameter contract round-trips without pickle.
    x=np.asarray([[1.,2.],[3.,4.],[5.,6.]],dtype="<f4")
    maps={name:fit(x,x[:,:1]) for name in ("encoder","adapter","router","readout")}
    with tempfile.TemporaryDirectory() as tmp:
        path=P(tmp)/"weights.npz";store_maps(path,maps,[1.,2.])
        restored,scales=read_maps(path,{"map_dimensions":{k:[2,1] for k in maps}})
        assert np.array_equal(apply(restored["adapter"],x),apply(maps["adapter"],x))
        assert scales.tolist()==[1.,2.]
    previous=matched_comparison(8,5)
    fresh=matched_comparison(16,5,previous)
    assert len(fresh)==64 and not {tuple(c["operand_key"]) for c in previous}&{tuple(c["operand_key"]) for c in fresh}
    for split in ("discovery","validation"):
        subset=[c for c in fresh if c["split"]==split]
        assert len(subset)==32 and sum(c["expected"]=="A" for c in subset)==16
        assert all(sum(c["category"]==cat and c["op"]==0 and c["expected"]=="A" for c in subset)==2
                   for cat in range(4))
    print("roots_cognition_learning_self_test=yes")

if __name__=="__main__":self_test()
