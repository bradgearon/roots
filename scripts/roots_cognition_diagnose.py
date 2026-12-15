"""Offline evidence diagnostic for a completed learning experiment.

Separate answer information in captured model activations from information
lost by the learned text encoder and cross-model map. Rank projection inputs
using discovery-only leave-operand-pair-out tests. Report frozen held-out
results, never admit a new program or overwrite the original evidence.
"""
import argparse
import collections
import json
import pathlib
from types import SimpleNamespace

from roots_cognition_adapter import np,need,fp32,fit,apply,score,full_pairs,ratio,sse,route_labels,route_recall
from roots_cognition_learn import load_program,source_record,target_record
from roots_cognition_library import read_json,check_program
from roots_cognition_mixed import iter_run

P=pathlib.Path
CAP=384*1024**2

def matrix(rows,indices):
    return np.stack([rows[i] for i in indices]).astype("<f4",copy=False)

def labels(cases,indices):
    return np.asarray([1. if cases[i]["expected"]=="A" else -1. for i in indices],dtype=np.float64)

def paired_indices(indices,cases):
    train=full_pairs([i for i in indices if cases[i]["split"]=="discovery"],cases)
    test=sorted(i for i in indices if cases[i]["split"]=="validation")
    return train,test

def gram_predict(gram,train,test,y):
    # Center on the training fold only. The held-out rows never influence
    # the regression intercept, scaling, basis, or regularization.
    a=gram[np.ix_(train,train)]
    col=a.mean(axis=0);grand=float(col.mean())
    centered=a-col[None,:]-col[:,None]+grand
    centered=(centered+centered.T)*0.5
    top=max(float(np.linalg.eigvalsh(centered)[-1]),0.)
    alpha=np.linalg.solve(centered+np.eye(len(train))*max(0.01*top,1e-12),y-y.mean())
    b=gram[np.ix_(test,train)]
    b=b-b.mean(axis=1,keepdims=True)-col[None,:]+grand
    return b@alpha+y.mean()

def discovery_rank(features,cases,train,test,selected,limit):
    eligible=[]
    groups=collections.defaultdict(list)
    for i in train:
        c=cases[i];groups[(c["skill"],c["pair"])].append(i)
    need(len(groups)>=3,"too few complete discovery pairs for site ranking")
    y=labels(cases,train)
    # All candidates are evaluated on the same paired reference cases.
    # No test result is used for ranking, including tie breaking.
    all_ids=train+test
    local={i:j for j,i in enumerate(all_ids)}
    tr=list(range(len(train)));te=list(range(len(train),len(all_ids)))
    for name,values in features.items():
        if not all(i in values for i in all_ids):continue
        widths={len(values[i]) for i in all_ids}
        if len(widths)!=1:continue
        x=matrix(values,all_ids).astype(np.float64)
        if not np.isfinite(x).all():continue
        gram=x@x.T
        cv=np.empty(len(train),dtype=np.float64)
        for members in groups.values():
            fold=[local[i] for i in members]
            rest=[j for j in tr if j not in fold]
            cv[fold]=gram_predict(gram,rest,fold,y[rest])
        result=score(cv,[cases[i] for i in train])
        eligible.append((name,result))
    eligible.sort(key=lambda v:(-v[1]["complete_correct_pairs"],-v[1]["correct"],v[0]))
    names=list(dict.fromkeys([n for n,_ in eligible[:limit]]+[n for n,_ in eligible if n in selected]))
    lookup=dict(eligible);rows=[]
    for name in names:
        x=matrix(features[name],all_ids).astype(np.float64)
        held=gram_predict(x@x.T,tr,te,y)
        rows.append(dict(binding=name,selected_program_binding=name in selected,
            discovery_leave_pair_out=lookup[name],heldout=score(held,[cases[i] for i in test])))
    return dict(eligible_sites=len(eligible),train_records=len(train),heldout_records=len(test),
        discovery_ranking=[dict(binding=n,correct=v["correct"],complete_correct_pairs=v["complete_correct_pairs"])
                           for n,v in eligible],frozen_heldout_results=rows)

def collect(root,model,api,cases,extractor):
    index={c["id"]:i for i,c in enumerate(cases)}
    records={};features=collections.defaultdict(dict);rejected=[];charge=0
    report=read_json(root/"bridge-report.json")
    need([r["case"] for r in report["cases"]]==cases,"diagnostic curriculum differs")
    for item,error in iter_run(root,P(model),api):
        if error:
            rejected.append(error);continue
        i=index[item["id"]]
        try:
            record=extractor(item)
        except (OSError,ValueError,RuntimeError,KeyError,IndexError) as exc:
            rejected.append(dict(id=item["id"],reason=str(exc)));continue
        records[i]=record
        for name,values in item["observed"]["vectors"].items():
            v=np.asarray(values,dtype="<f4")
            need(v.ndim==1 and np.isfinite(v).all(),"invalid projection input")
            charge+=v.nbytes
            need(charge<=CAP,"diagnostic site snapshot memory budget")
            features[name][i]=v
    return records,features,rejected

def read_matrix(path,count,width,dtype="<f4"):
    need(path.stat().st_size==count*width*4<=CAP,"saved batch extent: "+str(path))
    data=np.frombuffer(path.read_bytes(),dtype=dtype).copy().reshape(count,width)
    if dtype=="<f4":need(np.isfinite(data).all(),"nonfinite batch: "+str(path))
    return data

def main(argv,api):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=P,required=True);p.add_argument("--out",type=P,required=True)
    p.add_argument("--catalog",type=P);p.add_argument("--spark-run",type=P);p.add_argument("--gemma-run",type=P)
    p.add_argument("--top",type=int,default=6)
    a=p.parse_args(argv);need(1<=a.top<=32,"site diagnostic limit")
    root=a.run.resolve(strict=True);out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=True);need(not any(out.iterdir()),"use fresh diagnostic directory")
    report=dict(schema="roots.rax.cognition-diagnostic.v1",stage="inspect",source_run=str(root),
        teacher_model_loaded=False,admitted_cognitive_programs=0,
        limitations=["Oracle activation probes are not independent text execution.",
            "Selected blocks and held-out split were already examined in the original experiment.",
            "New candidates require independent fresh evaluation before admission."])
    def save():api["write_json"](out/"diagnostic-report.json",report)
    save()
    try:
        original=read_json(root/"learning-report.json");cases=read_json(root/"curriculum.json")
        need(original["schema"]=="roots.rax.learned-cognition-report.v1" and 8<=len(cases)<=128
            and len({c["id"] for c in cases})==len(cases),"invalid learning experiment")
        m,lib,source,target,maps,scales,slots,allowed=load_program(SimpleNamespace(
            program=root/"program.json",catalog=a.catalog))
        spark=(a.spark_run or P(original["source_capture"])).resolve(strict=True)
        gemma=(a.gemma_run or P(original["target_capture"])).resolve(strict=True)
        pkg=check_program(lib,target)
        src,sfeatures,sbad=collect(spark,source["model"],api,cases,lambda x:source_record(x,source))
        report.update(spark_capture_records=len(src),spark_rejected=sbad);save()
        dst,gfeatures,gbad=collect(gemma,target["model"],api,cases,lambda x:target_record(x,target,pkg))
        report.update(gemma_capture_records=len(dst),gemma_rejected=gbad);save()
        paired=sorted(set(src)&set(dst))
        train,test=paired_indices(paired,cases)
        need(len(train)>=6 and len(test)>=4,"insufficient common reference cases")
        report.update(train_records=len(train),heldout_records=len(test),stage="rank")
        report["spark_sites"]=discovery_rank(sfeatures,cases,train,test,set(source["bindings"]),a.top)
        save()
        report["gemma_sites"]=discovery_rank(gfeatures,cases,train,test,set(target["bindings"]),a.top)
        del sfeatures,gfeatures
        report["stage"]="boundaries";save()
        n=source["input_record_bytes"]//4;h=source["output_record_bytes"]//4
        k=target["inputs"][1]["shape"][0];y=target["output_record_bytes"]//4
        total=len(cases)
        encoded=read_matrix(root/"text-source"/"input.bin",total,n)
        source_pred=read_matrix(root/"text-source"/"output.f32",total,h)
        target_raw=(root/"text-target"/"input.bin").read_bytes()
        need(len(target_raw)==total*4*(slots+k),"saved target input extent")
        target_ids=np.frombuffer(target_raw,dtype="<i4").reshape(total,slots+k)[:,:slots].copy()
        target_pred=np.frombuffer(target_raw,dtype="<f4").reshape(total,slots+k)[:,slots:].copy()
        need(np.isfinite(target_pred).all() and set(map(int,target_ids.ravel()))<=set(allowed),"saved target input invalid")
        target_out=read_matrix(root/"text-target"/"output.f32",total,y)
        true_x={i:fp32(src[i]["input"]) for i in paired}
        true_s={i:fp32(src[i]["output"]) for i in paired}
        true_g={i:dst[i]["input"] for i in paired}
        true_y={i:dst[i]["output"].reshape(slots,-1).mean(axis=0) for i in paired}
        teacher_ids=[dst[i]["ids"] for i in test]
        def error(predicted,actual):
            truth=matrix(actual,test);mean=matrix(actual,train).mean(axis=0)
            return ratio(sse(predicted[test],truth),sse(mean,truth))
        report["text_path_relative_errors_to_teacher_mean"]=dict(
            encoder_to_spark_input=error(encoded,true_x),
            spark_output=error(source_pred,true_s),
            gemma_input=error(target_pred,true_g),
            gemma_expert_recall=route_recall(target_ids[test],teacher_ids))
        all_ids=train+test
        def probe(name,values):
            train_x=values[:len(train)];test_x=values[len(train):]
            return score(apply(fit(train_x,labels(cases,train)),test_x),[cases[i] for i in test])
        reference=dict(spark_input=matrix(true_x,all_ids),spark_output=matrix(true_s,all_ids),
            gemma_input=matrix(true_g,all_ids),gemma_output_slot_mean=matrix(true_y,all_ids),
            gemma_installed_expert_membership=route_labels([dst[i]["ids"] for i in all_ids],allowed),
            actual_encoded_input=encoded[all_ids],actual_text_spark_output=source_pred[all_ids],
            actual_text_gemma_input=target_pred[all_ids],
            actual_text_gemma_output_slot_mean=target_out[all_ids].reshape(len(all_ids),slots,-1).mean(axis=1))
        report["boundary_readouts"]={name:probe(name,x) for name,x in reference.items()}
        report["original_evaluation"]=original.get("text_evaluation")
        report["original_transfer"]=original.get("cross_model")
        report["stage"]="complete"
        print("rax_cognition_diagnostic=yes "+json.dumps({
            "spark_top":report["spark_sites"]["frozen_heldout_results"][:a.top],
            "gemma_top":report["gemma_sites"]["frozen_heldout_results"][:a.top],
            "boundary_readouts":report["boundary_readouts"],
            "text_path_errors":report["text_path_relative_errors_to_teacher_mean"]}),flush=True)
        return 0
    except BaseException as exc:
        report.update(stage="failed",reason=str(exc));raise
    finally:
        save();print("rax_cognition_diagnostic_report="+str(out/"diagnostic-report.json"),flush=True)

def self_test():
    cases=[]
    for split in ("discovery","validation"):
        for i in range(4):
            for j,label in enumerate(("A","B")):
                cases.append(dict(id=f"{split}-{i}-{j}",skill="comparison",split=split,pair=i,expected=label))
    x={i:np.asarray([1. if c["expected"]=="A" else -1.,0.],dtype="<f4") for i,c in enumerate(cases)}
    noise={i:np.asarray([0.,0.],dtype="<f4") for i in range(len(cases))}
    train,test=paired_indices(list(x),cases)
    r=discovery_rank({"signal":x,"noise":noise},cases,train,test,{"noise"},1)
    assert r["eligible_sites"]==2
    assert r["frozen_heldout_results"][0]["binding"]=="signal"
    assert r["frozen_heldout_results"][0]["heldout"]["accuracy"]==1.
    assert r["frozen_heldout_results"][1]["heldout"]["accuracy"]==.5
    print("roots_cognition_diagnostic_self_test=yes")

if __name__=="__main__":self_test()
