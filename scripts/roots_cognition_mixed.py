"""Compile observed dense FFN residual chains into a standalone mixed RAX graph.

Uses the existing bridge run, request journal and raw or compressed trace.
With complete evidence, the source GGUF is opened only for original weights.
If evidence is missing, a separate run can recapture the exact original
questions. A standalone graph never needs a teacher process.
"""
import argparse
import collections
import gzip
import tempfile
import hashlib
import json
import math
import os
import pathlib
import runpy
import struct
import subprocess
from dataclasses import dataclass

from roots_cognition_bridges import compare, parse_replay, original_cases, capture_options

P=pathlib.Path
CAP=512*1024**2
ARCHIVE_CAP=64*1024**2
FORMATS={6:(32,22),8:(32,34),12:(256,144),13:(256,176),14:(256,210)}


def need(ok,msg):
    if not ok:raise ValueError(msg)


def pack(v):return struct.pack(f"<{len(v)}f",*v)


def under(root,path):
    p=(root/path).resolve(strict=True)
    need(root in p.parents and p.is_file(),"file outside bridge run")
    return p


@dataclass(frozen=True)
class Tensor:
    slot:int
    shape:tuple
    raw:bytes


@dataclass(frozen=True)
class Bridge:
    index:int
    op:int
    name:str
    params:bytes
    inputs:tuple
    output:Tensor
    kind:str


def parse_archive(raw, rows):
    need(len(raw)<=ARCHIVE_CAP and raw[:8]==b"RAXBRG01","bridge archive header")
    off=8;records=[]
    def take(n):
        nonlocal off
        need(0<=n<=len(raw)-off,"truncated archive")
        v=raw[off:off+n];off+=n;return v
    def tensor():
        slot,*shape=struct.unpack("<I4q",take(36))
        need(slot and all(0<v<=524288 for v in shape) and math.prod(shape)<=524288,"bridge tensor extent")
        return Tensor(slot,tuple(shape),take(4*math.prod(shape)))
    for i,row in enumerate(rows):
        need(i<4096 and int(row["rax_cognition_bridge_case"])==i,"bridge replay order")
        op,n,ln=struct.unpack("<3I",take(12))
        need(1<=n<=2 and ln<=255,"bridge record header")
        params=take(64);name=take(ln).decode("utf-8",errors="replace")
        inputs=tuple(tensor() for _ in range(n));out=tensor()
        need(out.slot==int(row["slot"]) and tuple(t.slot for t in inputs)==tuple(map(int,row["inputs"].split(","))),
             "bridge archive/replay slot mismatch")
        good,total=map(int,row["exact"].split("/"))
        need(good==total==math.prod(out.shape),"bridge operation did not replay exactly")
        records.append(Bridge(i,op,name,params,inputs,out,row["op"]))
    need(off==len(raw) and records,"bridge archive record extent")
    return records


def trace_path(root,override=None):
    if override is not None:
        p=override.resolve(strict=True)
        need(p.is_file(),"trace override must be a file")
        return p
    return next((p for p in (root/"trace.jsonl",root/"trace.jsonl.gz") if p.is_file()),None)


def read_trace(path,entry,api,model):
    opener=gzip.open if path.suffix.lower()==".gz" else open
    with opener(path,"rb") as f:
        f.seek(entry["trace_offset"]);raw=f.readline()
    need(len(raw)==entry["trace_bytes"],"journal trace extent mismatch")
    t=json.loads(raw)
    need(t["model"]==model.name,"journal model mismatch")
    v=t["intervention"];sites=api["event_inventory"](t)
    expected="bridge" if entry.get("bridge") else "scan"
    need(v["mode"]==expected and not v.get("input_applied"),"journal capture mode")
    counts=collections.Counter(x["binding"] for x in v["layer_inputs"])
    vectors={x["binding"]:x["values"] for x in v["layer_inputs"]
             if counts[x["binding"]]==1 and x["binding"] in sites}
    need(set(vectors)==set(sites) and all(len(a)==sites[b]["cols"] and all(map(math.isfinite,a))
              for b,a in vectors.items()),"journal projection coverage")
    return dict(sites=sites,vectors=vectors,answer=entry["answer"],logits=v["first_logits"],intervention=v)


def iter_run(root,model,api,trace_override=None):
    report=json.loads((root/"bridge-report.json").read_text(encoding="utf-8"))
    need(report.get("schema")=="roots.rax.cognition.bridge-report.v1","unsupported bridge report")
    trace=trace_path(root,trace_override)
    need(trace is not None,"raw or compressed projection trace required")
    entries={}
    with (root/"requests.jsonl").open(encoding="utf-8") as f:
        for line in f:
            e=json.loads(line);k=(e["case"]["id"],bool(e.get("bridge")))
            need(k not in entries,"ambiguous request journal");entries[k]=e
    for row in report["cases"]:
        id=row["case"]["id"]
        try:
            base=read_trace(trace,entries[(id,False)],api,model)
            obs=read_trace(trace,entries[(id,True)],api,model)
            parity=compare(base,obs)
            need(parity["baseline_preserved"],"ordinary scan activations, routes or logits changed")
            path=under(root,row["archive"]);v=obs["intervention"]
            need(path.name==v["bridge_file"] and path.stat().st_size==v["bridge_bytes"],"archive identity differs")
            log=path.with_suffix(".log")
            replay=parse_replay(log.read_text(encoding="utf-8"),v["bridge_records"])
            need(replay["exact"],"standalone bridge replay not exact")
            records=parse_archive(path.read_bytes(),replay["records"])
            yield dict(id=id,case=row["case"],observed=obs,records=records,parity=parity),None
        except (OSError,ValueError,RuntimeError,KeyError) as e:
            yield None,dict(id=id,reason=str(e))


def load_run(root,model,api,trace_override=None):
    good=[];rejected=[]
    for item,error in iter_run(root,model,api,trace_override):
        if error is not None:rejected.append(error)
        else:good.append(item)
    return good,rejected


def dense(e):
    return not e.get("route_slots") and e["type"] in FORMATS and e["rows"]>=16 and e["cols"]>=16 and (
        e["route"] in ((5,6) if e["type"] in (12,13) else (3,4)))


def projection(e,vectors,inp,out):
    need(dense(e) and e["input_slot"]==inp.slot and e["output_slot"]==out.slot,"projection slot binding")
    need(inp.shape==(e["cols"],1,1,1) and out.shape==(e["rows"],1,1,1),"projection geometry")
    need(pack(vectors[e["binding"]])==inp.raw and pack(e["x"])==inp.raw[:64] and pack(e["y"])==out.raw[:64],
         "projection samples or full input disagree with bridge data")
    return dict(name=e["binding"],kind="projection",shape=out.shape,type=e["type"],route=e["route"],
                cols=e["cols"],rows=e["rows"],expected=out.raw,executable=e.get("executable",""))


def bridge_node(r,refs):
    return dict(name=r.name,kind="bridge",shape=r.output.shape,op=r.op,operation=r.kind,
                params=r.params,refs=refs,expected=r.output.raw)


def candidates(item):
    obs=item["observed"];records=item["records"];sites=obs["sites"];vectors=obs["vectors"]
    outputs=collections.defaultdict(list);consumers=collections.defaultdict(list)
    producers=collections.defaultdict(list);bridge_consumers=collections.defaultdict(list)
    for e in sites.values():
        if dense(e) and e.get("output_slot") and e.get("input_slot"):
            outputs[e["output_slot"]].append(e);consumers[e["input_slot"]].append(e)
    for r in records:
        producers[r.output.slot].append(r)
        for t in r.inputs:bridge_consumers[t.slot].append(r)
    result={}
    for glu in records:
        if glu.kind!="GLU" or len(glu.inputs)!=2:continue
        try:
            # Ordered slots, not guessed gate/up names or layer numbering.
            g,u=[outputs[t.slot][0] for t in glu.inputs]
            need(all(len(outputs[t.slot])==1 for t in glu.inputs),"ambiguous GLU projection producer")
            need(g["binding"]!=u["binding"] and g["input_slot"]==u["input_slot"],"GLU projections do not share input")
            norm,=producers[g["input_slot"]]
            need(norm.kind=="MUL" and len(norm.inputs)==2 and norm.index<glu.index,"missing norm multiply")
            matches=[(i,r) for i,t in enumerate(norm.inputs) for r in producers[t.slot]
                     if r.kind=="RMS_NORM" and r.output==t and r.index<norm.index and len(r.inputs)==1]
            (norm_index,rms),=matches
            residual=rms.inputs[0];scale=norm.inputs[1-norm_index]
            down,=consumers[glu.output.slot]
            need(max(g["order"],u["order"])<down["order"],"invalid projection order")
            additions=[(i,r) for r in bridge_consumers[down["output_slot"]]
                       if r.kind=="ADD" and len(r.inputs)==2 and r.index>glu.index
                       for i,t in enumerate(r.inputs) if t.slot==down["output_slot"] and r.inputs[1-i]==residual]
            (add_index,add),=additions
            need(add.output.shape==residual.shape,"residual output geometry")
            gnode=projection(g,vectors,norm.output,glu.inputs[0]);gnode["refs"]=[3]
            unode=projection(u,vectors,norm.output,glu.inputs[1]);unode["refs"]=[3]
            dnode=projection(down,vectors,glu.output,add.inputs[add_index]);dnode["refs"]=[6]
            nodes=[bridge_node(rms,[0]),bridge_node(norm,[2,1] if norm_index==0 else [1,2]),
                gnode,unode,bridge_node(glu,[4,5]),dnode,bridge_node(add,[7,0] if add_index==0 else [0,7])]
            key=(g["binding"],u["binding"],down["binding"])
            need(key not in result,"duplicate FFN chain")
            graph_node=next((x for x in obs["intervention"].get("graph_nodes",[])
                             if x["slot"]==scale.slot and x["op"]==0),{})
            result[key]=dict(roots=[residual,scale],nodes=nodes,scale_binding=graph_node.get("name"))
        except (ValueError,KeyError,IndexError):
            continue
    return result


def signature(c):
    return ([x.shape for x in c["roots"]],[
        {k:v for k,v in n.items() if k not in ("expected","executable")} for n in c["nodes"]])


def gguf_bytes(source,base,entries,model_size,name,shape,typ):
    dims,actual,offset=entries[name]
    got=tuple(dims)+tuple([1]*(4-len(dims)))
    need(actual==typ and got==tuple(shape),"original weight tensor type/shape differs: "+name)
    if typ==0:n=math.prod(shape)*4
    else:
        block,stride=FORMATS[typ]
        need(shape[0]%block==0,"invalid quantized weight width")
        n=(shape[0]//block)*stride*math.prod(shape[1:])
    need(0<n<=CAP and 0<=base+offset<=model_size-n,"source weight extent")
    source.seek(base+offset);raw=source.read(n)
    need(len(raw)==n,"short source weight read");return raw


def compile_chain(folder,chains,model,catalog):
    n0=chains[0];sig=signature(n0)
    need(all(signature(x)==sig for x in chains),"chain topology/parameters changed")
    size,base,entries,meta=catalog
    need(meta.get("split.count",1)==1,"split GGUF extraction unsupported")
    weights={};constant=None
    with model.open("rb") as source:
        name=n0["scale_binding"]
        if name and all(x["scale_binding"]==name and x["roots"][1].raw==n0["roots"][1].raw for x in chains):
            try:
                raw=gguf_bytes(source,base,entries,size,name,n0["roots"][1].shape,0)
                if raw==n0["roots"][1].raw:constant=raw
            except (KeyError,ValueError):
                pass
        for j,n in enumerate(n0["nodes"]):
            if n["kind"]=="projection":
                weights[j]=gguf_bytes(source,base,entries,size,n["name"],(n["cols"],n["rows"],1,1),n["type"])
    weight_bytes=sum(map(len,weights.values()))
    need(weight_bytes+len(constant or b"")<=CAP-1024*1024,"chain weight budget")
    package=folder/"chain.raxmix"
    with package.open("xb") as f:
        f.write(b"RAXMIX01"+struct.pack("<2I",2,len(n0["nodes"])))
        for i,t in enumerate(n0["roots"]):
            fixed=i==1 and constant is not None
            f.write(struct.pack("<I4q",int(fixed),*t.shape))
            if fixed:f.write(constant)
        for j,n in enumerate(n0["nodes"]):
            refs=n["refs"];f.write(struct.pack("<2I",int(n["kind"]=="bridge"),len(refs)))
            f.write(struct.pack(f"<{len(refs)}I",*refs)+struct.pack("<4q",*n["shape"]))
            if n["kind"]=="projection":
                f.write(struct.pack("<2IQ",n["type"],n["route"],len(weights[j])));f.write(weights[j])
            else:f.write(struct.pack("<I",n["op"])+n["params"])
    inp=folder/"inputs.bin";expected=folder/"expected.f32"
    with inp.open("xb") as fi,expected.open("xb") as fo:
        for c in chains:
            fi.write(c["roots"][0].raw)
            if constant is None:fi.write(c["roots"][1].raw)
            for n in c["nodes"]:fo.write(n["expected"])
    return dict(package=package.name,input=inp.name,expected=expected.name,weight_bytes=weight_bytes,
        constant_bytes=len(constant or b""),scale_binding=n0["scale_binding"] if constant else None,
        weight_sha256={n0["nodes"][j]["name"]:hashlib.sha256(v).hexdigest() for j,v in weights.items()},
        ports=[dict(shape=t.shape,constant=i==1 and constant is not None) for i,t in enumerate(n0["roots"])],
        nodes=[{k:(v.hex() if isinstance(v,bytes) else v) for k,v in n.items() if k!="expected"} for n in n0["nodes"]],
        cases=len(chains),independently_solves_task=False)


def qualify(folder,receipt,host,env):
    output=folder/"output.f32"
    p=subprocess.run([str(host),"--invoke-mixed",str(folder/receipt["package"]),str(folder/receipt["input"]),str(output)],
        env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",timeout=900)
    (folder/"replay.log").write_text(p.stdout,encoding="utf-8")
    lines=[l for l in p.stdout.splitlines() if l.startswith("rax_cognition_mixed_invoke=yes ")]
    fields=dict(x.split("=",1) for x in lines[-1].split() if "=" in x) if lines else {}
    expected=(folder/receipt["expected"]).read_bytes()
    got=output.read_bytes() if output.is_file() and output.stat().st_size==len(expected) else b""
    parity=[]
    if got:
        sizes=[math.prod(n["shape"])*4 for n in receipt["nodes"]]
        stride=sum(sizes);offset=0
        for n,size in zip(receipt["nodes"],sizes):
            exact=0
            for k in range(receipt["cases"]):
                a=k*stride+offset
                exact+=sum(expected[j:j+4]==got[j:j+4] for j in range(a,a+size,4))
            parity.append(dict(name=n["name"],exact=exact,coordinates=receipt["cases"]*size//4))
            offset+=size
    keys=sorted({l.split("=",1)[1] for l in p.stdout.splitlines() if l.startswith("rax_cognition_mixed_native=")})
    qualified=(p.returncode==0 and fields.get("model_loaded")=="no" and
        int(fields.get("cases","0"))==receipt["cases"] and got==expected)
    cache=P(env["ROOTS_RAX_NATIVE_CACHE_DIR"])
    native=qualified and int(fields.get("native_calls","0"))>0 and bool(keys) and all(
        P(k).name==k and (cache/(k+".rax")).is_file() for k in keys)
    receipt.update(qualified=qualified,native_artifacts_qualified=native,execution=fields,
        exact_coordinates=sum(r["exact"] for r in parity),coordinates=len(expected)//4,
        per_node_parity=parity,native_keys=keys)
    return receipt


def recapture_args(a,source_report,destination,recorded):
    args=[str(a.model.resolve(strict=True)),"--out",str(destination),"--cases-from",str(source_report)]
    for k,v in capture_options(recorded).items():
        args.extend(["--"+k.replace("_","-"),str(v)])
    for k in ("host_build","host_exe","replay_build","llama_source","cuda_arch","cache_dir"):
        v=getattr(a,k,None)
        if v is not None:args.extend(["--"+k.replace("_","-"),str(v)])
    return args


def main(argv,api):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=P,required=True);p.add_argument("--model",type=P,required=True)
    p.add_argument("--out",type=P,required=True);p.add_argument("--match",default="")
    p.add_argument("--trace",type=P,help="relocated original trace.jsonl or trace.jsonl.gz")
    p.add_argument("--no-recapture",action="store_true",help="fail rather than loading the teacher when evidence is missing")
    p.add_argument("--max-chains",type=int,default=2);p.add_argument("--host-exe",type=P)
    p.add_argument("--host-build",type=P,default=api["ROOT"]/"build/rax-live")
    p.add_argument("--replay-build",type=P,default=api["ROOT"]/"build/rax-cognition-replay")
    p.add_argument("--llama-source",type=P);p.add_argument("--cuda-arch");p.add_argument("--cache-dir",type=P)
    a=p.parse_args(argv)
    if not 1<=a.max_chains<=36:p.error("invalid chain budget")
    root=a.run.resolve(strict=True);model=a.model.resolve(strict=True);out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=True);need(not any(out.iterdir()),"use a fresh chain output directory")
    report=dict(schema="roots.rax.cognition.mixed-report.v1",model=str(model),source_run=str(root),
        groups=[],admitted_cognitive_programs=0,stage="inspect")
    def save():api["write_json"](out/"mixed-report.json",report)
    save()
    try:
        source_report=root/"bridge-report.json"
        recorded=json.loads(source_report.read_text(encoding="utf-8"))
        original_cases(recorded,model)
        trace=trace_path(root,a.trace)
        missing=[]
        if trace is None:missing.append("trace.jsonl or trace.jsonl.gz")
        if not (root/"requests.jsonl").is_file():missing.append("requests.jsonl")
        recovery_host=None
        if missing:
            need(not a.no_recapture,"missing source evidence: "+", ".join(missing))
            from roots_cognition_bridges import main as bridge_main
            destination=out/"recovered-bridges"
            report.update(stage="recapture",recovery=dict(missing=missing,
                original_report=str(source_report),run=str(destination),
                settings=capture_options(recorded),
                settings_source="recorded" if recorded.get("capture_options") else "original_bridge_defaults"))
            save()
            print("rax_cognition_bridge_recovery=yes missing="+",".join(missing)
                +" original_run_preserved=yes",flush=True)
            rc=bridge_main(recapture_args(a,source_report,destination,recorded),api)
            report["recovery"]["exit_code"]=rc
            recovered=json.loads((destination/"bridge-report.json").read_text(encoding="utf-8"))
            recovery_host=P(recovered["host_exe"]).resolve(strict=True)
            root=destination
            trace=trace_path(root)
            report.update(stage="inspect_recovered",effective_source_run=str(root));save()
        else:
            report["effective_source_run"]=str(root)
        good,bad=load_run(root,model,api,trace)
        report.update(usable_cases=[x["id"] for x in good],rejected_cases=bad)
        need(len(good)>=2,"need at least two baseline-preserving bridge captures")
        sets=[candidates(x) for x in good]
        common=set.intersection(*(set(x) for x in sets))
        keys=[k for k in sorted(common) if all(signature(s[k])==signature(sets[0][k]) for s in sets)]
        report["stable_chains"]=[list(k) for k in keys]
        selected=[k for k in keys if not a.match or any(a.match in b for b in k)][:a.max_chains]
        need(selected,"no stable matching mixed FFN chains")
        save()
        host=recovery_host or (a.host_exe.resolve(strict=True) if a.host_exe else api["build"](a)[0])
        cache=(a.cache_dir or out/"executables").resolve();cache.mkdir(parents=True,exist_ok=True)
        env=dict(os.environ,ROOTS_RAX_NATIVE_CACHE_DIR=str(cache),ROOTS_RAX_NATIVE_CACHE="1",
            ROOTS_RAX_NATIVE_CACHE_TEST_WAIT="1")
        source_stat=model.stat()
        catalog=runpy.run_path(str(api["PACKAGE"]))["CATALOG"](model)
        for i,k in enumerate(selected):
            folder=out/f"{i:03d}";folder.mkdir()
            row=dict(bindings=list(k),directory=folder.name,qualified=False,native_artifacts_qualified=False)
            try:
                row.update(compile_chain(folder,[s[k] for s in sets],model,catalog))
                now=model.stat()
                need((now.st_size,now.st_mtime_ns)==(source_stat.st_size,source_stat.st_mtime_ns),"source changed during extraction")
                qualify(folder,row,host,env)
            except (OSError,ValueError,RuntimeError,KeyError,subprocess.SubprocessError) as e:
                row.update(qualified=False,native_artifacts_qualified=False,reason=str(e))
            report["groups"].append(row);api["write_json"](folder/"group.json",row);save()
            print(f"rax_cognition_mixed_qualified={'yes' if row['qualified'] else 'no'} binding={k[-1]}",flush=True)
        report["qualified_groups"]=sum(g["qualified"] for g in report["groups"])
        report["qualified_native_groups"]=sum(g["native_artifacts_qualified"] for g in report["groups"])
        report["stage"]="complete" if report["qualified_groups"] else "no_qualified_group"
        api["write_json"](out/"catalog.json",dict(schema="roots.rax.mixed-catalog.v1",
            groups=[g for g in report["groups"] if g["native_artifacts_qualified"]],admitted_cognitive_programs=0))
        return 0 if report["qualified_groups"] else 2
    except BaseException as e:
        report.update(stage="failed",reason=str(e));raise
    finally:
        save();print("rax_cognition_mixed_report="+str(out/"mixed-report.json"),flush=True)


def self_test():
    # No numerical claim: exercise exact slot/byte joins and rejected mismatch.
    shape=(32,1,1,1);param=b"\0"*64
    def tensor(slot,value):return Tensor(slot,shape,pack([value]*32))
    root,scale,rms,norm,g,u,glu,down,out=[tensor(i,float(i)) for i in range(1,10)]
    records=[Bridge(0,25,"norm",param,(root,),rms,"RMS_NORM"),
        Bridge(1,7,"scale",param,(rms,scale),norm,"MUL"),
        Bridge(2,101,"glu",param,(g,u),glu,"GLU"),
        Bridge(3,2,"residual",param,(down,root),out,"ADD")]
    def event(name,order,x,y):
        return dict(binding=name,order=order,type=8,rows=32,cols=32,route=4,
            input_slot=x.slot,output_slot=y.slot,x=[float(x.slot)]*16,y=[float(y.slot)]*16)
    sites={e["binding"]:e for e in (event("a",0,norm,g),event("b",1,norm,u),event("c",2,glu,down))}
    vectors={"a":[4.]*32,"b":[4.]*32,"c":[7.]*32}
    obs=dict(sites=sites,vectors=vectors,intervention={})
    item=dict(observed=obs,records=records)
    found=candidates(item)
    assert len(found)==1 and len(found[("a","b","c")]["nodes"])==7
    vectors["b"][0]=99.
    assert not candidates(item)
    with tempfile.TemporaryDirectory() as temp:
        folder=P(temp);raw=folder/"trace.jsonl";z=folder/"trace.jsonl.gz"
        assert trace_path(folder) is None
        raw.write_bytes(b'{"one":1}\n')
        assert trace_path(folder)==raw
        with gzip.open(z,"wb") as f:f.write(raw.read_bytes())
        raw.unlink()
        assert trace_path(folder)==z and trace_path(folder,z)==z.resolve()
        from types import SimpleNamespace
        model=folder/"teacher.gguf";model.touch()
        settings=SimpleNamespace(model=model,host_build=folder/"build",host_exe=None)
        args=recapture_args(settings,folder/"bridge-report.json",folder/"recovered",{"capture_options":{"gpu_layers":30}})
        assert args[args.index("--gpu-layers")+1]=="30"
        assert args[args.index("--cases-from")+1]==str(folder/"bridge-report.json")
    print("roots_cognition_mixed_planner_self_test=yes")


if __name__=="__main__":self_test()
