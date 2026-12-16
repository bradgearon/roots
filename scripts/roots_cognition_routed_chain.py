"""Compile a real routed projection -> strided GLU -> routed projection chain.

Consumes already qualified RXC weights and the original routed capture. No
teacher GGUF is read, no intermediate activation is embedded in the package.
All candidate GLU semantics must independently reproduce full recorded outputs.
"""
import argparse
import hashlib
import json
import os
import pathlib
import shutil
import struct
import subprocess
import tempfile

from roots_cognition_mixed import load_run, trace_path
from roots_cognition_routed import validate_item, geometry, packed

P=pathlib.Path
CAP=512*1024**2
FORMATS={6:(32,22),8:(32,34),12:(256,144),13:(256,176),14:(256,210)}

def need(ok,msg):
    if not ok:raise ValueError(msg)

def sha(raw):return hashlib.sha256(raw).hexdigest()

def file_sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()

def under(root,name):
    p=(root/P(str(name).replace("\\","/"))).resolve(strict=True)
    need(root in p.parents and p.is_file(),"package or trace leaves source run")
    return p

def exact_read(f,n):
    need(0<=n<=CAP,"read extent")
    b=f.read(n);need(len(b)==n,"truncated projection package");return b

def inputs(r):
    return struct.pack(f"<{r['slots']}i",*r["expert_ids"])+packed(r["input"])

def outputs(r):return packed(r["output"])

def view_contract(up,down,graph):
    # Only direct, split gate/up views into the same contiguous producer.
    # Do not traverse arbitrary graph branches or treat shape as identity.
    need(up["origin"]=="mapped_rax" and down["origin"]=="stock_cuda"
        and up["observation_order"]<down["observation_order"],"not an observed routed chain")
    s=up["slots"];w=down["cols"];wide=up["rows"]
    need(up["input_vectors"]==1 and down["input_vectors"]==s and down["slots"]==s
        and up["experts"]==down["experts"] and wide==2*w and up["ids_slot"]==down["ids_slot"]
        and up["expert_ids"]==down["expert_ids"],"routed chain geometry or expert order")
    source=graph[up["output_slot"]];glu=graph[down["input_slot"]]
    need(source["type"]==glu["type"]==0 and source["shape"]==[wide,s,1,1]
        and source["strides"]==[4,4*wide,4*wide*s,4*wide*s]
        and glu["operation"]=="GLU" and glu["shape"]==[w,s,1,1]
        and glu["strides"]==[4,4*w,4*w*s,4*w*s] and not glu["view_source"],"GLU geometry")
    children=[x for x in glu["source_slots"] if x]
    need(len(children)==2 and children[0]!=children[1],"GLU must have two source views")
    offsets=[]
    for slot in children:
        v=graph[slot]
        need(v["operation"]=="VIEW" and v["type"]==0 and v["view_source"]==source["slot"]
            and [x for x in v["source_slots"] if x]==[source["slot"]]
            and v["shape"]==[w,s,1,1] and v["strides"]==source["strides"],"GLU view identity/layout")
        offsets.append(v["view_offset"])
    need(sorted(offsets)==[0,4*w],"GLU view offsets")
    # Old topology records do not store GLU op_params. Try the operation
    # indicated by the graph name first, then the other supported variant.
    # Only bitwise qualification, never the name, establishes correctness.
    name=glu["name"].lower()
    order=[1,0] if "swiglu" in name else [0,1]
    return dict(offsets=offsets,activation_candidates=order,
                shape=[w,s,1,1],glu_name=glu["name"],
                parameter_evidence="candidate variant; exact full-output replay required")

def load_projection(root,fragment,rows,model):
    need(fragment.get("native_artifacts_qualified"),"unqualified source fragment")
    matches=[a for a in fragment["attempts"] if a["route"]==fragment["selected_attempt"] and
             a.get("native_artifacts_qualified") and a.get("full_projection_replay_qualified")
             and a.get("callable_interface_qualified")]
    need(len(matches)==1,"ambiguous qualified source attempt")
    a=matches[0];m=a["manifest"];path=under(root,a["package"])
    fpath=under(root,P(a["package"].replace("\\","/")).parent/"fixture.json")
    need(file_sha(fpath)==m["fixture_sha256"] and m["model"]==model and
        m["binding"]==fragment["binding"] and m["execution_kind"]=="routed" and m["full_output_oracle"],
        "source manifest or fixture identity")
    with path.open("rb") as f:
        magic=exact_read(f,8)
        need(magic in (b"RAXCG001",b"RAXCG003"),"expected routed RXC")
        t,n,k,e,s,route,width,count,cases=struct.unpack("<9I",exact_read(f,36))
        iv=struct.unpack("<I",exact_read(f,4))[0] if magic==b"RAXCG003" else 1
        geom=(t,n,k,e,s,iv)
        need(geom==tuple(fragment["geometry"]) and all(geometry(r)==geom for r in rows)
            and t in FORMATS and 1<=s<=min(e,32) and 1<=count<=e and width==n
            and iv in (1,s) and route==a["route"] and cases==len(rows) and
            cases==m["cases"] and m["sample_coordinates"]==cases*s*n,"source projection geometry")
        block,stride=FORMATS[t];need(k%block==0,"packed width")
        one=n*(k//block)*stride
        rec=4*(s+k*iv+s*n)
        need(one*count==m["weight_bytes"] and one*count<=CAP and
            path.stat().st_size==(48 if magic==b"RAXCG003" else 44)+count*(4+one)+cases*rec,
            "source package extent")
        weights={}
        for _ in range(count):
            i=struct.unpack("<I",exact_read(f,4))[0];b=exact_read(f,one)
            need(i<e and i not in weights and sha(b)==m["expert_sha256"].get(str(i)),"expert weight hash mismatch")
            weights[i]=b
        need(set(map(str,weights))==set(m["expert_sha256"]),"source expert inventory")
        for r in rows:
            # Verify every package oracle/input directly against the newly
            # inspected audited trace, not only the package's old receipt.
            need(exact_read(f,rec)==inputs(r)+outputs(r),"source fixture differs from observed routed boundary")
        need(not f.read(1),"trailing source projection bytes")
    return dict(header=(t,n,k,e,s,iv,route),weights=weights,source=a["package"],
        source_sha256=file_sha(path),manifest=m)

def write_chain(path,up,down,contract,variant):
    common=sorted(set(up["weights"])&set(down["weights"]))
    need(common,"no common expert weights")
    size=sum(len(p["weights"][i]) for p in (up,down) for i in common)
    need(size<=CAP-1024*1024,"routed chain package budget")
    with path.open("xb") as f:
        f.write(b"RAXCHN01"+struct.pack("<I2Q",variant,*contract["offsets"]))
        for p in (up,down):
            f.write(struct.pack("<8I",*p["header"],len(common)))
            for i in common:f.write(struct.pack("<I",i)+p["weights"][i])
    return common,size

def call(host,mode,pkg,inp,out,env,log):
    p=subprocess.run([str(host),mode,str(pkg),str(inp),str(out)],env=env,stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",timeout=900)
    log.write_text(p.stdout,encoding="utf-8")
    lines=[x for x in p.stdout.splitlines() if x.startswith("rax_cognition_chain_invoke=yes ")]
    fields=dict(w.split("=",1) for w in lines[-1].split() if "=" in w) if lines else {}
    keys=sorted({x.split("=",1)[1] for x in p.stdout.splitlines() if x.startswith("rax_cognition_chain_native=")})
    return p.returncode,fields,keys

def parity(actual,expected,widths,cases):
    stride=sum(widths);counts=[0]*len(widths)
    if len(actual)!=len(expected) or len(expected)!=stride*cases:return counts
    for k in range(cases):
        o=k*stride
        for i,w in enumerate(widths):
            counts[i]+=sum(actual[j:j+4]==expected[j:j+4] for j in range(o,o+w,4));o+=w
    return counts

def qualify(folder,pkg,up_rows,down_rows,host,env):
    inp=folder/"inputs.bin";expected=folder/"expected.f32";final_expected=folder/"expected-final.f32"
    inp.write_bytes(b"".join(inputs(x) for x in up_rows))
    oracle=b"".join(outputs(u)+packed(d["input"])+outputs(d) for u,d in zip(up_rows,down_rows))
    final=b"".join(outputs(d) for d in down_rows)
    expected.write_bytes(oracle);final_expected.write_bytes(final)
    got=folder/"output.f32";rc,fields,keys=call(host,"--invoke-routed-chain",pkg,inp,got,env,folder/"replay.log")
    data=got.read_bytes() if got.is_file() and got.stat().st_size==len(oracle) else b""
    widths=[len(outputs(up_rows[0])),len(packed(down_rows[0]["input"])),len(outputs(down_rows[0]))]
    counts=parity(data,oracle,widths,len(up_rows))
    exact=rc==0 and fields.get("model_loaded")=="no" and fields.get("cases")==str(len(up_rows)) and data==oracle
    callable_ok=False
    if exact:
        # The public output-only interface has no oracle or intermediate inputs.
        result=folder/"output-final.f32";rc2,fields2,_=call(host,"--invoke-routed-chain-final",
            pkg,inp,result,env,folder/"invoke.log")
        callable_ok=(rc2==0 and fields2.get("model_loaded")=="no" and
                     fields2.get("output_mode")=="final" and result.is_file() and result.read_bytes()==final)
    cache=P(env["ROOTS_RAX_NATIVE_CACHE_DIR"]);artifacts=[]
    for key in keys:
        need(P(key).name==key,"invalid native executable key")
        src=cache/(key+".rax")
        if src.is_file():
            dest=folder/"executables"/src.name;dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(src,dest);artifacts.append(str(dest.relative_to(folder)))
    # Both distinct projection geometries must have actual native dispatch.
    native=exact and callable_ok and len(keys)>=2 and len(artifacts)==len(keys) and int(fields.get("native_calls","0"))>=2
    return dict(qualified=exact,callable_interface_qualified=callable_ok,native_artifacts_qualified=native,
        execution=fields,native_keys=keys,executables=artifacts,
        per_node_parity=[dict(node=n,exact=x,coordinates=w*len(up_rows)//4)
                         for n,x,w in zip(("gate_up","glu","down"),counts,widths)],
        exact_coordinates=sum(counts),coordinates=len(oracle)//4)

def main(argv,api):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=P,required=True);p.add_argument("--out",type=P,required=True)
    p.add_argument("--max-pairs",type=int,default=2);p.add_argument("--prepare-only",action="store_true")
    p.add_argument("--host-build",type=P,default=api["ROOT"]/"build/rax-live");p.add_argument("--host-exe",type=P)
    p.add_argument("--replay-build",type=P,default=api["ROOT"]/"build/rax-cognition-replay")
    p.add_argument("--llama-source",type=P);p.add_argument("--cuda-arch");p.add_argument("--cache-dir",type=P)
    a=p.parse_args(argv)
    if not 1<=a.max_pairs<=16:p.error("invalid pair budget")
    root=a.run.resolve(strict=True);out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    need(not any(out.iterdir()),"use a fresh chain output directory")
    report=dict(schema="roots.rax.cognition.routed-chain-report.v1",source_run=str(root),stage="inspect",
        groups=[],admitted_cognitive_programs=0,limitations=["Router IDs remain explicit input.",
            "Final output contains unweighted per-expert results, not reduced residual or text.",
            "No cross-model latent compatibility is inferred."])
    def save():api["write_json"](out/"chain-report.json",report)
    save()
    try:
        src=json.loads((root/"routed-report.json").read_text(encoding="utf-8"))
        need(src["schema"]=="roots.rax.cognition.routed-report.v1","unsupported routed run")
        model=pathlib.PureWindowsPath(src["model"]).name;report["model"]=model
        capture=root/"routed-capture"
        if not (capture/"bridge-report.json").is_file():
            capture=P(src["effective_source_run"]).resolve(strict=True)
        good,bad=load_run(capture,P(model),api,trace_path(capture))
        need(len(good)>=2 and not bad,"complete baseline-preserving routed source evidence required")
        inventories=[validate_item(x) for x in good]
        graphs=[{n["slot"]:n for n in x["observed"]["intervention"]["graph_nodes"]} for x in good]
        report["cases"]=[x["id"] for x in good]
        fragments={f["binding"]:f for f in src["fragments"]}
        selected=[(p["up"],p["down"]) for p in src["pairs"] if p["both_native_replay_qualified"]][:a.max_pairs]
        need(selected,"no individually qualified source pairs")
        host=None if a.prepare_only else (a.host_exe.resolve(strict=True) if a.host_exe else api["build"](a)[0])
        cache=(a.cache_dir or out/"executables").resolve();cache.mkdir(parents=True,exist_ok=True)
        env=dict(os.environ,ROOTS_RAX_NATIVE_CACHE_DIR=str(cache),ROOTS_RAX_NATIVE_CACHE="1",ROOTS_RAX_NATIVE_CACHE_TEST_WAIT="1")
        report["stage"]="compose";save()
        for i,(u,d) in enumerate(selected):
            row=dict(up=u,down=d,qualified=False,native_artifacts_qualified=False,attempts=[])
            report["groups"].append(row)
            try:
                ur=[q[u] for q in inventories];dr=[q[d] for q in inventories]
                contracts=[view_contract(x,y,g) for x,y,g in zip(ur,dr,graphs)]
                need(all(c==contracts[0] for c in contracts),"unstable observed view contract")
                contract=contracts[0]
                up=load_projection(root,fragments[u],ur,model);down=load_projection(root,fragments[d],dr,model)
                row.update(contract=contract,source_packages=[up["source"],down["source"]],
                           source_sha256=[up["source_sha256"],down["source_sha256"]])
                for variant in contract["activation_candidates"]:
                    folder=out/f"{i:03d}"/f"glu-{variant}";folder.mkdir(parents=True)
                    pkg=folder/"chain.raxchain";ids,weight_bytes=write_chain(pkg,up,down,contract,variant)
                    need(all(set(x["expert_ids"])<=set(ids) for x in ur),"missing expert in common inventory")
                    attempt=dict(activation=("geglu" if variant==0 else "swiglu"),package=str(pkg.relative_to(out)),
                        package_sha256=file_sha(pkg),weight_bytes=weight_bytes,experts=ids,
                        input_cols=ur[0]["cols"],output_rows=dr[0]["rows"],slots=ur[0]["slots"],
                        qualified=False,native_artifacts_qualified=False)
                    row["attempts"].append(attempt)
                    if a.prepare_only:
                        (folder/"inputs.bin").write_bytes(b"".join(inputs(x) for x in ur))
                        (folder/"expected.f32").write_bytes(b"".join(outputs(x)+packed(y["input"])+outputs(y)
                                                                   for x,y in zip(ur,dr)))
                        break
                    attempt.update(qualify(folder,pkg,ur,dr,host,env))
                    if attempt["qualified"]:
                        row.update(qualified=True,native_artifacts_qualified=attempt["native_artifacts_qualified"],
                            selected_attempt=len(row["attempts"])-1)
                        break
            except (OSError,ValueError,RuntimeError,KeyError,subprocess.SubprocessError) as exc:
                row["reason"]=str(exc)
            api["write_json"](out/f"{i:03d}-receipt.json",row);save()
            print("rax_cognition_chain_qualified="+("yes" if row["qualified"] else "no")+" binding="+d,flush=True)
        catalog=[]
        for g in report["groups"]:
            if g["native_artifacts_qualified"]:
                a0=g["attempts"][g["selected_attempt"]]
                catalog.append(dict(a0,id="raxchain-"+a0["package_sha256"][:24],model=model,up=g["up"],down=g["down"],
                    executable=str(host),interface=dict(input_record="int32[slots] then float32[input_cols]",
                    output_record="float32[slots,output_rows]",invocation="--invoke-routed-chain-final"),
                    independently_solves_task=False))
        report["qualified_groups"]=sum(g["qualified"] for g in report["groups"])
        report["qualified_native_groups"]=len(catalog)
        report["stage"]="prepared" if a.prepare_only else "complete" if catalog else "no_qualified_native_chain"
        api["write_json"](out/"catalog.json",dict(schema="roots.rax.routed-chain-catalog.v1",groups=catalog,admitted_cognitive_programs=0))
        return 0 if a.prepare_only or catalog else 2
    except BaseException as exc:
        report.update(stage="failed",reason=str(exc));raise
    finally:
        save();print("rax_cognition_chain_report="+str(out/"chain-report.json"),flush=True)

def self_test():
    up=dict(origin="mapped_rax",observation_order=1,slots=2,input_vectors=1,experts=4,rows=8,
            cols=32,ids_slot=8,expert_ids=[1,3],output_slot=1)
    down=dict(origin="stock_cuda",observation_order=3,slots=2,input_vectors=2,experts=4,rows=32,
              cols=4,ids_slot=8,expert_ids=[1,3],input_slot=4)
    graph={1:dict(slot=1,type=0,shape=[8,2,1,1],strides=[4,32,64,64]),
           2:dict(slot=2,type=0,shape=[4,2,1,1],strides=[4,32,64,64],operation="VIEW",
                  source_slots=[1],view_source=1,view_offset=0),
           3:dict(slot=3,type=0,shape=[4,2,1,1],strides=[4,32,64,64],operation="VIEW",
                  source_slots=[1],view_source=1,view_offset=16),
           4:dict(slot=4,type=0,shape=[4,2,1,1],strides=[4,16,32,32],operation="GLU",
                  name="ffn_geglu",source_slots=[2,3],view_source=0)}
    assert view_contract(up,down,graph)["offsets"]==[0,16]
    graph[3]["view_source"]=9
    try:view_contract(up,down,graph)
    except ValueError:pass
    else:raise AssertionError("accepted unrelated activation")
    with tempfile.TemporaryDirectory() as tmp:
        p=P(tmp)/"chain"
        a=dict(header=(8,8,32,4,2,1,4),weights={1:b"a",3:b"b"})
        b=dict(header=(8,32,4,4,2,2,4),weights={1:b"c",3:b"d",2:b"e"})
        ids,n=write_chain(p,a,b,{"offsets":[0,16]},0)
        assert ids==[1,3] and n==4 and p.read_bytes()[:28]==b"RAXCHN01"+struct.pack("<I2Q",0,0,16)
    assert parity(b"abcdefgh",b"abcdxxxx",[4,4],1)==[1,0]
    print("roots_cognition_routed_chain_planner_self_test=yes")
if __name__=="__main__":self_test()
