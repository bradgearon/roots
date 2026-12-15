"""Build a common local library of qualified executable cognitive fragments.

Different teachers keep distinct latent interfaces. No automatic cross-model
activation substitution, graph wiring or independent reasoning is claimed.
"""
import argparse
import hashlib
import json
import math
import os
import pathlib
import shutil
import subprocess
import tempfile
import struct
import time

from roots_cognition_routed_chain import file_sha, under

P=pathlib.Path
CAP=512*1024**2
SCHEMA="roots.rax.executable-library.v1"

def need(ok,msg):
    if not ok:raise ValueError(msg)

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def extent(shape):
    need(isinstance(shape,(list,tuple)) and 1<=len(shape)<=4 and all(type(x) is int and 0<x<=262144 for x in shape),
        "invalid tensor shape")
    n=4*math.prod(shape);need(n<=CAP,"tensor budget");return n

def final_records(oracle,stride,last,cases):
    need(type(cases) is int and 1<=cases<=4096 and 0<last<=stride and
        len(oracle)==stride*cases<=CAP,"oracle extent")
    return b"".join(oracle[(i+1)*stride-last:(i+1)*stride] for i in range(cases))

def sources(catalog):
    root=catalog.resolve(strict=True).parent
    data=read_json(catalog);schema=data["schema"]
    if schema=="roots.rax.mixed-catalog.v1":
        report=read_json(root/"mixed-report.json")
        need(report["schema"]=="roots.rax.cognition.mixed-report.v1","mixed report schema")
        model=pathlib.PureWindowsPath(report["model"]).name
        for group in data["groups"]:
            need(group.get("qualified") and group.get("native_artifacts_qualified"),"unqualified mixed source")
            folder=group["directory"];nodes=group["nodes"];ports=group["ports"]
            need(nodes and ports,"empty mixed graph")
            external=[dict(name=f"input-{i}",shape=p["shape"],dtype="float32")
                      for i,p in enumerate(ports) if not p["constant"]]
            need(external,"mixed graph lacks external input")
            shape=nodes[-1]["shape"]
            yield dict(kind="dense_mixed",model=model,bindings=group["bindings"],
                pkg=under(root,P(folder)/group["package"]),inp=under(root,P(folder)/group["input"]),
                expected=under(root,P(folder)/group["expected"]),source_catalog=str(catalog.resolve()),
                cases=group["cases"],input_bytes=sum(extent(p["shape"]) for p in external),
                audit_bytes=sum(extent(n["shape"]) for n in nodes),output_bytes=extent(shape),
                inputs=external,output=dict(name=nodes[-1]["name"],shape=shape,dtype="float32"),
                audit_mode="--invoke-mixed",final_mode="--invoke-mixed-final",expected_keys=1)
    elif schema=="roots.rax.routed-chain-catalog.v1":
        report=read_json(root/"chain-report.json")
        need(report["schema"]=="roots.rax.cognition.routed-chain-report.v1","routed report schema")
        for group in data["groups"]:
            need(group.get("qualified") and group.get("native_artifacts_qualified")
                and group.get("callable_interface_qualified"),"unqualified routed chain source")
            pkg=under(root,group["package"])
            need(file_sha(pkg)==group["package_sha256"],"routed package hash mismatch")
            cols=group["input_cols"];rows=group["output_rows"];slots=group["slots"]
            parity=group["per_node_parity"]
            cases=len(report["cases"])
            need(len(parity)==3 and all(n["exact"]==n["coordinates"] for n in parity),"invalid chain oracle")
            total=sum(n["coordinates"] for n in parity)*4
            need(cases>0 and total%cases==0 and parity[-1]["coordinates"]==cases*slots*rows,"chain oracle shape")
            yield dict(kind="routed_chain",model=group["model"],bindings=[group["up"],group["down"]],
                pkg=pkg,inp=under(root,pkg.parent.relative_to(root)/"inputs.bin"),
                expected=under(root,pkg.parent.relative_to(root)/"expected.f32"),source_catalog=str(catalog.resolve()),
                cases=cases,input_bytes=extent([slots])+extent([cols]),
                audit_bytes=total//cases,output_bytes=extent([slots,rows]),
                inputs=[dict(name="expert_ids",shape=[slots],dtype="int32",allowed_ids=group["experts"]),
                        dict(name="activation",shape=[cols],dtype="float32")],
                output=dict(name=group["down"],shape=[slots,rows],dtype="float32"),
                audit_mode="--invoke-routed-chain",final_mode="--invoke-routed-chain-final",expected_keys=2)
    else:raise ValueError("unsupported executable source catalog: "+schema)

def run(host,mode,pkg,inp,out,env,log):
    proc=subprocess.run([str(host),mode,str(pkg),str(inp),str(out)],env=env,stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",timeout=900)
    log.write_text(proc.stdout,encoding="utf-8")
    prefix="rax_cognition_chain" if mode.startswith("--invoke-routed") else "rax_cognition_mixed"
    fields=[dict(w.split("=",1) for w in line.split() if "=" in w) for line in proc.stdout.splitlines()
            if line.startswith(prefix+"_invoke=yes ")]
    keys=sorted({line.split("=",1)[1] for line in proc.stdout.splitlines() if line.startswith(prefix+"_native=")})
    need(proc.returncode==0 and len(fields)==1 and fields[0].get("model_loaded")=="no",
        "standalone execution failed; inspect "+str(log))
    return fields[0],keys

def add_build_args(p,api):
    p.add_argument("--host-build",type=P,default=api["ROOT"]/"build/rax-live");p.add_argument("--host-exe",type=P)
    p.add_argument("--replay-build",type=P,default=api["ROOT"]/"build/rax-cognition-replay")
    p.add_argument("--llama-source",type=P);p.add_argument("--cuda-arch")

def merge(argv,api):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog",type=P,action="append",required=True)
    p.add_argument("--out",type=P,required=True);add_build_args(p,api)
    a=p.parse_args(argv);need(1<=len(a.catalog)<=32,"catalog count")
    root=a.out.resolve();root.mkdir(parents=True,exist_ok=True);need(not any(root.iterdir()),"use fresh library directory")
    report=dict(schema="roots.rax.executable-library-report.v1",stage="build",sources=[str(x) for x in a.catalog],
        attempts=[],admitted_cognitive_programs=0)
    catalog=dict(schema=SCHEMA,programs=[],admitted_cognitive_programs=0)
    def save():
        api["write_json"](root/"library-report.json",report)
        api["write_json"](root/"catalog.json",catalog)
    save()
    try:
        host=a.host_exe.resolve(strict=True) if a.host_exe else api["build"](a)[0]
        cache=root/"executables";cache.mkdir()
        env=dict(os.environ,ROOTS_RAX_NATIVE_CACHE_DIR=str(cache),ROOTS_RAX_NATIVE_CACHE="1",
                 ROOTS_RAX_NATIVE_CACHE_TEST_WAIT="1")
        report["stage"]="qualify"
        for source in a.catalog:
            try:
                for s in sources(source):
                    row=dict(source=str(source),model=s["model"],bindings=s["bindings"],qualified=False)
                    report["attempts"].append(row)
                    try:
                        need(s["pkg"].stat().st_size<=CAP and s["inp"].stat().st_size==s["cases"]*s["input_bytes"]<=CAP
                             and s["expected"].stat().st_size==s["cases"]*s["audit_bytes"]<=CAP,"source fixture extent")
                        pkg_hash=file_sha(s["pkg"])
                        contract=dict(kind=s["kind"],model=s["model"],bindings=s["bindings"],
                                      inputs=s["inputs"],output=s["output"],package_sha256=pkg_hash)
                        ident="raxprog-"+hashlib.sha256(json.dumps(contract,sort_keys=True,separators=(",",":")).encode()).hexdigest()[:24]
                        row["id"]=ident
                        if any(g["id"]==ident for g in catalog["programs"]):
                            row.update(qualified=True,deduplicated=True);continue
                        folder=root/"qualification"/f"{len(report['attempts']):04d}";folder.mkdir(parents=True)
                        # Copy each unique executable package only once. No
                        # model weights or recorded results added to its body.
                        pkg=root/"packages"/(pkg_hash+s["pkg"].suffix)
                        pkg.parent.mkdir(exist_ok=True)
                        if not pkg.is_file():shutil.copyfile(s["pkg"],pkg)
                        need(file_sha(pkg)==pkg_hash,"package changed during merge")
                        inp=folder/"inputs.bin";shutil.copyfile(s["inp"],inp)
                        expected=s["expected"].read_bytes()
                        final=final_records(expected,s["audit_bytes"],s["output_bytes"],s["cases"])
                        (folder/"expected.f32").write_bytes(expected)
                        audit=folder/"audit.f32";result=folder/"final.f32"
                        fields,keys=run(host,s["audit_mode"],pkg,inp,audit,env,folder/"audit.log")
                        need(fields.get("cases")==str(s["cases"]) and audit.stat().st_size==len(expected)
                            and audit.read_bytes()==expected,"full graph output mismatch")
                        need(len(keys)>=s["expected_keys"] and int(fields.get("native_calls","0"))>=s["expected_keys"]
                            and all(P(k).name==k and (cache/(k+".rax")).is_file() for k in keys),"native artifact evidence missing")
                        final_fields,_=run(host,s["final_mode"],pkg,inp,result,env,folder/"final.log")
                        need(final_fields.get("cases")==str(s["cases"]) and final_fields.get("output_mode")=="final"
                            and result.stat().st_size==len(final) and result.read_bytes()==final,"output-only invocation mismatch")
                        program=dict(contract,id=ident,package=str(pkg.relative_to(root)),package_bytes=pkg.stat().st_size,
                            input_record_bytes=s["input_bytes"],output_record_bytes=s["output_bytes"],mode=s["final_mode"],
                            native_keys=keys,source_catalog=s["source_catalog"],qualification_cases=s["cases"],
                            qualification=str(folder.relative_to(root)),independently_solves_task=False)
                        catalog["programs"].append(program)
                        row.update(qualified=True,execution=fields,exact_coordinates=len(expected)//4)
                        print("rax_cognition_library_program=yes id="+ident+" model="+s["model"],flush=True)
                    except (OSError,ValueError,RuntimeError,KeyError,subprocess.SubprocessError) as exc:
                        row["reason"]=str(exc)
                    finally:save()
            except (OSError,ValueError,KeyError) as exc:
                report["attempts"].append(dict(source=str(source),qualified=False,reason=str(exc)));save()
        report.update(stage="complete" if catalog["programs"] else "no_qualified_program",
                      qualified_programs=len(catalog["programs"]))
        print("rax_cognition_library_programs="+str(len(catalog["programs"])),flush=True)
        return 0 if catalog["programs"] else 2
    except BaseException as exc:
        report.update(stage="failed",reason=str(exc));raise
    finally:save()

def invoke(argv,api):
    p=argparse.ArgumentParser(description="Invoke a typed qualified program by its library ID")
    p.add_argument("--catalog",type=P,required=True);p.add_argument("--id",required=True)
    p.add_argument("--input",type=P,required=True);p.add_argument("--out",type=P,required=True)
    add_build_args(p,api);a=p.parse_args(argv)
    root=a.catalog.resolve(strict=True).parent;catalog=read_json(a.catalog)
    need(catalog["schema"]==SCHEMA,"unsupported executable library")
    programs=[x for x in catalog["programs"] if x["id"]==a.id];need(len(programs)==1,"unknown or ambiguous program")
    g=programs[0];pkg=under(root,g["package"])
    modes={"dense_mixed":"--invoke-mixed-final","routed_chain":"--invoke-routed-chain-final"}
    need(g["mode"]==modes.get(g["kind"]) and pkg.stat().st_size==g["package_bytes"]
        and file_sha(pkg)==g["package_sha256"],"program contract/package mismatch")
    inp=a.input.resolve(strict=True);dest=a.out.resolve()
    n=inp.stat().st_size;stride=g["input_record_bytes"]
    need(stride>0 and n>0 and n%stride==0 and n//stride<=4096 and
        n//stride*g["output_record_bytes"]<=CAP and not dest.exists(),"invocation extent or output already exists")
    host=a.host_exe.resolve(strict=True) if a.host_exe else api["build"](a)[0]
    env=dict(os.environ,ROOTS_RAX_NATIVE_CACHE_DIR=str(root/"executables"),ROOTS_RAX_NATIVE_CACHE="1")
    log=dest.with_name(dest.name+".log")
    fields,_=run(host,g["mode"],pkg,inp,dest,env,log)
    need(fields.get("cases")==str(n//stride) and fields.get("output_mode")=="final"
         and dest.stat().st_size==n//stride*g["output_record_bytes"],"public invocation output extent")
    print("rax_cognition_executable_invoked=yes id="+g["id"]+" cases="+str(n//stride),flush=True)
    return 0


def check_program(root,g):
    pkg=under(root,g["package"])
    modes={"dense_mixed":"--invoke-mixed-final","routed_chain":"--invoke-routed-chain-final"}
    need(g["mode"]==modes.get(g["kind"]) and pkg.stat().st_size==g["package_bytes"]
        and file_sha(pkg)==g["package_sha256"],"program contract/package mismatch")
    need(sum(extent(x["shape"]) for x in g["inputs"])==g["input_record_bytes"] and
        extent(g["output"]["shape"])==g["output_record_bytes"],"program port extent")
    return pkg

def perturb_record(record,ports,delta):
    out=bytearray(record);offset=0;changed=False
    for port in ports:
        size=extent(port["shape"])
        if port["dtype"]=="float32" and not changed:
            values=struct.unpack_from(f"<{size//4}f",record,offset)
            need(all(map(math.isfinite,values)),"nonfinite smoke input")
            i=max(range(len(values)),key=lambda i:abs(values[i]))
            rms=math.sqrt(sum(v*v for v in values)/len(values))
            v=values[i]+delta*max(rms,abs(values[i]),0.01)
            struct.pack_into("<f",out,offset+4*i,v)
            changed=True
        offset+=size
    need(offset==len(record) and changed and bytes(out)!=record,"no changed FP32 input")
    return bytes(out)

def smoke(argv,api):
    p=argparse.ArgumentParser(description="Test real execution, perturbation and deterministic repetition")
    p.add_argument("--catalog",type=P,required=True);p.add_argument("--id",action="append")
    p.add_argument("--out",type=P,required=True);p.add_argument("--delta",type=float,default=0.25)
    add_build_args(p,api);a=p.parse_args(argv)
    need(math.isfinite(a.delta) and 0<a.delta<=1,"delta must be in (0,1]")
    root=a.catalog.resolve(strict=True).parent;data=read_json(a.catalog)
    need(data["schema"]==SCHEMA,"unsupported executable library")
    programs=[g for g in data["programs"] if not a.id or g["id"] in a.id]
    need(programs and len(programs)<=32 and (not a.id or set(a.id)=={g["id"] for g in programs}),"no matching qualified programs")
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);need(not any(out.iterdir()),"use fresh smoke directory")
    host=a.host_exe.resolve(strict=True) if a.host_exe else api["build"](a)[0]
    env=dict(os.environ,ROOTS_RAX_NATIVE_CACHE_DIR=str(root/"executables"),ROOTS_RAX_NATIVE_CACHE="1",
        ROOTS_RAX_NATIVE_CACHE_TEST_WAIT="1")
    report=dict(schema="roots.rax.executable-smoke.v1",programs=[],model_loaded=False)
    for i,g in enumerate(programs):
        folder=out/f"{i:03d}";folder.mkdir();row=dict(id=g["id"],model=g["model"],passed=False)
        try:
            pkg=check_program(root,g)
            q=P(g["qualification"].replace("\\","/"))
            src=under(root,q/"inputs.bin");oracle=under(root,q/"final.f32")
            with src.open("rb") as f:record=f.read(g["input_record_bytes"])
            with oracle.open("rb") as f:expected=f.read(g["output_record_bytes"])
            need(len(record)==g["input_record_bytes"] and len(expected)==g["output_record_bytes"],"short qualification record")
            changed=perturb_record(record,g["inputs"],a.delta)
            inp=folder/"inputs.bin";inp.write_bytes(record+changed+record+changed)
            result=folder/"output.f32";start=time.perf_counter()
            fields,keys=run(host,g["mode"],pkg,inp,result,env,folder/"invoke.log")
            elapsed=time.perf_counter()-start
            n=g["output_record_bytes"];raw=result.read_bytes()
            need(fields.get("cases")=="4" and fields.get("output_mode")=="final" and len(raw)==4*n,"smoke output extent")
            first,second,third,fourth=[raw[k*n:(k+1)*n] for k in range(4)]
            v=struct.unpack(f"<{n//4}f",first);w=struct.unpack(f"<{n//4}f",second)
            row.update(original_exact=first==expected,repeat_exact=first==third and second==fourth,
                changed_coordinates=sum(first[j:j+4]!=second[j:j+4] for j in range(0,n,4)),
                coordinates=n//4,max_abs_change=max(abs(x-y) for x,y in zip(v,w)),
                original_preview=list(v[:8]),perturbed_preview=list(w[:8]),elapsed_seconds=elapsed,
                native_calls=int(fields.get("native_calls","0")),native_keys=keys,
                passed=first==expected and first==third and second==fourth and first!=second and
                    bool(keys) and int(fields.get("native_calls","0"))>0)
        except (OSError,ValueError,RuntimeError,KeyError,subprocess.SubprocessError,struct.error) as exc:
            row["reason"]=str(exc)
        report["programs"].append(row);api["write_json"](out/"smoke-report.json",report)
        print(json.dumps(row,allow_nan=False),flush=True)
    return 0 if all(x["passed"] for x in report["programs"]) else 2

def self_test():
    assert final_records(b"aaaabbbbccccdddd",8,4,2)==b"bbbbdddd"
    assert extent([8,2816])==90112
    record=struct.pack("<2i3f",7,9,1.,2.,3.)
    changed=perturb_record(record,[dict(dtype="int32",shape=[2]),dict(dtype="float32",shape=[3])],0.25)
    assert changed[:8]==record[:8] and changed[8:]!=record[8:]
    try:final_records(b"short",8,4,2)
    except ValueError:pass
    else:raise AssertionError("invalid oracle accepted")
    print("roots_cognition_library_self_test=yes")
if __name__=="__main__":self_test()
