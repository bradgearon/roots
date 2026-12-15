"""Consolidate already qualified RAX packages without opening the teacher GGUF.

Preserve original expert IDs, exact packed bytes, and every full-output case.
A consolidated package is admitted only after fresh standalone native replay.
The original catalog and files are never changed or removed.
"""
import argparse
import collections
import hashlib
import json
import os
import pathlib
import shutil
import struct
import subprocess
import tempfile

P=pathlib.Path
FORMATS={6:(32,22),8:(32,34),12:(256,144),13:(256,176),14:(256,210)}
CAP=512*1024**2

def need(condition, message):
    if not condition:raise ValueError(message)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def inside(root, name):
    p=(root/name).resolve(strict=True)
    need(root in p.parents and p.is_file(),"package leaves source run directory")
    return p

def exact_read(f,n):
    data=f.read(n)
    need(len(data)==n,"truncated package")
    return data

def read_package(path,manifest):
    with path.open("rb") as f:
        magic=exact_read(f,8)
        dense=magic==b"RAXCG002"
        need(dense or magic==b"RAXCG001","unsupported package magic")
        t,r,c,e,s,route,w,n,k=struct.unpack("<9I",exact_read(f,36))
        need(t in FORMATS and 1<=r<=(262144 if dense else 65536)
            and 1<=c<=65536 and 1<=e<=1024 and 1<=s<=min(e,32)
            and 1<=n<=e and 1<=k<=4096 and w==r,"invalid or partial-output package")
        need((dense and e==s==n==1 and route in ((5,6) if t in (12,13) else (3,4)))
            or (not dense and t in (12,13) and route in (5,6)),"unsupported execution route")
        block,stride=FORMATS[t]
        need(c%block==0,"invalid quantized row geometry")
        one=r*(c//block)*stride
        record=4*(s+c+s*r)
        need(n*one<=CAP and k*record<=CAP and path.stat().st_size==44+n*(4+one)+k*record,
             "invalid package extent")
        need(manifest["weight_bytes"]==n*one and manifest["cases"]==k
            and manifest["sample_coordinates"]==k*s*r
            and manifest["full_output_oracle"] and manifest["execution_kind"]==("dense" if dense else "routed"),
            "package manifest extent mismatch")
        blocks={}
        for _ in range(n):
            i,=struct.unpack("<I",exact_read(f,4))
            need(i<e and i not in blocks,"invalid original expert ID")
            data=exact_read(f,one)
            need(digest(data)==manifest["expert_sha256"].get(str(i)),"expert bytes differ from recorded manifest")
            blocks[i]=data
        need(set(map(str,blocks))==set(manifest["expert_sha256"]),"expert inventory mismatch")
        cases=[]
        for _ in range(k):
            raw=exact_read(f,record)
            need(all(i in blocks for i in struct.unpack_from(f"<{s}i",raw)),"record references absent expert")
            cases.append(raw)
        need(not f.read(1),"trailing package data")
        return magic,(t,r,c,e,s,route,w),blocks,cases

def merge(inputs,output):
    magic=None;geometry=None;blocks={};cases=[];references=[]
    identity=None;total=0
    for path,fragment in inputs:
        manifest=fragment["manifest"]
        ident=(manifest["model"],manifest["source_file"],manifest["binding"],tuple(fragment["geometry"]))
        if identity is None:identity=ident
        need(ident==identity,"cannot merge different source bindings")
        m,g,b,records=read_package(path,manifest)
        if magic is None:magic,geometry=m,g
        need(m==magic and g==geometry and tuple(g[:6])==ident[3],"incompatible replay geometry")
        start=len(cases)
        for i,data in b.items():
            need(i not in blocks or blocks[i]==data,"conflicting original expert weight bytes")
            blocks.setdefault(i,data)
        cases.extend(records)
        total+=manifest["weight_bytes"]
        references.append(dict(skill=fragment["skill"],source_package=fragment["package"],
            source_expert_ids=sorted(b),first_case=start,case_count=len(records),
            evidence=fragment.get("heldout_effect"),recognition=fragment.get("validation_answer")))
        need(sum(map(len,blocks.values()))<=CAP and len(cases)<=4096
            and sum(map(len,cases))<=CAP,"merged package exceeds replay budget")
    need(magic is not None and cases,"no input fragments")
    with output.open("xb") as f:
        f.write(magic+struct.pack("<9I",*geometry,len(blocks),len(cases)))
        for i,b in sorted(blocks.items()):f.write(struct.pack("<I",i)+b)
        for record in cases:f.write(record)
    t,r,c,e,s,route,w=geometry
    weight=sum(map(len,blocks.values()))
    return dict(schema="roots.rax.cognition.consolidated.v1",model=identity[0],
        source_file=identity[1],binding=identity[2],geometry=list(geometry[:6]),
        weight_bytes=weight,source_weight_bytes=total,redundant_weight_bytes=total-weight,
        expert_sha256={str(i):digest(b) for i,b in sorted(blocks.items())},
        cases=len(cases),sample_coordinates=len(cases)*s*r,source_fragments=references,
        independently_solves_task=False,admitted_cognitive_programs=0),cases[-1]

def qualify(package,receipt,last,replay,cache):
    env=dict(os.environ,ROOTS_RAX_NATIVE_CACHE_DIR=str(cache),
        ROOTS_RAX_NATIVE_CACHE="1",ROOTS_RAX_NATIVE_CACHE_TEST_WAIT="1")
    folder=package.parent
    def call(args,log):
        r=subprocess.run([str(replay),*map(str,args)],env=env,stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",timeout=900)
        (folder/log).write_text(r.stdout,encoding="utf-8")
        return r
    r=call([package],"replay.log")
    lines=[l for l in r.stdout.splitlines() if l.startswith("rax_cognition_projection_replay=")]
    fields=dict(w.split("=",1) for w in lines[-1].split() if "=" in w) if lines else {}
    n=receipt["sample_coordinates"]
    exact=(r.returncode==0 and fields.get("rax_cognition_projection_replay")=="yes"
        and fields.get("exact_samples")==f"{n}/{n}" and fields.get("full_output_oracle")=="yes"
        and fields.get("model_loaded")=="no")
    invoked=False
    if exact:
        _,rows,cols,_,slots,_=receipt["geometry"]
        offset=4*(slots+cols)
        inp=folder/"invoke-input.bin";out=folder/"invoke-output.f32"
        inp.write_bytes(last[:offset])
        call_result=call([package,"--invoke",inp,out],"invoke.log")
        invoked=call_result.returncode==0 and out.is_file() and out.read_bytes()==last[offset:]
    keys=sorted({word.split("=",1)[1] for line in r.stdout.splitlines()
        if line.startswith("rax_cognition_replay_case=") for word in line.split()
        if word.startswith("executable=") and word!="executable=static"})
    artifacts=[]
    for key in keys:
        need(P(key).name==key,"invalid executable cache key")
        src=cache/(key+".rax")
        if src.is_file():
            dest=folder/"executables"/src.name;dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(src,dest);artifacts.append(str(dest.relative_to(folder)))
    receipt.update(full_projection_replay_qualified=exact,callable_interface_qualified=invoked,
        native_artifacts_qualified=exact and invoked and int(fields.get("native_calls","0"))>0
            and bool(keys) and len(keys)==len(artifacts),replay=fields,executables=artifacts)

def consolidate(catalog,out,replay,cache):
    source=catalog.resolve(strict=True).parent
    data=json.loads(catalog.read_text(encoding="utf-8"))
    need(data.get("schema")=="roots.rax.fragment-catalog.v1","unsupported source catalog")
    out=out.resolve();out.mkdir(parents=True,exist_ok=True)
    need(not any(out.iterdir()),"use a fresh consolidation directory")
    cache.mkdir(parents=True,exist_ok=True)
    by=collections.defaultdict(list)
    for item in data["fragments"]:
        if not (item.get("native_artifacts_qualified") and item.get("callable_interface_qualified")):continue
        m=item["manifest"]
        by[(m["source_file"],m["model"],item["binding"],tuple(item["geometry"]))].append(item)
    results=[]
    for i,items in enumerate(by.values()):
        folder=out/f"{i:03d}";folder.mkdir()
        package=folder/"fragment.rxc"
        try:
            receipt,last=merge([(inside(source,f["package"]),f) for f in items],package)
            receipt["package"]=str(package.relative_to(out))
            qualify(package,receipt,last,replay,cache)
        except (OSError,ValueError,KeyError,subprocess.SubprocessError) as exc:
            receipt=dict(binding=items[0]["binding"],native_artifacts_qualified=False,reason=str(exc))
        results.append(receipt)
        (folder/"receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")
        print("rax_cognition_consolidated="+("yes" if receipt["native_artifacts_qualified"] else "no")
            +" binding="+receipt["binding"],flush=True)
    qualified=[r for r in results if r["native_artifacts_qualified"]]
    report=dict(schema="roots.rax.cognition.consolidation-report.v1",source_catalog=str(catalog.resolve()),
        fragments=results,qualified=len(qualified),source_weight_bytes=sum(r["source_weight_bytes"] for r in qualified),
        canonical_weight_bytes=sum(r["weight_bytes"] for r in qualified),
        avoidable_weight_bytes=sum(r["redundant_weight_bytes"] for r in qualified),
        original_files_retained=True,admitted_cognitive_programs=0)
    (out/"consolidation-report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    (out/"catalog.json").write_text(json.dumps(dict(schema="roots.rax.consolidated-catalog.v1",
        fragments=qualified,source_catalog=str(catalog.resolve()),admitted_cognitive_programs=0),indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="fragments"},indent=2))
    return 0 if qualified else 2

def self_test():
    with tempfile.TemporaryDirectory() as temp:
        root=P(temp)
        g=(12,16,256,3,2,5,16);one=16*144
        def example(name,ids,weight):
            p=root/(name+".rxc")
            raw=struct.pack("<2i288f",*ids,*([0.0]*288))
            blocks={i:bytes([weight if i==1 else i+1])*one for i in ids}
            p.write_bytes(b"RAXCG001"+struct.pack("<9I",*g,len(ids),1)
                +b"".join(struct.pack("<I",i)+b for i,b in sorted(blocks.items()))+raw)
            m=dict(model="fixture.gguf",source_file="fixture.gguf",binding="test",execution_kind="routed",
                full_output_oracle=True,weight_bytes=one*len(ids),cases=1,sample_coordinates=32,
                expert_sha256={str(i):digest(b) for i,b in blocks.items()})
            return p,dict(manifest=m,geometry=list(g[:6]),skill=name,package=p.name)
        a=example("a",[0,1],2);b=example("b",[1,2],2)
        out=root/"merged.rxc";r,last=merge([a,b],out)
        need(r["weight_bytes"]==one*3 and r["redundant_weight_bytes"]==one and r["cases"]==2,"merge counts")
        need(struct.unpack_from("<9I",out.read_bytes(),8)==(*g,3,2),"merged header")
        need(out.read_bytes().endswith(last),"case preservation")
        conflicting=example("conflict",[1,2],9)
        try:merge([a,conflicting],root/"bad.rxc")
        except ValueError:pass
        else:raise AssertionError("accepted conflicting weight")
        a[0].write_bytes(a[0].read_bytes()[:-1])
        try:merge([a,b],root/"short.rxc")
        except ValueError:pass
        else:raise AssertionError("accepted truncated package")
    print("roots_cognition_consolidation_self_test=yes")

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog",type=P);p.add_argument("--out",type=P)
    p.add_argument("--replay-exe",type=P,default=P(__file__).resolve().parents[1]/"build/rax-cognition-replay/Release/rax-cognition-replay.exe")
    p.add_argument("--cache-dir",type=P);p.add_argument("--self-test",action="store_true")
    a=p.parse_args(argv)
    if a.self_test:self_test();return 0
    if not a.catalog or not a.out:p.error("--catalog and --out required")
    return consolidate(a.catalog,a.out,a.replay_exe.resolve(strict=True),
        (a.cache_dir or a.catalog.resolve().parent/"executables").resolve())

if __name__=="__main__":raise SystemExit(main())
