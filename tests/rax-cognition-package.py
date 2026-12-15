#!/usr/bin/env python3
"""Package observed routed RAX calls with only the original referenced weight blocks."""
import argparse
import hashlib
import json
import math
import pathlib
import runpy
import struct
import tempfile

MAGIC = b"RAXCG001"
CATALOG = runpy.run_path(str(pathlib.Path(__file__).resolve().parents[1] /
    "native" / "computational-tensor" / "spark-fixture.py"))["catalog"]

def package(fixture, model, output):
    f = json.loads(fixture.read_text(encoding="utf-8"))
    if f.get("schema") != "roots.rax.cognition.replay-fixture.v1":
        raise ValueError("unknown replay fixture schema")
    if f["model"] != model.name:
        raise ValueError("source model basename differs from recorded model")
    typ, rows, cols, experts, slots, route, width = (
        f[k] for k in ("type","rows","cols","experts","slots","route","sample_width"))
    if typ not in (12,13) or route not in (5,6) or not (
        16 <= rows <= 32768 and 256 <= cols <= 32768 and cols % 256 == 0
        and 1 <= slots <= min(experts,32) and 1 <= experts <= 1024 and width == 16):
        raise ValueError("unsupported replay geometry")
    cases = f["cases"]
    if not 1 <= len(cases) <= 4096:
        raise ValueError("replay case count")
    used = set()
    for case in cases:
        ids,x,y = case["expert_ids"],case["input"],case["expected_output_prefixes"]
        if (len(ids)!=slots or any(type(i) is not int or i<0 or i>=experts for i in ids)
                or len(x)!=cols or len(y)!=slots or any(len(s)!=width for s in y)
                or not all(math.isfinite(v) for v in x)
                or not all(math.isfinite(v) for s in y for v in s)):
            raise ValueError("invalid recorded case")
        used.update(ids)
    used = sorted(used)
    if used != f["expert_ids"]:
        raise ValueError("recorded expert inventory mismatch")
    size,base,entries,metadata = CATALOG(model)
    if metadata.get("split.count",1)!=1:
        raise ValueError("requires a single-file GGUF")
    dims,weight_type,offset=entries[f["binding"]]
    if dims not in ([cols,rows,experts],[cols,rows,experts,1]) or weight_type!=typ:
        raise ValueError("source tensor geometry differs from trace")
    one=rows*(cols//256)*(144 if typ==12 else 176)
    if one*len(used)>512*1024**2 or base+offset+one*experts>size:
        raise ValueError("weight extent or replay budget")
    if output.exists() or output.with_suffix(output.suffix+".json").exists():
        raise ValueError("use a fresh output filename")
    output.parent.mkdir(parents=True,exist_ok=True)
    temp=output.with_suffix(output.suffix+".tmp")
    hashes={}
    try:
        with model.open("rb") as source,temp.open("xb") as dst:
            dst.write(MAGIC)
            dst.write(struct.pack("<9I",typ,rows,cols,experts,slots,route,width,len(used),len(cases)))
            for i in used:
                source.seek(base+offset+i*one)
                data=source.read(one)
                if len(data)!=one:raise ValueError("short expert read")
                hashes[str(i)]=hashlib.sha256(data).hexdigest()
                dst.write(struct.pack("<I",i));dst.write(data)
            for case in cases:
                dst.write(struct.pack(f"<{slots}i",*case["expert_ids"]))
                dst.write(struct.pack(f"<{cols}f",*case["input"]))
                dst.write(struct.pack(f"<{slots*width}f",*(v for s in case["expected_output_prefixes"] for v in s)))
        temp.rename(output)
    finally:
        if temp.exists():temp.unlink()
    report=dict(schema="roots.rax.cognition.replay-package.v1",model=f["model"],binding=f["binding"],
                fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),expert_sha256=hashes,
                recorded_executable=f["observed_executable_key"],weight_bytes=one*len(used),
                original_tensor_bytes=one*experts,cases=len(cases),sample_coordinates=len(cases)*slots*width,
                admitted_cognitive_programs=0)
    output.with_suffix(output.suffix+".json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report

def self_test():
    # Verify source offset and sparse expert ordering without a real model.
    with tempfile.TemporaryDirectory() as td:
        root=pathlib.Path(td);model=root/"fixture.gguf";fixture=root/"fixture.json";out=root/"fixture.rxc"
        name=b"blk.21.ffn_gate_up_exps.weight"
        header=b"GGUF"+struct.pack("<IQQQ",3,1,0,len(name))+name+struct.pack("<I3QIQ",3,256,16,3,12,0)
        one=16*144
        model.write_bytes(header+b"\0"*((-len(header))%32)+b"\x01"*one+b"\x02"*one+b"\x03"*one)
        f=dict(schema="roots.rax.cognition.replay-fixture.v1",model=model.name,binding=name.decode(),type=12,
               rows=16,cols=256,experts=3,slots=2,route=5,sample_width=16,expert_ids=[0,2],
               observed_executable_key="synthetic",
               cases=[dict(expert_ids=[2,0],input=[0.0]*256,expected_output_prefixes=[[0.0]*16]*2)])
        fixture.write_text(json.dumps(f),encoding="utf-8")
        r=package(fixture,model,out);raw=out.read_bytes()
        assert raw[:8]==MAGIC and struct.unpack_from("<9I",raw,8)==(12,16,256,3,2,5,16,2,1)
        assert struct.unpack_from("<I",raw,44)==(0,) and raw[48:48+one]==b"\x01"*one
        assert struct.unpack_from("<I",raw,48+one)==(2,) and raw[52+one:52+2*one]==b"\x03"*one
        assert struct.unpack_from("<2i",raw,52+2*one)==(2,0)
        assert r["weight_bytes"]==one*2
    print("rax_cognition_package_self_test=yes")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture",type=pathlib.Path);p.add_argument("--model",type=pathlib.Path)
    p.add_argument("--out",type=pathlib.Path);p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:self_test();return
    if not all((a.fixture,a.model,a.out)):p.error("--fixture --model --out required")
    print(json.dumps(package(a.fixture,a.model,a.out),indent=2))

if __name__=="__main__":main()
