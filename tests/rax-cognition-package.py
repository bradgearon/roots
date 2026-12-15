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

def package(fixture, model, output, allow_renamed_model=False):
    f = json.loads(fixture.read_text(encoding="utf-8"))
    if f.get("schema") != "roots.rax.cognition.replay-fixture.v1":
        raise ValueError("unknown replay fixture schema")
    if f["model"] != model.name and not allow_renamed_model:
        raise ValueError(f"recorded model {f['model']!r} differs from selected file {str(model)!r}; "
                         "select the original GGUF, or use --allow-renamed-model only for the same original bytes")
    typ, rows, cols, experts, slots, route, width = (
        f[k] for k in ("type","rows","cols","experts","slots","route","sample_width"))
    dense = f.get("execution_kind") == "dense"
    vectors=f.get("input_vectors",1)
    extended=not dense and (vectors!=1 or typ not in (12,13) or route not in (5,6))
    formats = {6:(32,22),8:(32,34),12:(256,144),13:(256,176),14:(256,210)}
    if typ not in formats:
        raise ValueError("unsupported replay weight type")
    block,stride = formats[typ]
    if not (1 <= rows <= (262144 if dense else 65536) and block <= cols <= 65536
            and cols % block == 0 and 1 <= slots <= min(experts,32)
            and 1 <= experts <= 1024 and 1 <= width <= rows and width in (16,rows)
            and type(vectors) is int and vectors in (1,slots)
            and ((dense and experts==slots==vectors==1 and route in ((5,6) if typ in (12,13) else (3,4)))
                 or (not dense and route in ((4,5,6) if typ in (12,13) else (4,))))):
        raise ValueError("unsupported replay geometry")
    cases = f["cases"]
    if not 1 <= len(cases) <= 4096:
        raise ValueError("replay case count")
    used = set()
    for case in cases:
        ids,x,y = case["expert_ids"],case["input"],case["expected_output_prefixes"]
        if (len(ids)!=slots or any(type(i) is not int or i<0 or i>=experts for i in ids)
                or len(x)!=cols*vectors or len(y)!=slots or any(len(s)!=width for s in y)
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
    shapes=([cols,rows],[cols,rows,1],[cols,rows,1,1]) if dense else ([cols,rows,experts],[cols,rows,experts,1])
    if dims not in shapes or weight_type!=typ:
        raise ValueError("source tensor geometry differs from trace")
    one=rows*(cols//block)*stride
    if (one*len(used)>512*1024**2 or base+offset+one*experts>size
            or len(cases)*(slots+cols*vectors+slots*width)*4>512*1024**2):
        raise ValueError("weight extent or replay budget")
    if output.exists() or output.with_suffix(output.suffix+".json").exists():
        raise ValueError("use a fresh output filename")
    output.parent.mkdir(parents=True,exist_ok=True)
    temp=output.with_suffix(output.suffix+".tmp")
    hashes={}
    try:
        with model.open("rb") as source,temp.open("xb") as dst:
            dst.write(b"RAXCG002" if dense else b"RAXCG003" if extended else MAGIC)
            dst.write(struct.pack("<9I",typ,rows,cols,experts,slots,route,width,len(used),len(cases)))
            if extended:dst.write(struct.pack("<I",vectors))
            for i in used:
                source.seek(base+offset+i*one)
                data=source.read(one)
                if len(data)!=one:raise ValueError("short expert read")
                hashes[str(i)]=hashlib.sha256(data).hexdigest()
                dst.write(struct.pack("<I",i));dst.write(data)
            for case in cases:
                dst.write(struct.pack(f"<{slots}i",*case["expert_ids"]))
                dst.write(struct.pack(f"<{cols*vectors}f",*case["input"]))
                dst.write(struct.pack(f"<{slots*width}f",*(v for s in case["expected_output_prefixes"] for v in s)))
        temp.rename(output)
    finally:
        if temp.exists():temp.unlink()
    report=dict(schema="roots.rax.cognition.replay-package.v1",model=f["model"],binding=f["binding"],
                fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),expert_sha256=hashes,
                execution_kind="dense" if dense else "routed",input_vectors=vectors,full_output_oracle=width==rows,
                source_file=str(model.resolve()),recorded_executable=f["observed_executable_key"],weight_bytes=one*len(used),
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
        dense=root/"dense.gguf";dout=root/"dense.rxc"
        dn=b"unfamiliar.projection"
        dh=b"GGUF"+struct.pack("<IQQQ",3,1,0,len(dn))+dn+struct.pack("<I2QIQ",2,32,16,8,0)
        dense.write_bytes(dh+b"\0"*((-len(dh))%32)+b"\x04"*(16*34))
        f.update(model=dense.name,binding=dn.decode(),execution_kind="dense",type=8,
            rows=16,cols=32,experts=1,slots=1,route=4,sample_width=16,expert_ids=[0],
            cases=[dict(expert_ids=[0],input=[0.0]*32,expected_output_prefixes=[[0.0]*16])])
        fixture.write_text(json.dumps(f),encoding="utf-8")
        dr=package(fixture,dense,dout)
        assert dout.read_bytes()[:8]==b"RAXCG002" and dr["weight_bytes"]==16*34
        assert dr["full_output_oracle"] and dr["execution_kind"]=="dense"
        routed=root/"routed.gguf";rout=root/"routed.rxc"
        rn=b"unfamiliar.routed"
        rh=b"GGUF"+struct.pack("<IQQQ",3,1,0,len(rn))+rn+struct.pack("<I3QIQ",3,32,16,3,8,0)
        routed.write_bytes(rh+b"\0"*((-len(rh))%32)+b"\x05"*(16*34*3))
        f.update(model=routed.name,binding=rn.decode(),execution_kind="routed",experts=3,
            slots=2,input_vectors=2,expert_ids=[0,2],
            cases=[dict(expert_ids=[2,0],input=[1.0]*32+[2.0]*32,expected_output_prefixes=[[0.0]*16]*2)])
        fixture.write_text(json.dumps(f),encoding="utf-8")
        rr=package(fixture,routed,rout);raw=rout.read_bytes()
        assert raw[:8]==b"RAXCG003" and struct.unpack_from("<10I",raw,8)==(8,16,32,3,2,4,16,2,1,2)
        assert len(raw)==48+2*(4+16*34)+4*(2+64+32) and rr["input_vectors"]==2
        assert struct.unpack_from("<64f",raw,48+2*(4+16*34)+8)==tuple([1.0]*32+[2.0]*32)
    print("rax_cognition_package_self_test=yes dense=yes routed=yes")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture",type=pathlib.Path);p.add_argument("--model",type=pathlib.Path)
    p.add_argument("--out",type=pathlib.Path);p.add_argument("--self-test",action="store_true")
    p.add_argument("--allow-renamed-model",action="store_true",
                   help="explicitly accept a renamed copy; exact replay remains mandatory")
    a=p.parse_args()
    if a.self_test:self_test();return
    if not all((a.fixture,a.model,a.out)):p.error("--fixture --model --out required")
    print(json.dumps(package(a.fixture,a.model,a.out,a.allow_renamed_model),indent=2))

if __name__=="__main__":main()
