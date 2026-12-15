#!/usr/bin/env python3
"""Exercise the actual native group interface with nonzero Q8_0 projections.

Single-node invocations supply the oracle. The composed graph must reproduce
them exactly, including an internal producer edge and a shared external input.
No LLM, model file or prerecorded answers are involved.
"""
import json
import os
import pathlib
import struct
import subprocess
import sys
import tempfile


def require(ok,msg):
    if not ok:raise RuntimeError(msg)


def create(path,scale):
    rows=cols=32
    # Each row has one Q8_0 block. Use nonzero, distinct packed weights.
    weights=b"".join(struct.pack("<e32b",0.25,
        *[scale if j==i else ((i+j)%3-1) for j in range(cols)]) for i in range(rows))
    # One full-output placeholder fixture; invoke ignores fixture values.
    data=b"RAXCG002"+struct.pack("<9I",8,rows,cols,1,1,4,rows,1,1)
    path.write_bytes(data+struct.pack("<I",0)+weights+struct.pack("<i64f",0,*([0.0]*64)))


def main():
    require(len(sys.argv)==2,"expected rax-cognition-replay executable")
    exe=str(pathlib.Path(sys.argv[1]).resolve(strict=True))
    with tempfile.TemporaryDirectory(prefix="rax-group-gpu-") as tmp:
        root=pathlib.Path(tmp)
        env=dict(os.environ,ROOTS_RAX_NATIVE_CACHE_DIR=str(root/"cache"),
            ROOTS_RAX_NATIVE_CACHE_TEST_WAIT="1")
        for name,scale in (("a",5),("b",7),("c",9)):create(root/(name+".rxc"),scale)
        def call(args,success=True):
            proc=subprocess.run([exe,*map(str,args)],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                text=True,encoding="utf-8",errors="replace",timeout=300)
            require((proc.returncode==0)==success,proc.stdout)
            return proc.stdout
        def invoke(name,index,vec):
            path=root/f"{name}-{index}.bin";out=root/f"{name}-{index}.f32"
            path.write_bytes(struct.pack("<i",0)+vec)
            call([root/(name+".rxc"),"--invoke",path,out])
            return out.read_bytes()
        records=[];expected=[]
        for i in range(3):
            vec=struct.pack("<32f",*[((j+i*3)%13-6)*0.125 for j in range(32)])
            a=invoke("a",i,vec);b=invoke("b",i,vec);c=invoke("c",i,a)
            require(a!=b and c!=a and any(a),"degenerate nonzero fixture")
            records.append(vec+struct.pack("<3i",0,0,0))
            expected.append(a+b+c)
        manifest=root/"group.plan"
        manifest.write_text('RAXGROUP1 3 1\n"a.rxc" 0 0\n"b.rxc" 0 0\n"c.rxc" 1 0\n',encoding="utf-8")
        inputs=root/"inputs.bin";inputs.write_bytes(b"".join(records))
        out=root/"group.f32"
        log=call(["--group",manifest,inputs,out])
        require(out.read_bytes()==b"".join(expected),"group did not reproduce individual outputs")
        require("external_ports=1" in log and "direct_edges=1" in log and "model_loaded=no" in log,
                "missing group execution evidence")
        bad=root/"bad.plan";bad.write_text('RAXGROUP1 2 1\n"a.rxc" 1 1\n"b.rxc" 0 0\n',encoding="utf-8")
        call(["--group",bad,inputs,root/"bad.f32"],False)
        bad_ids=root/"bad-ids.bin";bad_ids.write_bytes(records[0][:-4]+struct.pack("<i",1))
        call(["--group",manifest,bad_ids,root/"bad-ids.f32"],False)
        print("rax_cognition_group_gpu_self_test=yes cases=3 full_coordinates=288 shared_ports=1 direct_edges=1")
    return 0


if __name__=="__main__":sys.exit(main())
