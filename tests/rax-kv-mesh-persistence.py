#!/usr/bin/env python3
"""Two-process real GGUF qualification: isolated archive, exact memo + mesh."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"native/memory-fabric"))
from rax_http_backend import RaxDecoder

def require(ok,message):
    if not ok:raise RuntimeError(message)

def run(a,archive,policy,expected=None):
    env=dict(os.environ,ROOTS_RAX_PERSIST_DIR=str(archive),
        ROOTS_RAX_KV_VMM="1",ROOTS_RAX_ATTENTION="mesh",
        ROOTS_RAX_FIXED_PROFILE="auto",ROOTS_RAX_DENSE_MEMO_POLICY=policy,
        ROOTS_RAX_DENSE_MEMO_STORAGE="gpu",ROOTS_RAX_OPERATION_MEMO_MIB=str(a.memo_mib),
        ROOTS_RAX_REQUALIFY="1",ROOTS_RAX_FIXED_VERIFY_TOKENS="24")
    for key in ("ROOTS_RAX_PERSIST_ARCHIVE","ROOTS_RAX_COGNITION_TRACE",
                "ROOTS_RAX_FIXED_VERIFY_PROMPT","ROOTS_RAX_FIXED_VERIFY_MODE"):
        env.pop(key,None)
    start=time.monotonic()
    decoder=RaxDecoder(a,env=env,diagnostic_stream=sys.stderr)
    try:
        status=decoder.status_data
        startup=(time.monotonic()-start)*1000
        require(status.get("kv_owner")=="rax_vmm","elastic KV owner missing")
        require(status.get("rax_attention_policy")=="mesh","mesh policy missing")
        if policy=="exact":
            require(status.get("rax_admitted")=="yes","exact projection qualification failed")
            require(status.get("dense_memo_enabled")=="yes" and status.get("dense_memo_storage")=="gpu",
                "GPU dense memo was not admitted")
            require(status.get("dense_memo_persistent")=="yes","dense archive not enabled")
        restored=int(status.get("dense_memo_restored_records",0))
        if expected is not None:require(restored>0,"fresh process did not restore actual records")
        body=dict(prompt=a.prompt,prompt_mode="chat",n_predict=a.tokens,temperature=0)
        samples=[]
        for i in range(2):
            row=decoder.complete(body)
            t=row["telemetry"]
            require(t.get("rax_kv_mesh_nodes",0)>0 or (i and samples[0]["telemetry"].get("rax_kv_mesh_nodes",0)>0),
                "no live mesh submissions")
            if policy=="exact":require(t.get("dense_memo_lookups",0)>0,"no actual dense operation lookups")
            if expected is not None:require((row["tokens"],row["stop"])==expected,"restart token parity failed")
            if samples:require((row["tokens"],row["stop"])==(samples[0]["tokens"],samples[0]["stop"]),"repeat token parity failed")
            samples.append(row)
            print("rax_mesh_real_sample="+json.dumps(dict(policy=policy,restored=restored,startup_ms=startup,
                sample=i,telemetry=t)),flush=True)
        if policy=="exact":
            require(samples[-1]["telemetry"].get("dense_memo_hits",0)>0,"repeated request had no exact hits")
            require(samples[-1]["telemetry"].get("dense_memo_queued_records",0)>0 or restored>0,
                "no persistent work queued or restored")
        return (samples[0]["tokens"],samples[0]["stop"]),restored
    finally:
        decoder.close()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--host",type=Path,required=True)
    p.add_argument("--memo-mib",type=int,default=256)
    p.add_argument("--context",type=int,default=8192)
    p.add_argument("--tokens",type=int,default=128)
    p.add_argument("--prompt",default="Explain how a mechanical clock works in detail.")
    p.add_argument("--gpu-layers",type=int,default=30)
    p.add_argument("--threads",type=int,default=20)
    p.add_argument("--threads-batch",type=int,default=24)
    p.add_argument("--selection",default="gpu@auto+elastic+workers")
    p.add_argument("--performance-control",action="store_true")
    a=p.parse_args()
    a.gguf=a.model.resolve(strict=True);a.exe=a.host.resolve(strict=True);a.prompt_mode="chat";a.verbose=True
    with tempfile.TemporaryDirectory(prefix="rax-mesh-qualify-") as tmp:
        archive=Path(tmp)
        expected,restored=run(a,archive,"exact")
        require(restored==0,"isolated initial archive not empty")
        run(a,archive,"exact",expected)
        if a.performance_control:run(a,archive,"performance")
    print("rax_dense_gpu_persistence_qualification=passed",flush=True)

if __name__=="__main__":main()
