"""Exercise the sizing sweep's configuration and qualification gates."""
import argparse
import copy
import importlib.util
from pathlib import Path

spec=importlib.util.spec_from_file_location("tune",Path(__file__).with_name("vulkan-stream-tune.py"))
t=importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)

assert t.REQUEST_SIZE_CONFIGS==[(8192,32,256),(16384,16,256),(32768,8,256),(65536,4,256)]
assert t.parse_config("16384:4")== (16384,4,64)
for c in t.REQUEST_SIZE_CONFIGS:
    assert t.parse_config(":".join(map(str,c)))==c
for value in ("65537:4:256","65536:5:256","16384:16:128","8192:33:256","65536:4:257","foo","8192:8:64:1"):
    try:
        t.parse_config(value)
    except argparse.ArgumentTypeError:
        pass
    else:
        raise AssertionError(value)

def fixture(c,verify):
    k,d,m=c
    n=4*2**30
    record={"requests":n//(k*1024),"configured_depth":d,"chunk_bytes":k*1024,
            "effective_chunk_bytes":k*1024,"effective_depth":d,"peak_pending":d,
            "inflight_budget_bytes":m*2**20,"inflight_limit_bytes":d*k*1024,
            "peak_pending_bytes":d*k*1024}
    return {"outputs":[{"tokens":[1,2,3]}],"portable_vulkan_storage":{
        "candidate_bytes":n,"unbuffered_bytes":n,"completed_bytes":n,
        "verified_bytes":n if verify else 0,"fast_bytes":0 if verify else n,
        "activation_count":1,"read_ms":800,"stream":{"enabled":1},
        "sector_allocation":{"planned":719},"tensors":719,"queue":{"records":[record]}}}

for c in t.REQUEST_SIZE_CONFIGS:
    for verify in (True,False):
        r=fixture(c,verify)
        mapped={"outputs":[{"tokens":[1,2,3]}]}
        assert t.qualify(r,mapped,c,verify)
        assert not t.qualify(r,mapped,c,not verify)
        for field,val in (("effective_chunk_bytes",4096),("effective_depth",1),
                          ("inflight_budget_bytes",64*2**20),("peak_pending_bytes",257*2**20),
                          ("inflight_limit_bytes",1)):
            wrong=copy.deepcopy(r)
            wrong["portable_vulkan_storage"]["queue"]["records"][0][field]=val
            assert not t.qualify(wrong,mapped,c,verify),field
        wrong=copy.deepcopy(r)
        wrong["portable_vulkan_storage"]["fallback_bytes"]=1
        assert not t.qualify(wrong,mapped,c,verify)
        assert not t.qualify(r,{"outputs":[{"tokens":[2,3]}]},c,verify)
print("Fixed-budget request-size parsing and qualification checks passed.")
