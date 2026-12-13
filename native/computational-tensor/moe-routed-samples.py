"""Select real routed experts and qualify their actual GGUF projection tiles.

The sample is diagnostic only. Keep the router and model file unchanged.
The representation recommendation is a size/weight-error gate, not an
installed replacement or a guarantee of full-model accuracy or speed.
"""
from collections import Counter, defaultdict
import math
import pathlib
import re
import runpy
import subprocess

HERE=pathlib.Path(__file__).resolve().parent

def select_samples(records, directory, registry):
    frequency=defaultdict(Counter)
    counts={}
    for prompt,step,layer,experts,ids in records:
        if layer in counts and counts[layer]!=experts:
            raise ValueError("expert count changed in trace")
        counts[layer]=experts
        frequency[layer].update(ids)
    if not frequency:
        raise ValueError("no autoregressive expert routes")
    layers=sorted(frequency)
    chosen=sorted({layers[0],layers[len(layers)//2],layers[-1]})
    samples=[]
    for layer in chosen:
        expert=min(frequency[layer],key=lambda e:(-frequency[layer][e],e))
        prefix=f"blk.{layer}."
        eligible=[]
        for name,(dims,typ,offset) in directory.items():
            if not name.startswith(prefix) or not name.endswith("_exps.weight"):
                continue
            if len(dims)!=3 or dims[2]!=counts[layer]:
                raise ValueError("unexpected expert tensor shape: "+name)
            if typ not in registry:
                print(f"moe_expert_native_only=yes tensor={name} type_id={typ} reason=no_row_decoder",flush=True)
                continue
            if dims[0]%registry[typ][1]:
                raise ValueError("expert row alignment")
            alignment=math.lcm(registry[typ][1],256)
            cols=min(1024,dims[0])//alignment*alignment
            rows=min(128,dims[1])
            if cols and rows:
                eligible.append((name,typ,offset,dims,rows,cols))
        if not eligible:
            raise ValueError("no decodable expert projections for layer "+str(layer))
        if len(eligible)>4:
            raise ValueError("unexpected routed projection count")
        for name,typ,offset,dims,rows,cols in sorted(eligible):
            samples.append((layer,expert,frequency[layer][expert],name,typ,offset,dims,rows,cols))
    return samples

def size_decision(stdout, rows, source_bytes, cap=.025):
    # RIX1 record header/checksum is 48 bytes, per 32-row record in
    # roots-rix-quant-check. Both stored and expanded packed sizes must
    # save at least 5% relative to source. No timing comparison with
    # the original native kernel is inferred.
    choices=[]
    for line in stdout.splitlines():
        if not line.startswith("rix_quant_profile=accept "):
            continue
        fields=dict(token.split("=",1) for token in line.split() if "=" in token)
        if fields.get("policy")!="device" or fields.get("validated")!="yes" or fields.get("exact_encoded_parity")!="yes":
            continue
        if int(fields["source_bytes"])!=source_bytes:
            raise ValueError("benchmark source extent mismatch")
        target=float(fields["target"])
        measured=float(fields["measured_weight_nrmse"])
        inner=int(fields["inner_bytes"])
        stored=int(fields["wire_bytes"])+48*((rows+31)//32)
        if (0<=measured<=target<=cap and 0<inner<=source_bytes*.95 and 0<stored<=source_bytes*.95):
            choices.append((stored,inner,measured,target))
    return min(choices) if choices else None

def self_test():
    records=[(0,1,0,8,[3,2]),(0,2,0,8,[3,1]),(0,1,6,8,[4,5]),(0,1,12,8,[7,6])]
    directory={f"blk.{i}.ffn_gate_up_exps.weight":([1024,128,8],12,i*100) for i in (0,6,12)}
    directory["blk.0.ffn_gate_inp.weight"]=([1024,8],0,0)
    samples=select_samples(records,directory,{12:("q4_K",256,144)})
    assert len(samples)==3 and samples[0][1]==3 and samples[0][2]==2 and samples[-1][1]==6
    sample="rix_quant_profile=accept policy=device source_bytes=10000 target=0.025 measured_weight_nrmse=0.024 inner_bytes=8000 wire_bytes=7900 exact_encoded_parity=yes validated=yes"
    assert size_decision(sample,128,10000)==(8092,8000,.024,.025)
    assert size_decision(sample.replace("8000","9600"),128,10000) is None
    assert size_decision(sample.replace("0.025","0.05"),128,10000) is None
    print("moe_routed_sample_self_test=yes validated=yes",flush=True)

def qualify(model, trace, importer, benchmark, scratch, env):
    self_test()
    records=list(runpy.run_path(str(HERE/"route-policy.py"))["read"](trace))
    inventory=runpy.run_path(str(HERE/"quant-variant-worker.py"))
    catalog=runpy.run_path(str(HERE/"spark-fixture.py"))["catalog"]
    registry={}
    for line in subprocess.check_output([str(importer),"--types"],text=True,env=env,timeout=30).splitlines():
        if line.startswith("type "):
            _,i,name,block,width=line.split()
            registry[int(i)]=(name,int(block),int(width))
    if not registry:raise ValueError("empty decoder registry")
    size,base,directory,meta=inventory["checked_catalog"](catalog,model,registry)
    samples=select_samples(records,directory,registry)
    print(f"moe_routed_tiles=yes layers={len(set(s[0] for s in samples))} projections={len(samples)} actual_router_ids=yes",flush=True)
    keep=candidates=0
    for layer,expert,requests,name,typ,offset,dims,rows,cols in samples:
        t,block,width=registry[typ]
        source_bytes=rows*cols//block*width
        out=scratch/"routed-tile.bin"
        print(f"moe_routed_tile=yes layer={layer} expert={expert} requests={requests} tensor={name} type={t} rows={rows} cols={cols}",flush=True)
        subprocess.run([str(importer),str(model),str(out),str(typ),str(base+offset),str(dims[0]),str(dims[1]),str(dims[2]),str(expert),str(rows),str(cols)],check=True,env=env,timeout=60)
        result=subprocess.run([str(benchmark),str(out),t,str(source_bytes)],text=True,capture_output=True,env=env,timeout=240)
        print(result.stdout,end="",flush=True)
        if result.stderr:print(result.stderr,end="",flush=True)
        result.check_returncode()
        decision=size_decision(result.stdout,rows,source_bytes)
        if decision:
            stored,inner,err,target=decision
            candidates+=1
            print(f"moe_representation_sample=yes tensor={name} expert={expert} decision=rix_candidate native_bytes={source_bytes} archive_bytes={stored} inner_bytes={inner} nrmse={err:.8g} target={target} full_model_replacement=no",flush=True)
        else:
            keep+=1
            print(f"moe_representation_sample=yes tensor={name} expert={expert} decision=keep_native native_bytes={source_bytes} full_model_replacement=no",flush=True)
        out.unlink()
    print(f"moe_routed_quant_qualification=yes samples={len(samples)} native_keep={keep} rix_candidates={candidates} actual_expert_ids=yes live_dispatch=no validated=yes",flush=True)
