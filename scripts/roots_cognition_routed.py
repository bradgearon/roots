"""Discover and qualify routed projection boundaries, including per-expert inputs.

Reconstruct exact observed tensor/view connections, never equate compatible
shapes with dataflow. A paired projection receipt is not an executable chain.
"""
import argparse
import collections
import json
import math
import os
import pathlib
import struct
import subprocess
from types import SimpleNamespace

from roots_cognition_bridges import original_cases
from roots_cognition_mixed import load_run, trace_path, recapture_args

P=pathlib.Path
FORMATS={6:32,8:32,12:256,13:256,14:256}
VIEW_OPS={"VIEW","RESHAPE","PERMUTE","TRANSPOSE"}
CAP=32*1024*1024

def need(ok,msg):
    if not ok:raise ValueError(msg)

def packed(values):
    return struct.pack(f"<{len(values)}f",*values)

def geometry(r):
    return tuple(r[k] for k in ("type","rows","cols","experts","slots","input_vectors"))

def validate_item(item):
    obs=item["observed"];v=obs["intervention"];rows=v.get("routed_boundaries",[])
    need(rows and len(rows)<=256,"no routed observations; use native routed capture")
    seen={};orders=set()
    for r in rows:
        typ,n,k,e,s,iv=geometry(r)
        name=r["binding"]
        need(name and name not in seen and r["origin"] in ("mapped_rax","stock_cuda"),"ambiguous routed source")
        need(1<=n<=65536 and 1<=k<=65536 and 1<e<=1024 and 1<=s<=min(e,32) and iv in (1,s),
             "routed shape")
        need(all(type(r[x]) is int and r[x]>0 for x in ("input_slot","output_slot","weight_slot","ids_slot")),
             "missing tensor identities")
        need(len(r["input"])==k*iv and len(r["output"])==n*s and len(r["expert_ids"])==s
            and all(type(i) is int and 0<=i<e for i in r["expert_ids"])
            and all(map(math.isfinite,r["input"])) and all(map(math.isfinite,r["output"])),"invalid routed values")
        order=r["observation_order"]
        need(type(order) is int and order>=0 and order not in orders,"duplicate routed observation order")
        orders.add(order)
        if r["origin"]=="mapped_rax":
            event=obs["sites"].get(name)
            need(event and (event["type"],event["rows"],event["cols"],event["experts"],event["route_slots"],1)==geometry(r)
                and event["route"]==r["route"] and event["input_slot"]==r["input_slot"]
                and event["output_slot"]==r["output_slot"] and event["expert_ids"]==r["expert_ids"],
                "mapped snapshot differs from actual audited dispatch")
            need(packed(obs["vectors"][name])==packed(r["input"]),"mapped full input differs")
            need(len(event["expert_y"])==s and n>=16 and all(
                packed(event["expert_y"][j])==packed(r["output"][j*n:j*n+16]) for j in range(s)),
                "mapped full output disagrees with recorded expert samples")
        else:
            need(name not in obs["sites"] and r["route"]==0,"stock projection mislabeled as native")
        seen[name]=r
    nbytes=sum(4*(len(r["input"])+len(r["output"])+len(r["expert_ids"])) for r in rows)
    need(nbytes==v["routed_capture_bytes"] and nbytes<=CAP,"routed capture extent")
    bridge_order=v.get("bridge_observations",[])
    need(len(bridge_order)==len(item["records"]),"bridge sequence missing")
    for r,o in zip(item["records"],bridge_order):
        need(r.output.slot==o["slot"] and type(o["order"]) is int and o["order"]>=0 and o["order"] not in orders,
             "bridge observation sequence mismatch")
        orders.add(o["order"])
    need(orders==set(range(len(orders))),"incomplete observation order")
    return seen

def symbolic_paths(source,graph,outputs):
    """Nearest upstream routed output along symbolic ancestry, not verified values."""
    q=collections.deque([(source,[])])
    visited=set();paths={}
    while q:
        slot,path=q.popleft()
        if not slot or slot in visited:continue
        visited.add(slot)
        if len(visited)>8192:break
        if slot in outputs:
            paths.setdefault(outputs[slot],path)
            continue
        n=graph.get(slot)
        if not n:continue
        op=n["operation"]
        if op=="NONE" and not n.get("view_source"):continue
        next_path=path+[dict(slot=slot,operation=op,name=n["name"])]
        parents=n.get("source_slots",n["parents"])
        if op in ("MUL_MAT","MUL_MAT_ID") and len(parents)>=2:parents=[parents[1]]
        for parent in parents:q.append((parent,next_path))
        if n.get("view_source"):q.append((n["view_source"],next_path))
    return paths

def view_slice(raw,shape,strides,offset):
    """Read axis-zero-fast FP32 view from a fully materialized contiguous source."""
    need(len(shape)==len(strides)==4 and all(type(x) is int and x>0 for x in shape)
        and all(type(x) is int and x>=0 and x%4==0 for x in strides)
        and type(offset) is int and offset>=0 and offset%4==0 and math.prod(shape)<=524288,"invalid view")
    last=offset+sum((n-1)*s for n,s in zip(shape,strides))+4
    need(last<=len(raw),"view exceeds source bytes")
    a,b,c,d=shape;sa,sb,sc,sd=strides
    if sa==4:
        return b"".join(raw[o:o+4*a] for l in range(d) for j in range(c) for i in range(b)
            for o in (offset+l*sd+j*sc+i*sb,))
    return b"".join(raw[o:o+4] for l in range(d) for j in range(c) for i in range(b) for k in range(a)
        for o in (offset+l*sd+j*sc+i*sb+k*sa,))

def observed_edges(item,rows):
    v=item["observed"]["intervention"]
    graph={n["slot"]:n for n in v["graph_nodes"]}
    events=[]
    for name,r in rows.items():
        shape=(r["rows"],r["slots"],1,1)
        inputs=[(r["input_slot"],(r["cols"],r["input_vectors"],1,1),packed(r["input"]))]
        events.append((r["observation_order"],name,r["origin"],inputs,r["output_slot"],shape,packed(r["output"])))
    for r,o in zip(item["records"],v["bridge_observations"]):
        events.append((o["order"],r.name,"bridge:"+r.kind,[(t.slot,t.shape,t.raw) for t in r.inputs],
            r.output.slot,r.output.shape,r.output.raw))
    prior={};edges=[];mismatches=[]
    for order,name,kind,inputs,slot,shape,raw in sorted(events,key=lambda x:x[0]):
        for input_slot,expected_shape,expected in inputs:
            cur=input_slot;offset=0;strides=None;path=[];visited=set()
            while cur and cur not in visited and len(visited)<64:
                visited.add(cur)
                if cur in prior:
                    source,source_kind,source_shape,source_raw,source_order=prior[cur]
                    try:
                        if not path:
                            need(tuple(expected_shape)==tuple(source_shape),"direct shape differs")
                            actual=source_raw
                        else:actual=view_slice(source_raw,expected_shape,strides,offset)
                        good=actual==expected
                    except ValueError:good=False
                    evidence=dict(source=source,source_kind=source_kind,target=name,target_kind=kind,
                        source_slot=cur,input_slot=input_slot,source_order=source_order,target_order=order,
                        views=path,bytes=len(expected))
                    (edges if good else mismatches).append(evidence)
                    break
                n=graph.get(cur)
                if not n or n["operation"] not in VIEW_OPS or not n.get("view_source"):break
                if strides is None:
                    if tuple(n["shape"])!=tuple(expected_shape):break
                    strides=n["strides"]
                offset+=n["view_offset"];path.append(cur);cur=n["view_source"]
        prior[slot]=(name,kind,shape,raw,order)
    outputs={r["output_slot"]:name for name,r in rows.items()}
    pairs=[]
    for name,r in rows.items():
        if r["origin"]!="stock_cuda":continue
        for source,path in symbolic_paths(r["input_slot"],graph,outputs).items():
            if source!=name and rows[source]["origin"]=="mapped_rax" and (
                rows[source]["observation_order"]<r["observation_order"]):
                pairs.append(dict(up=source,down=name,path=path,
                    same_expert_ids=rows[source]["expert_ids"]==r["expert_ids"]))
    return dict(case=item["id"],routed_bindings=len(rows),graph_truncated=v.get("graph_truncated",False),
                skipped=v.get("routed_capture_skips",0),exact_observed_edges=edges,
                mismatched_observed_edges=mismatches,symbolic_pairs=pairs)

def routes(r):
    typ,rows,cols,experts,slots,vectors=geometry(r)
    if typ not in FORMATS or cols%FORMATS[typ]:return []
    if r["origin"]=="mapped_rax":return [r["route"]] if r["route"] in (4,5,6) else []
    return [5,4,6] if typ in (12,13) else [4]

def fixture(model,binding,rows,route):
    r=rows[0];typ,n,k,e,s,iv=geometry(r)
    need(all(geometry(q)==geometry(r) and q["origin"]==r["origin"] for q in rows),"unstable routed binding")
    used=sorted({i for q in rows for i in q["expert_ids"]})
    return dict(schema="roots.rax.cognition.replay-fixture.v1",model=model.name,binding=binding,
        execution_kind="routed",type=typ,rows=n,cols=k,experts=e,slots=s,input_vectors=iv,route=route,
        sample_width=n,expert_ids=used,observed_executable_key="",source_origin=r["origin"],
        cases=[dict(expert_ids=q["expert_ids"],input=q["input"],
            expected_output_prefixes=[q["output"][j*n:(j+1)*n] for j in range(s)]) for q in rows])

def main(argv,api):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=P,required=True);p.add_argument("--model",type=P,required=True)
    p.add_argument("--out",type=P,required=True);p.add_argument("--match",default="")
    p.add_argument("--max-pairs",type=int,default=2)
    p.add_argument("--trace",type=P);p.add_argument("--no-recapture",action="store_true")
    p.add_argument("--host-build",type=P,default=api["ROOT"]/"build/rax-live");p.add_argument("--host-exe",type=P)
    p.add_argument("--replay-build",type=P,default=api["ROOT"]/"build/rax-cognition-replay")
    p.add_argument("--llama-source",type=P);p.add_argument("--cuda-arch");p.add_argument("--cache-dir",type=P)
    a=p.parse_args(argv)
    if not 1<=a.max_pairs<=16:p.error("invalid pair budget")
    a.model=a.model.resolve(strict=True);root=a.run.resolve(strict=True);out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=True);need(not any(out.iterdir()),"use a fresh routed output directory")
    report=dict(schema="roots.rax.cognition.routed-report.v1",model=str(a.model),source_run=str(root),
        stage="inspect",fragments=[],pairs=[],admitted_cognitive_programs=0,
        limitations=["Symbolic pairs are not executable chains. Exact observed edges require matching full FP32 bytes and earlier observation order.",
            "Stock routed projection replay is a candidate for a new RAX binding, not evidence it already ran natively.",
            "No fused, unmaterialized intermediate values, router, weighted reduction, or complete cognitive task are admitted."])
    def save():api["write_json"](out/"routed-report.json",report)
    save()
    try:
        src=root/"bridge-report.json";old=json.loads(src.read_text(encoding="utf-8"));original_cases(old,a.model)
        trace=trace_path(root,a.trace)
        replay=None
        if old.get("capture_options",{}).get("routed_capture")!="on" or trace is None or not (root/"requests.jsonl").is_file():
            need(not a.no_recapture,"full routed capture evidence required")
            from roots_cognition_bridges import main as bridge_main
            destination=out/"routed-capture"
            report.update(stage="recapture",recovery=str(destination));save()
            args=recapture_args(a,src,destination,old)+["--capture-mode","native","--routed-capture","on"]
            print("rax_cognition_routed_recapture=yes original_run_preserved=yes",flush=True)
            report["recapture_exit_code"]=bridge_main(args,api)
            root=destination;trace=trace_path(root)
            recovered=json.loads((root/"bridge-report.json").read_text(encoding="utf-8"))
            replay=P(recovered["replay_exe"]).resolve(strict=True)
        report["effective_source_run"]=str(root)
        good,bad=load_run(root,a.model,api,trace)
        report["rejected_cases"]=bad
        need(len(good)>=2,"need at least two baseline-preserving routed captures")
        inventories=[];graphs=[]
        for item in good:
            rows=validate_item(item);inventories.append(rows);graphs.append(observed_edges(item,rows))
        report["observed_graphs"]=graphs
        common=set.intersection(*(set(x) for x in inventories))
        stable={name for name in common if all(geometry(q[name])==geometry(inventories[0][name]) and
            q[name]["origin"]==inventories[0][name]["origin"] for q in inventories)}
        report["stable_bindings"]=[dict(binding=n,origin=inventories[0][n]["origin"],
            geometry=geometry(inventories[0][n]),candidate_routes=routes(inventories[0][n])) for n in sorted(stable)]
        pairsets=[{(p["up"],p["down"]) for p in g["symbolic_pairs"] if p["same_expert_ids"]} for g in graphs]
        candidates=set.intersection(*pairsets)
        candidates=[(u,d) for u,d in candidates if u in stable and d in stable and
            (not a.match or a.match in u or a.match in d) and routes(inventories[0][u]) and routes(inventories[0][d])]
        def pair_order(pair):
            u,d=pair
            length=sum(len(p["path"]) for g in graphs for p in g["symbolic_pairs"] if (p["up"],p["down"])==pair)
            return (length,inventories[0][u]["observation_order"],u,d)
        selected=sorted(candidates,key=pair_order)[:a.max_pairs]
        report["stable_symbolic_pairs"]=[list(p) for p in sorted(candidates,key=pair_order)]
        names=list(dict.fromkeys(n for pair in selected for n in pair))
        if not names:
            # A bounded diagnostic fallback, not a manufactured graph edge.
            for origin in ("mapped_rax","stock_cuda"):
                names.extend(sorted((n for n in stable if inventories[0][n]["origin"]==origin
                    and (not a.match or a.match in n) and routes(inventories[0][n])),
                    key=lambda n:inventories[0][n]["observation_order"])[:a.max_pairs])
        need(names,"no supported routed candidates")
        report["selected_bindings"]=names;report["stage"]="standalone_replay";save()
        if replay is None:replay=api["build"](a)[1]
        cache=(a.cache_dir or out/"executables").resolve();cache.mkdir(parents=True,exist_ok=True)
        env=dict(os.environ,ROOTS_RAX_NATIVE_CACHE_DIR=str(cache),ROOTS_RAX_NATIVE_CACHE="1",
                 ROOTS_RAX_NATIVE_CACHE_TEST_WAIT="1")
        stat=a.model.stat();qualified={}
        for i,name in enumerate(names):
            rows=[q[name] for q in inventories]
            item=dict(binding=name,origin=rows[0]["origin"],geometry=geometry(rows[0]),attempts=[],
                      full_projection_replay_qualified=False,native_artifacts_qualified=False)
            report["fragments"].append(item)
            for route in routes(rows[0]):
                folder=out/"fragments"/f"{i:03d}"/f"route-{route}";folder.mkdir(parents=True)
                fp=folder/"fixture.json";api["write_json"](fp,fixture(a.model,name,rows,route))
                attempt=dict(route=route,directory=str(folder.relative_to(out)))
                try:
                    now=a.model.stat();need((now.st_size,now.st_mtime_ns)==(stat.st_size,stat.st_mtime_ns),"source changed")
                    attempt.update(api["qualification"](a,out,a.model,replay,fp,env))
                    now=a.model.stat();need((now.st_size,now.st_mtime_ns)==(stat.st_size,stat.st_mtime_ns),"source changed")
                except (OSError,ValueError,RuntimeError,KeyError,subprocess.SubprocessError) as exc:
                    attempt.update(reason=str(exc),full_projection_replay_qualified=False,native_artifacts_qualified=False)
                item["attempts"].append(attempt)
                if attempt.get("full_projection_replay_qualified"):
                    item["full_projection_replay_qualified"]=True
                    if "selected_attempt" not in item:item["selected_attempt"]=route
                    if attempt.get("native_artifacts_qualified"):
                        item["native_artifacts_qualified"]=True;item["selected_attempt"]=route
                        qualified[name]=attempt;break
            api["write_json"](out/"fragments"/f"{i:03d}"/"receipt.json",item);save()
            print("rax_cognition_routed_fragment="+("yes" if item["full_projection_replay_qualified"] else "no")
                +" binding="+name+" origin="+item["origin"],flush=True)
        for u,d in selected:
            report["pairs"].append(dict(up=u,down=d,both_native_replay_qualified=u in qualified and d in qualified,
                symbolic_dependency=True,composed_execution_qualified=False,independently_solves_task=False))
        report["qualified_projections"]=sum(x["full_projection_replay_qualified"] for x in report["fragments"])
        report["qualified_native_projections"]=len(qualified)
        api["write_json"](out/"catalog.json",dict(schema="roots.rax.routed-catalog.v1",
            fragments=[x for x in report["fragments"] if x["native_artifacts_qualified"]],
            pairs=report["pairs"],admitted_cognitive_programs=0))
        report["stage"]="complete" if report["qualified_projections"] else "no_qualified_projection"
        return 0 if report["qualified_projections"] else 2
    except BaseException as exc:
        report.update(stage="failed",reason=str(exc));raise
    finally:
        save();print("rax_cognition_routed_report="+str(out/"routed-report.json"),flush=True)

def self_test():
    data=struct.pack("<8f",1,2,3,4,5,6,7,8)
    assert view_slice(data,(2,2,1,1),(4,16,32,32),8)==packed([3,4,7,8])
    assert view_slice(data,(2,2,1,1),(16,4,32,32),0)==packed([1,5,2,6])
    try:view_slice(data,(2,2,1,1),(4,16,32,32),20)
    except ValueError:pass
    else:raise AssertionError("out of bounds view")
    graph={3:dict(operation="GLU",name="glu",source_slots=[2],parents=[2]),
           2:dict(operation="VIEW",name="view",source_slots=[1],parents=[1],view_source=1)}
    assert [p["operation"] for p in symbolic_paths(3,graph,{1:"up"})["up"]]==["GLU","VIEW"]
    r=dict(type=8,rows=16,cols=32,experts=3,slots=2,input_vectors=2,
        origin="stock_cuda",expert_ids=[2,0],input=[1.]*32+[2.]*32,output=[3.]*16+[4.]*16)
    f=fixture(P("test.gguf"),"down",[r,r],4)
    assert f["input_vectors"]==2 and f["expert_ids"]==[0,2] and f["cases"][0]["expected_output_prefixes"][1]==[4.]*16
    print("roots_cognition_routed_planner_self_test=yes")

if __name__=="__main__":self_test()
