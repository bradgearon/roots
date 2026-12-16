"""Observed tensor graph planning and resident RAX group qualification.

A shared input must have the same recorded tensor slot AND full FP32 bytes.
A direct edge must have the same observed producer slot, causal order, shape,
and full output/input equality on the qualification cases.
No learned bridge is invented between unrelated activation spaces.
"""
import argparse
import collections
import hashlib
import itertools
import json
import os
import pathlib
import struct
import subprocess
import sys

P=pathlib.Path


def require(ok,message):
    if not ok:raise ValueError(message)


def f32(v):
    return struct.pack(f"<{len(v)}f",*v)


def same(a,b):
    return len(a)==len(b) and f32(a)==f32(b)


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4*1024**2),b""):h.update(block)
    return h.hexdigest()


def observed(scan):
    sites=scan["sites"];vectors=scan["vectors"]
    slots=collections.defaultdict(list);producers=collections.defaultdict(list)
    for b,e in sites.items():
        if b not in vectors:continue
        if e.get("input_slot"):slots[e["input_slot"]].append(b)
        if e.get("output_slot"):producers[e["output_slot"]].append(b)
    shared=set();direct=set()
    for members in slots.values():
        for a,b in itertools.combinations(sorted(members),2):
            if sites[a]["cols"]==sites[b]["cols"] and same(vectors[a],vectors[b]):
                shared.add((a,b))
    for b,e in sites.items():
        found=producers.get(e.get("input_slot"),[])
        if len(found)!=1:continue
        a=found[0];producer=sites[a]
        if a!=b and producer["order"]<e["order"] and producer["rows"]*producer.get("route_slots",1)==e["cols"]:
            direct.add((a,b))
    return shared,direct


def ancestry(scan):
    """Describe intervening GGML symbolic operations, not claimed RAX coverage."""
    v=scan.get("intervention",{})
    nodes={n["slot"]:n for n in v.get("graph_nodes",[])}
    sites=scan["sites"]
    if not nodes:return dict(available=False)
    outputs={e["output_slot"]:b for b,e in sites.items() if e.get("output_slot")}
    missing=collections.Counter();frontier=set();details={}
    for b,e in sites.items():
        queue=[e["input_slot"]] if e.get("input_slot") else []
        visited=set();ops=collections.Counter();nearest=set();unresolved=0
        while queue:
            slot=queue.pop()
            if slot in visited:continue
            visited.add(slot)
            if slot in outputs and outputs[slot]!=b:
                nearest.add(outputs[slot]);continue
            n=nodes.get(slot)
            if n is None:
                unresolved+=1;continue
            if n["op"]!=0:
                ops[n["operation"]]+=1
            queue.extend(n["parents"])
        if ops:
            missing.update(ops)
        frontier.update((a,b) for a in nearest if a!=b)
        details[b]=dict(intervening_operations=dict(ops),nearest_observed_producers=sorted(nearest),
            unresolved_slots=unresolved)
    return dict(available=True,nodes=len(nodes),truncated=v.get("graph_truncated",False),
                frontier_edges=sorted(frontier),intervening_operation_occurrences=dict(missing),
                bindings=details,metadata_only=True)


def relations(scans):
    if not scans:return dict(shared_inputs=[],direct_edges=[],observations=0,topology=dict(available=False))
    observations=[observed(s) for s in scans]
    return dict(shared_inputs=sorted(set.intersection(*(s for s,_ in observations))),
                direct_edges=sorted(set.intersection(*(d for _,d in observations))),
                observations=len(scans),topology=ancestry(scans[0]))


def joint_relations(discovery,validation):
    return {k:sorted(set(map(tuple,discovery[k]))&set(map(tuple,validation[k])))
        for k in ("shared_inputs","direct_edges")}


def expand_candidates(ranked, selected, graph, limit):
    """Retain a bounded number of actual connected companions, discovery only."""
    result=list(selected);names={r["binding"] for r in result};initial=len(result)
    edges=[tuple(e) for k in ("shared_inputs","direct_edges") for e in graph[k]]
    for r in ranked:
        if len(result)>=initial+limit:break
        b=r["binding"]
        if b not in names and any(b in e and any(n in names for n in e if n!=b) for e in edges):
            result.append(dict(r,selection_role="connected_companion"));names.add(b)
    return result


def components(names, shared, direct):
    neighbors={b:set() for b in names}
    for a,b in itertools.chain(shared,direct):
        if a in neighbors and b in neighbors:
            neighbors[a].add(b);neighbors[b].add(a)
    unseen=set(neighbors)
    while unseen:
        queue=[min(unseen)];seen=set()
        while queue:
            b=queue.pop()
            if b in seen:continue
            seen.add(b);queue.extend(neighbors[b]-seen)
        unseen-=seen
        if len(seen)>=2:yield sorted(seen)


def flatten(case):
    return [v for slot in case["expected_output_prefixes"] for v in slot]


def self_cases(fixture):
    cases={}
    for c in fixture["cases"]:
        if c["arm"]!="self":continue
        require(c["case_id"] not in cases,"duplicate baseline case")
        require(len(c["input"])==fixture["cols"] and len(c["expert_ids"])==fixture["slots"]
            and len(flatten(c))==fixture["slots"]*fixture["rows"],"incomplete fixture")
        cases[c["case_id"]]=c
    require(cases and fixture["sample_width"]==fixture["rows"],"full-output baseline cases required")
    return cases


def plan_component(fixtures, graph):
    names=set(fixtures);cases={b:self_cases(f) for b,f in fixtures.items()}
    case_ids=sorted(next(iter(cases.values())))
    require(all(set(v)==set(case_ids) for v in cases.values()),"group cases not aligned")
    shared=[];direct=[];rejected=[]
    for a,b in graph["shared_inputs"]:
        if a not in names or b not in names:continue
        if all(same(cases[a][i]["input"],cases[b][i]["input"]) for i in case_ids):
            shared.append((a,b))
        else:rejected.append(dict(edge=[a,b],kind="shared",reason="full input differs"))
    for a,b in graph["direct_edges"]:
        if a not in names or b not in names:continue
        if all(same(flatten(cases[a][i]),cases[b][i]["input"]) for i in case_ids):
            direct.append((a,b))
        else:rejected.append(dict(edge=[a,b],kind="direct",reason="producer output differs from consumer input"))
    require(len(list(components(names,shared,direct)))==1 and
            set(next(components(names,shared,direct)))==names,"group disconnected after exact edge verification")
    # Shared tensor equivalence classes are external ports or the same internal source.
    parent={b:b for b in names}
    def find(b):
        while parent[b]!=b:b=parent[b]
        return b
    for a,b in shared:
        parent[find(b)]=find(a)
    classes=collections.defaultdict(list)
    for b in sorted(names):classes[find(b)].append(b)
    incoming=collections.defaultdict(set)
    for a,b in direct:incoming[find(b)].add(a)
    require(all(len(v)<=1 for v in incoming.values()),"ambiguous producer for shared tensor")
    src={b:next(iter(incoming[find(b)]),None) for b in names}
    ordered=[]
    while len(ordered)<len(names):
        ready=sorted(b for b in names-set(ordered) if src[b] is None or src[b] in ordered)
        require(ready,"cyclic graph dependencies")
        ordered.extend(ready)
    port_groups=sorted([members for root,members in classes.items() if not incoming[root]])
    require(port_groups,"no external activation roots")
    ports={b:i for i,members in enumerate(port_groups) for b in members}
    # Check each implied shared connection, including transitive shared ports.
    for members in classes.values():
        for b in members:
            for i in case_ids:
                ref=flatten(cases[src[b]][i]) if src[b] is not None else cases[members[0]][i]["input"]
                require(same(ref,cases[b][i]["input"]),"inconsistent group tensor equivalence")
    nodes=[]
    for b in ordered:
        f=fixtures[b];a=src[b]
        nodes.append(dict(binding=b,cols=f["cols"],rows=f["rows"],slots=f["slots"],
            source_kind="node" if a is not None else "external",
            source_index=ordered.index(a) if a is not None else ports[b]))
    return dict(nodes=nodes,ports=[dict(index=i,cols=fixtures[m[0]]["cols"],bindings=m)
            for i,m in enumerate(port_groups)],case_ids=case_ids,shared_inputs=shared,direct_edges=direct,
            rejected_edges=rejected),cases


def records(plan,cases):
    for i in plan["case_ids"]:
        incoming=b"".join(f32(cases[p["bindings"][0]][i]["input"]) for p in plan["ports"])
        output=b""
        for n in plan["nodes"]:
            case=cases[n["binding"]][i]
            incoming+=struct.pack(f"<{n['slots']}i",*case["expert_ids"])
            output+=f32(flatten(case))
        yield incoming,output


def under(root,path):
    resolved=(root/path).resolve()
    require(resolved==root or root in resolved.parents,"catalog path leaves run directory")
    return resolved


def qualify(root,skill,items,graph,replay,env,weight_budget,max_groups):
    """Compile and test connected groups after the teacher has exited."""
    by={i["binding"]:i for i in items if i.get("native_artifacts_qualified")}
    output=[]
    shared,direct=graph["shared_inputs"],graph["direct_edges"]
    for n,members in enumerate(components(set(by),shared,direct)):
        if n>=max_groups:break
        receipt=dict(skill=skill,bindings=members,qualified=False,independently_solves_task=False)
        output.append(receipt)
        try:
            require(len(members)<=8,"group exceeds eight resident nodes")
            require(sum(by[b]["manifest"]["weight_bytes"] for b in members)<=weight_budget,
                    "group exceeds weight budget")
            fixtures={b:json.loads((under(root,by[b]["package"]).parent/"fixture.json").read_text(encoding="utf-8"))
                      for b in members}
            plan,cases=plan_component(fixtures,graph)
            for node in plan["nodes"]:
                pkg=under(root,by[node["binding"]]["package"])
                node.update(package=str(pkg.relative_to(root)),package_bytes=pkg.stat().st_size,
                            package_sha256=sha(pkg))
            identity=json.dumps(dict(skill=skill,nodes=plan["nodes"],ports=plan["ports"]),sort_keys=True).encode()
            group_id="raxg-"+hashlib.sha256(identity).hexdigest()[:24]
            folder=root/"groups"/skill/group_id;folder.mkdir(parents=True,exist_ok=False)
            manifest=folder/"group.plan"
            lines=[f"RAXGROUP1 {len(plan['nodes'])} {len(plan['ports'])}"]
            for node in plan["nodes"]:
                file=P(os.path.relpath(under(root,node["package"]),folder)).as_posix()
                lines.append(json.dumps(file,ensure_ascii=False)+" "+str(int(node["source_kind"]=="node"))+" "+str(node["source_index"]))
            manifest.write_text("\n".join(lines)+"\n",encoding="utf-8")
            inp=folder/"qualification-input.bin";oracle=folder/"qualification-expected.f32"
            with inp.open("wb") as a,oracle.open("wb") as b:
                for x,y in records(plan,cases):a.write(x);b.write(y)
            got=folder/"qualification-output.f32"
            proc=subprocess.run([str(replay),"--group",str(manifest),str(inp),str(got)],
                env=dict(env,ROOTS_RAX_NATIVE_CACHE_TEST_WAIT="1"),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                text=True,encoding="utf-8",errors="replace",timeout=900)
            (folder/"group-replay.log").write_text(proc.stdout,encoding="utf-8")
            lines=[l for l in proc.stdout.splitlines() if l.startswith("rax_cognition_group_invoke=yes ")]
            fields=dict(w.split("=",1) for w in lines[-1].split() if "=" in w) if lines else {}
            exact=(proc.returncode==0 and got.is_file() and got.stat().st_size==oracle.stat().st_size
                   and sha(got)==sha(oracle) and fields.get("model_loaded")=="no")
            native=exact and int(fields.get("native_calls","0"))>0
            receipt.update(id=group_id,plan=plan,group_plan=str(manifest.relative_to(root)),
                group_plan_sha256=sha(manifest),qualified=exact,native_group_qualified=native,
                exact_coordinates=oracle.stat().st_size//4 if exact else None,
                observed_cases=len(plan["case_ids"]),runtime=fields,
                weight_bytes=sum(by[b]["manifest"]["weight_bytes"] for b in members),
                input_record="FP32 external ports in order, then original int32 expert IDs per node",
                output_record="FP32 outputs of all nodes in manifest order",
                replay_executable=str(replay))
            (folder/"group.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")
        except (OSError,ValueError,KeyError,subprocess.SubprocessError) as e:
            receipt["reason"]=str(e)
        print("rax_cognition_group="+("qualified" if receipt["qualified"] else "rejected")+" skill="+skill,flush=True)
    return output


def invoke(argv):
    p=argparse.ArgumentParser(description="Invoke a qualified local RAX group")
    p.add_argument("--catalog",type=P,required=True);p.add_argument("--group",required=True)
    p.add_argument("--input",type=P,required=True);p.add_argument("--out",type=P,required=True)
    p.add_argument("--replay-exe",type=P);p.add_argument("--verify-packages",action="store_true")
    a=p.parse_args(argv)
    catalog=a.catalog.resolve(strict=True);root=catalog.parent
    data=json.loads(catalog.read_text(encoding="utf-8"))
    require(data.get("schema")=="roots.rax.fragment-catalog.v1","unsupported fragment catalog")
    group=next((g for g in data.get("groups",[]) if g.get("id")==a.group and g.get("native_group_qualified")),None)
    require(group,"qualified group ID not found")
    path=under(root,group["group_plan"])
    require(sha(path)==group["group_plan_sha256"],"group plan changed")
    for n in group["plan"]["nodes"]:
        file=under(root,n["package"])
        require(file.stat().st_size==n["package_bytes"],"group package changed")
        if a.verify_packages:require(sha(file)==n["package_sha256"],"group package content changed")
    exe=(a.replay_exe or P(group["replay_executable"])).resolve(strict=True)
    return subprocess.run([str(exe),"--group",str(path),str(a.input.resolve(strict=True)),str(a.out.resolve())]).returncode


def self_test():
    def fixture(name,inp,out):
        return dict(binding=name,cols=len(inp),rows=len(out),slots=1,sample_width=len(out),
            cases=[dict(arm="self",case_id="q",input=inp,expert_ids=[0],expected_output_prefixes=[out])])
    scans=[dict(sites={
        "a":dict(input_slot=1,output_slot=2,cols=2,rows=2,order=0),
        "b":dict(input_slot=1,output_slot=3,cols=2,rows=1,order=1),
        "c":dict(input_slot=2,output_slot=4,cols=2,rows=1,order=2)},
        vectors={"a":[1,2],"b":[1,2],"c":[3,4]})]*2
    g=relations(scans)
    assert g["shared_inputs"]==[("a","b")] and g["direct_edges"]==[("a","c")]
    f={"a":fixture("a",[1,2],[3,4]),"b":fixture("b",[1,2],[5]),"c":fixture("c",[3,4],[6])}
    plan,cases=plan_component(f,g)
    assert len(plan["ports"])==1 and plan["nodes"][2]["source_kind"]=="node"
    x,y=next(records(plan,cases))
    assert x==struct.pack("<2f3i",1,2,0,0,0) and y==struct.pack("<4f",3,4,5,6)
    f["c"]["cases"][0]["input"]=[3,9]
    try:plan_component(f,g)
    except ValueError:pass
    else:raise AssertionError("accepted a false direct dependency")
    print("roots_cognition_group_self_test=yes")


if __name__=="__main__":self_test()
