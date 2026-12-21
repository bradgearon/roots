"""Summarize native dirty-node events by renderer process and document."""
import argparse,json
from collections import Counter
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument("trace",type=Path);a=p.parse_args()
data=json.loads(a.trace.read_text(encoding="utf-8-sig"));events=data if isinstance(data,list) else data["traceEvents"]
counts=Counter();nodes=set();parents=set();docs=set()
for e in events:
    name=e.get("name","")
    if not name.startswith("RootsMesh.") or e.get("ph") in ("E","e"):continue
    counts[name]+=1
    if name!="RootsMesh.StyleDirty":continue
    args=e.get("args",{});pid=e.get("pid");doc=args.get("document");node=args.get("node");parent=args.get("parent")
    if doc is not None:docs.add((pid,doc))
    if node is not None:nodes.add((pid,doc,node))
    if parent is not None and node is not None:parents.add((pid,doc,parent,node))
print(json.dumps({"events":dict(counts),"unique_dirty_nodes":len(nodes),"documents":len(docs),"observed_dom_parent_edges":len(parents),"note":"Observed invalidations, not complete CSS dependency edges or GPU layout execution."},indent=2))
