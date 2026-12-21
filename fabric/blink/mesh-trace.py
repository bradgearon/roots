"""Diagnose native mesh trace coverage and renderer flag propagation."""
import argparse,json
from collections import Counter
from pathlib import Path

def report(data):
    events=data if isinstance(data,list) else data["traceEvents"]
    counts=Counter();stock=Counter();nodes=set();parents=set();docs=set()
    forwards=Counter();witnesses=Counter();batches=Counter()
    for e in events:
        if e.get("ph") in ("E","e"):continue
        name=e.get("name","");args=e.get("args",{});pid=e.get("pid")
        if name in ("LocalFrameView::RunStyleAndLayoutLifecyclePhases",
                    "LocalFrameView::performLayout","PaintArtifactCompositor::Update",
                    "LocalFrameView::UpdateStyleAndLayout","RootsRender.GpuTilePlayback"):
            stock[name]+=1
        if name=="RootsFabric.Batch":
            batches["batches"]+=1
            batches["enabled_batches"]+=int(args.get("enabled") in (True,1,"true","1"))
            for key in ("ops","rects","eligible","eliminated"):batches[key]+=int(args.get(key,0))
        if name=="RootsFabric.Rejections":
            for key in ("aa","paint","color","transform","geometry"):batches["rejected_"+key]+=int(args.get(key,0))
        if not name.startswith("RootsMesh."):continue
        counts[name]+=1
        if name=="RootsMesh.RendererForward":
            forwards[str({k:args.get(k) for k in ("browser_mesh","renderer_mesh","browser_fabric","renderer_fabric")})]+=1
        if name=="RootsMesh.LifecycleWitness":
            witnesses[str({k:args.get(k) for k in ("enabled","mesh_switch","fabric_switch")})]+=1
        if name!="RootsMesh.StyleDirty":continue
        doc=args.get("document");node=args.get("node");parent=args.get("parent")
        if doc is not None:docs.add((pid,doc))
        if node is not None:nodes.add((pid,doc,node))
        if parent is not None and node is not None:parents.add((pid,doc,parent,node))
    if not counts:
        diagnosis=("Native Blink lifecycle captured but no mesh hooks seen. Check installed source, rebuilt DLLs and renderer command line." if stock.get("LocalFrameView::RunStyleAndLayoutLifecyclePhases") else "No mesh or known lifecycle event captured.")
    elif not witnesses:
        diagnosis="Some mesh hooks recorded, but no lifecycle witness. Check binary revision and capture coverage."
    elif not counts.get("RootsMesh.StyleDirty"):
        diagnosis="Lifecycle witness recorded. Check enabled and forwarded values; no dirty nodes recorded."
    else:diagnosis="Native mesh observation active; GPU document execution is not established by this trace."
    return {"trace_event_count":len(events),"events":dict(counts),"unique_dirty_nodes":len(nodes),
            "documents":len(docs),"observed_dom_parent_edges":len(parents),
            "renderer_forward":dict(forwards),"lifecycle_witness":dict(witnesses),
            "stock_activity":dict(stock),"raster":dict(batches),"diagnosis":diagnosis,
            "note":"Observed invalidations, not complete CSS dependency edges or GPU layout execution."}

def main():
    p=argparse.ArgumentParser();p.add_argument("trace",type=Path);a=p.parse_args()
    print(json.dumps(report(json.loads(a.trace.read_text(encoding="utf-8-sig"))),indent=2))
if __name__=="__main__":main()
