"""Summarize old and new Roots raster traces without assuming fusion occurred."""
import argparse
from collections import Counter
import json
from pathlib import Path

def report(data):
    events=data if isinstance(data,list) else data["traceEvents"]
    events=[e for e in events if isinstance(e,dict) and e.get("ph") not in ("E","e")]
    names=Counter(e.get("name","") for e in events)
    def selected(name):
        return [e for e in events if e.get("name")==name]
    def arg(e,key,default=0):
        a=e.get("args",{})
        if not isinstance(a,dict):return default
        if key in a:return a[key]
        for child in a.values():
            if isinstance(child,dict) and key in child:return child[key]
        return default
    def num(e,k):
        try:return int(arg(e,k))
        except (ValueError,TypeError):return 0
    runs=selected("RootsFabric.FusedRects")
    counts=[num(e,"input_ops") for e in runs]
    batches=selected("RootsFabric.Batch")
    rejects=selected("RootsFabric.Rejections")
    def enabled(e):
        v=arg(e,"enabled",None)
        return v is True or v==1 or str(v).lower() in ("true","1")
    active=[e for e in batches if enabled(e)]
    ops=sum(num(e,"ops") for e in active)
    rects=sum(num(e,"rects") for e in active)
    eligible=sum(num(e,"eligible") for e in active)
    eliminated=sum(num(e,"eliminated") for e in active)
    if not batches:
        diagnosis="No batch diagnostics: older binary, inactive raster hook, or trace did not capture it."
    elif not active:
        diagnosis="Raster hook reached, but Fabric flag not active in captured batches."
    elif not rects:
        diagnosis="Fabric active; no DrawRect operations in these batches."
    elif not eligible:
        diagnosis="Fabric active; all rectangles rejected. See rejection counts."
    elif not eliminated:
        diagnosis="Eligible rectangles found; none formed a compatible adjacent run."
    else:
        diagnosis="Fabric fusion executed; confirm pixel parity and benchmark without tracing."
    return {
        "trace_event_count":len(events),
        "fused_runs":len(runs),"input_rects":sum(counts),
        "eliminated_draws":eliminated if batches else sum(max(0,n-1) for n in counts),
        "max_batch":max(counts,default=0),
        "raster_batches":len(batches),"fabric_enabled_batches":len(active),
        "other_batches":len(batches)-len(active),
        "ops_in_enabled_batches":ops,"draw_rects":rects,"eligible_rects":eligible,
        "rejections":{k:sum(num(e,k) for e in rejects) for k in ("aa","paint","color","transform","geometry")},
        "raster_related_events":{k:v for k,v in names.most_common() if isinstance(k,str) and ("raster" in k.lower() or "root" in k.lower())},
        "diagnosis":diagnosis
    }

def main():
    p=argparse.ArgumentParser()
    p.add_argument("trace",type=Path)
    a=p.parse_args()
    data=json.loads(a.trace.read_text(encoding="utf-8-sig"))
    print(json.dumps(report(data),indent=2))

if __name__=="__main__":main()
