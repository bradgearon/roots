"""Summarize actual fused paint runs from Chromium JSON tracing."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("trace",type=Path)
a=p.parse_args()
data=json.loads(a.trace.read_text(encoding="utf-8"))
events=data if isinstance(data,list) else data["traceEvents"]
runs=[e for e in events if e.get("name")=="RootsFabric.FusedRects" and e.get("ph") in ("X","B")]
counts=[int(e.get("args",{}).get("input_ops",0)) for e in runs]
print(json.dumps({"fused_runs":len(runs),"input_rects":sum(counts),"eliminated_draws":sum(max(0,n-1) for n in counts),"max_batch":max(counts,default=0)},indent=2))
