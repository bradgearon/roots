"""Offline demand vs causal prefetch on real single-token MoE router rows."""
from collections import OrderedDict, Counter, defaultdict
import pathlib
import sys

def read(path):
    with path.open(encoding="ascii") as f:
        if f.readline().strip()!="RCTR1": raise ValueError("router format")
        seen=set()
        for line in f:
            p,step,layer,row,rows,experts,k,*ids=map(int,line.split())
            if not (0<=p<5 and 0<=step<12 and 0<=row<rows<=128 and 1<=k<=64 and k<=experts<=4096 and
                    len(ids)==k and len(set(ids))==k and all(0<=x<experts for x in ids)):
                raise ValueError("router record")
            key=(p,step,layer,row)
            if key in seen: raise ValueError("duplicate router record")
            seen.add(key)
            # Only autoregressive single-token requests, not parallel prefill.
            if step and rows==1: yield p,step,layer,experts,ids

def evaluate(records,slots,policy):
    cache=OrderedDict();predicted=set();prev={};stats=Counter();freq=defaultdict(Counter)
    def insert(key,prefetch=False):
        if key in cache:return
        if len(cache)>=slots:
            old,_=cache.popitem(last=False)
            if old in predicted: predicted.remove(old);stats["wasted"]+=1
        cache[key]=None
        stats["prefetch_loads" if prefetch else "demand_loads"]+=1
        if prefetch:predicted.add(key)
    for p,step,layer,n,ids in records:
        # Prediction is made solely from the preceding token of this layer,
        # and frequency counters populated by past demands.
        past=prev.get((p,layer))
        if past is not None and past[0]+1==step:
            stats["overlap_pairs"]+=1;stats["overlap_ids"]+=len(set(past[1])&set(ids));stats["overlap_possible"]+=len(ids)
            if policy:
                choices=past[1] if policy=="previous" else sorted(past[1],key=lambda x:(-freq[layer][x],x))
                for e in choices[:2]:
                    key=(layer,e)
                    if key not in cache:insert(key,True)
        for e in ids:
            key=(layer,e);stats["requests"]+=1
            if key in cache:
                stats["hits"]+=1;cache.move_to_end(key)
                if key in predicted:predicted.remove(key);stats["useful"]+=1
            else:insert(key)
            freq[layer][e]+=1
        prev[p,layer]=(step,tuple(ids))
    stats["unused_at_end"]=len(predicted)
    assert stats["requests"]==stats["hits"]+stats["demand_loads"]
    assert stats["prefetch_loads"]==stats["useful"]+stats["wasted"]+stats["unused_at_end"]
    return stats

def main():
    records=list(read(pathlib.Path(sys.argv[1])))
    if not records:raise ValueError("no actual single-token routes")
    layers=len({r[2] for r in records});active=max(len(r[4]) for r in records)
    for capacity in (layers*active,layers*active*2,layers*active*4):
        for policy in ("","previous","frequency"):
            m=evaluate(records,capacity,policy)
            print("rct_actual_route_policy=yes simulation_only=yes policy="+(policy or "lru")
                +f" capacity_slots={capacity} layers={layers} "
                +" ".join(f"{k}={m[k]}" for k in ("requests","hits","demand_loads","prefetch_loads","useful","wasted","unused_at_end","overlap_ids","overlap_possible")),flush=True)
if __name__=="__main__":main()
