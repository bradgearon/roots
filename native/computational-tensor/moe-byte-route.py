"""Causal, byte-budgeted MoE residency replay using measured router IDs.

Stock expert strides come from the actual GGML projections. CPU and GPU
kernel rates and link rates are scenario inputs, NOT measured hardware.
Immutable weights can exist in both RAM and VRAM. No dirty writeback.
"""
import argparse
from collections import OrderedDict, Counter, defaultdict
import pathlib
import runpy

read = runpy.run_path(str(pathlib.Path(__file__).with_name("route-policy.py")))["read"]

def read_sizes(path):
    with path.open(encoding="ascii") as f:
        if f.readline().strip() != "RCTS1":
            raise ValueError("expert byte manifest")
        sizes = {}
        for line in f:
            layer, n, projections = map(int, line.split())
            if layer < 0 or layer in sizes or not 0 < n <= 2**40 or not 1 <= projections <= 32:
                raise ValueError("expert byte record")
            sizes[layer] = n
        return sizes

class Tier:
    def __init__(self, capacity, sizes):
        self.capacity, self.sizes = capacity, sizes
        self.items, self.used = OrderedDict(), 0
        self.spec = set()
    def size(self, key):
        return self.sizes[key[0]]
    def touch(self, key):
        self.items.move_to_end(key)
        useful = key in self.spec
        self.spec.discard(key)
        return useful
    def admit(self, key, speculative=False):
        if key in self.items:
            return True, 0, 0
        n = self.size(key)
        if n > self.capacity:
            return False, 0, 0
        if speculative and self.used+n > self.capacity:
            # Speculation may not evict a demand-resident weight.
            return False, 0, 0
        evictions = wasted = 0
        while self.used+n > self.capacity:
            victim, _ = self.items.popitem(last=False)
            self.used -= self.size(victim)
            evictions += 1
            if victim in self.spec:
                self.spec.remove(victim); wasted += 1
        self.items[key] = None
        self.used += n
        if speculative:
            self.spec.add(key)
        assert self.used <= self.capacity
        return True, evictions, wasted

def replay(records, sizes, ram_limit, gpu_limit, policy, disk_gbs, link_gbs, cpu_gbs, gpu_gbs, activation_bytes):
    ram, gpu = Tier(ram_limit, sizes), Tier(gpu_limit, sizes)
    stats = Counter()
    previous, frequency = {}, Counter()
    def time_ms(n, rate):
        return n/rate/1e6
    for prompt, step, layer, experts, ids in records:
        n = sizes[layer]
        old = previous.get((prompt, layer))
        # All forecasts are causal; no lookahead into current expert IDs.
        if policy == "hybrid-prefetch" and old and old[0]+1 == step:
            for e in sorted(old[1], key=lambda i: (-frequency[layer,i], i))[:2]:
                key = (layer,e)
                if key in ram.items and key not in gpu.items:
                    ok, _, _ = gpu.admit(key, True)
                    if ok:
                        stats["prefetch_loads"] += 1
                        stats["prefetch_bytes"] += n
                        stats["h2d_weight_bytes"] += n
                        stats["serial_ms"] += time_ms(n, link_gbs)
        for e in ids:
            key = (layer,e)
            stats["requests"] += 1
            frequency[key] += 1
            if key in gpu.items:
                stats["gpu_hits"] += 1
                stats["gpu_executions"] += 1
                stats["useful_prefetch"] += gpu.touch(key)
                stats["serial_ms"] += time_ms(n,gpu_gbs)
                continue
            if key in ram.items:
                stats["ram_hits"] += 1
                ram.touch(key)
            else:
                stats["disk_misses"] += 1
                stats["source_bytes"] += n
                stats["serial_ms"] += time_ms(n,disk_gbs)
                _, ev, _ = ram.admit(key)
                stats["ram_evictions"] += ev
            # Activation assumed initially and finally at the GPU;
            # include both activation transfers for CPU execution.
            cpu_ms = time_ms(n,cpu_gbs)+time_ms(2*activation_bytes,link_gbs)
            promote_ms = time_ms(n,link_gbs)+time_ms(n,gpu_gbs)
            use_gpu = n <= gpu_limit and (policy=="gpu-lru" or promote_ms <= cpu_ms)
            if use_gpu:
                ok, ev, wasted = gpu.admit(key)
                assert ok
                stats["gpu_evictions"] += ev
                stats["wasted_prefetch"] += wasted
                stats["h2d_weight_bytes"] += n
                stats["demand_h2d_bytes"] += n
                stats["gpu_executions"] += 1
                stats["serial_ms"] += promote_ms
            else:
                # Streaming CPU fallback is modeled even if expert > RAM
                # cache; no unbounded resident allocation is implied.
                stats["cpu_executions"] += 1
                stats["activation_boundary_bytes"] += 2*activation_bytes
                stats["serial_ms"] += cpu_ms
        previous[prompt,layer] = (step,tuple(ids))
    stats["unused_prefetch"] = len(gpu.spec)
    assert stats["requests"] == stats["gpu_hits"]+stats["ram_hits"]+stats["disk_misses"]
    assert stats["requests"] == stats["gpu_executions"]+stats["cpu_executions"]
    assert stats["prefetch_loads"] == stats["useful_prefetch"]+stats["wasted_prefetch"]+stats["unused_prefetch"]
    assert stats["h2d_weight_bytes"] == stats["demand_h2d_bytes"]+stats["prefetch_bytes"]
    stats["ram_resident_bytes"],stats["gpu_resident_bytes"] = ram.used,gpu.used
    return stats

def self_test():
    rows=[(0,1,0,4,[0,1]),(0,2,0,4,[0,2]),(0,3,0,4,[0,1])]
    for p in ("gpu-lru","hybrid","hybrid-prefetch"):
        s=replay(rows,{0:1024},4096,2048,p,7,12,60,500,64)
        assert s["requests"]==6 and s["gpu_resident_bytes"]<=2048 and s["ram_resident_bytes"]<=4096
    s=replay(rows,{0:1024},4096,0,"hybrid",7,12,60,500,64)
    assert s["cpu_executions"]==6 and s["h2d_weight_bytes"]==0 and s["source_bytes"]==3072
    print("moe_byte_route_self_test=yes validated=yes")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("trace",nargs="?",type=pathlib.Path)
    ap.add_argument("--self-test",action="store_true")
    ap.add_argument("--ram-gib",type=float,default=16)
    ap.add_argument("--gpu-gib",type=float,default=8)
    ap.add_argument("--disk-gbs",type=float,default=7)
    ap.add_argument("--link-gbs",type=float,default=12)
    ap.add_argument("--cpu-gbs",type=float,default=60)
    ap.add_argument("--gpu-gbs",type=float,default=500)
    ap.add_argument("--activation-bytes",type=int,default=16384)
    a=ap.parse_args()
    if a.self_test: self_test();return
    import math
    if not a.trace or any(not math.isfinite(x) or x<=0 for x in (a.disk_gbs,a.link_gbs,a.cpu_gbs,a.gpu_gbs)) or any(not math.isfinite(x) or x<0 for x in (a.ram_gib,a.gpu_gib)) or a.activation_bytes<0:
        raise ValueError("invalid replay scenario")
    records=list(read(a.trace))
    sizes=read_sizes(pathlib.Path(str(a.trace)+".bytes"))
    if not records or any(r[2] not in sizes for r in records):
        raise ValueError("missing actual expert geometry")
    print(f"moe_route_scenario=yes actual_route_ids=yes actual_stock_expert_strides=yes simulation_only=yes ram_gib={a.ram_gib} gpu_gib={a.gpu_gib} disk_gbs={a.disk_gbs} link_gbs={a.link_gbs} cpu_effective_gbs={a.cpu_gbs} gpu_effective_gbs={a.gpu_gbs} activation_bytes_assumed={a.activation_bytes}",flush=True)
    for p in ("gpu-lru","hybrid","hybrid-prefetch"):
        s=replay(records,sizes,int(a.ram_gib*2**30),int(a.gpu_gib*2**30),p,a.disk_gbs,a.link_gbs,a.cpu_gbs,a.gpu_gbs,a.activation_bytes)
        keys=("requests","gpu_hits","ram_hits","disk_misses","gpu_executions","cpu_executions","source_bytes","h2d_weight_bytes","activation_boundary_bytes","prefetch_loads","useful_prefetch","wasted_prefetch","unused_prefetch","ram_resident_bytes","gpu_resident_bytes","serial_ms")
        print("moe_byte_route_replay=yes policy="+p+" "+" ".join(f"{k}={s[k]:.6g}" if k=="serial_ms" else f"{k}={s[k]}" for k in keys),flush=True)
if __name__=="__main__":main()
