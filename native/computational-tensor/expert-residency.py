"""Bounded exclusive GPU/RAM/NVMe expert cache policy and synthetic trace test.

Byte accounting only; no physical I/O or actual DeepSeek router trace.
"""
from collections import OrderedDict, defaultdict, Counter
import random

class Cache:
    def __init__(self,gpu_bytes,ram_bytes,expert_bytes,predictive):
        self.limits=(gpu_bytes//expert_bytes,ram_bytes//expert_bytes)
        self.gpu=OrderedDict();self.ram=OrderedDict();self.size=expert_bytes
        self.predictive=predictive;self.count=Counter();self.metrics=Counter()
        self.previous=defaultdict(tuple);self.hits=set();self.tick=0
    def check(self):
        assert len(self.gpu)<=self.limits[0] and len(self.ram)<=self.limits[1]
        assert not self.gpu.keys()&self.ram.keys()
    def ram_insert(self,key):
        if not self.limits[1]:return
        self.ram[key]=None;self.ram.move_to_end(key)
        if len(self.ram)>self.limits[1]:
            self.ram.popitem(last=False);self.metrics["ram_evictions"]+=1
    def gpu_insert(self,key,prefetch=False):
        if not self.limits[0]:return
        if key in self.gpu:return
        if key in self.ram:self.ram.pop(key)
        else:self.metrics["nvme_bytes"]+=self.size
        self.metrics["pcie_bytes"]+=self.size
        self.metrics["pcie_upload_bytes"]+=self.size
        self.metrics["prefetch_bytes" if prefetch else "demand_promotion_bytes"]+=self.size
        if len(self.gpu)>=self.limits[0]:
            ev,_=self.gpu.popitem(last=False)
            if self.limits[1]:
                self.metrics["pcie_bytes"]+=self.size
                self.metrics["pcie_download_bytes"]+=self.size
                self.ram_insert(ev)
            self.metrics["gpu_evictions"]+=1
            self.hits.discard(ev)
        self.gpu[key]=None
        if prefetch:self.hits.add(key)
    def layer(self,layer,ids):
        self.tick+=1
        # Only earlier tokens are used for prediction, never future trace data.
        if self.predictive:
            for expert in self.previous[layer][:2]:
                key=(layer,expert)
                if key in self.ram and key not in self.gpu and self.count[key]>=3:
                    if len(self.gpu)<self.limits[0] or self.count[key]>self.count[next(iter(self.gpu))]:
                        self.gpu_insert(key,True)
        for e in ids:
            key=(layer,e);self.count[key]+=1;self.metrics["requests"]+=1
            if key in self.gpu:
                self.gpu.move_to_end(key);self.metrics["gpu_hits"]+=1
                if key in self.hits:self.hits.remove(key);self.metrics["useful_prefetch"]+=1
            elif not self.predictive:
                self.metrics["ram_hits" if key in self.ram else "disk_misses"]+=1
                self.gpu_insert(key)
            else:
                if key in self.ram:
                    self.metrics["ram_hits"]+=1;self.ram.move_to_end(key)
                else:
                    self.metrics["disk_misses"]+=1;self.metrics["nvme_bytes"]+=self.size
                    self.ram_insert(key)
                hot=self.count[key]>=3
                if hot and self.limits[0] and (len(self.gpu)<self.limits[0] or
                    self.count[key]>=self.count[next(iter(self.gpu))]) and key in self.ram:
                    self.gpu_insert(key)
                else:self.metrics["cpu_executions"]+=1
        self.previous[layer]=tuple(ids);self.check()

def trace(tokens=128,layers=58,experts=256):
    rng=random.Random(120)
    for t in range(tokens):
        for layer in range(layers):
            # Synthetic locality and phase changes. Not an actual DeepSeek trace.
            start=(layer*17+(t//32)*11)%experts
            hot=[(start+i)%experts for i in range(16)]
            ids=rng.sample(hot,5)
            ids+=rng.sample([i for i in range(experts) if i not in ids],3)
            yield layer,ids

def main():
    size=8_000_000 # illustrative equal expert; excludes shared weights
    for predictive in (False,True):
        cache=Cache(11_000_000_000,34_000_000_000,size,predictive)
        for layer,ids in trace():cache.layer(layer,ids)
        m=cache.metrics
        assert m["requests"]==128*58*8
        assert m["gpu_hits"]+m["ram_hits"]+m["disk_misses"]==m["requests"]
        assert m["pcie_upload_bytes"]==m["prefetch_bytes"]+m["demand_promotion_bytes"]
        assert m["pcie_bytes"]==m["pcie_upload_bytes"]+m["pcie_download_bytes"]
        print("expert_residency_validated=yes synthetic_trace=yes policy="+("predictive" if predictive else "lru")
            +" "+" ".join(f"{k}={m[k]}" for k in ("requests","gpu_hits","ram_hits","disk_misses",
            "pcie_bytes","pcie_upload_bytes","pcie_download_bytes","nvme_bytes","cpu_executions","prefetch_bytes","useful_prefetch","gpu_evictions"))
            +f" gpu_resident_bytes={len(cache.gpu)*size} ram_resident_bytes={len(cache.ram)*size}")
if __name__=="__main__":main()
