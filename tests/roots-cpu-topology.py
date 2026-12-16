#!/usr/bin/env python3
"""Report Windows CPU-set topology; never apply affinity automatically."""
import ctypes
from ctypes import wintypes
import json
import os
import struct

def topology():
    if os.name != "nt":
        raise RuntimeError("Windows CPU sets are required")
    k=ctypes.WinDLL("kernel32",use_last_error=True)
    query=k.GetSystemCpuSetInformation
    query.argtypes=[ctypes.c_void_p,wintypes.ULONG,ctypes.POINTER(wintypes.ULONG),wintypes.HANDLE,wintypes.ULONG]
    query.restype=wintypes.BOOL
    k.GetCurrentProcess.restype=wintypes.HANDLE
    process=k.GetCurrentProcess()
    size=wintypes.ULONG()
    query(None,0,ctypes.byref(size),process,0)
    if not 0<size.value<=16*1024*1024:
        raise RuntimeError("CPU set size unavailable")
    buf=ctypes.create_string_buffer(size.value)
    if not query(buf,len(buf),ctypes.byref(size),process,0):
        raise ctypes.WinError(ctypes.get_last_error())
    rows=[]
    pos=0
    while pos<size.value:
        if size.value-pos<8: raise RuntimeError("invalid CPU set record header")
        n,kind=struct.unpack_from("<II",buf,pos)
        if n<8 or n>size.value-pos: raise RuntimeError("invalid CPU set record size")
        if kind==0:
            if n<20: raise RuntimeError("short CPU set record")
            ident,group,logical,core,cache,numa,eff,flags=struct.unpack_from("<IHBBBBBB",buf,pos+8)
            rows.append(dict(id=ident,group=group,logical=logical,core=core,cache=cache,numa=numa,
                             efficiency_class=eff,parked=bool(flags&1),
                             allocated=bool(flags&2),allocated_to_process=bool(flags&4)))
        pos+=n
    groups=sorted({r["group"] for r in rows})
    out=dict(groups=groups,cpu_sets=rows)
    if groups!=[0]:
        out["note"]="Multiple processor groups: flat llama.cpp mask suggestions intentionally omitted."
        return out
    getmask=k.GetProcessAffinityMask
    getmask.argtypes=[wintypes.HANDLE,ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(ctypes.c_size_t)]
    getmask.restype=wintypes.BOOL
    allowed,system=ctypes.c_size_t(),ctypes.c_size_t()
    if not getmask(process,ctypes.byref(allowed),ctypes.byref(system)):
        raise ctypes.WinError(ctypes.get_last_error())
    eligible=[r for r in rows if allowed.value&(1<<r["logical"]) and
              (not r["allocated"] or r["allocated_to_process"])]
    def profile(items):
        indices=sorted({r["logical"] for r in items})
        return dict(logical_cpus=indices,threads=len(indices),mask=format(sum(1<<i for i in indices),"x"))
    out["all_available"]=profile(eligible)
    out["classes"]={str(c):profile([r for r in eligible if r["efficiency_class"]==c])
                    for c in sorted({r["efficiency_class"] for r in eligible},reverse=True)}
    if eligible:
        # Higher Windows efficiency class indicates a faster, less efficient CPU set.
        highest=max(r["efficiency_class"] for r in eligible)
        out["highest_performance_class"]=profile([r for r in eligible if r["efficiency_class"]==highest])
        unique={}
        for r in sorted(eligible,key=lambda r:(-r["efficiency_class"],r["logical"])):
            unique.setdefault((r["group"],r["core"]),r)
        out["one_logical_per_core"]=profile(unique.values())
    out["note"]="Masks are suggestions for the current single-group process affinity. Parked cores may unpark. No affinity was applied."
    return out

if __name__=="__main__":
    print(json.dumps(topology(),indent=2))
