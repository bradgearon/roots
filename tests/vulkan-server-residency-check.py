"""Exercise the real llama-server pool across idle, wake, expiry, wake.

Only starts/stops its own authenticated loopback instance. By default
all three model loads must pass complete GPU byte readback. No physical
VRAM release or P2P qualification is inferred from pool accounting.
"""
import argparse
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

def fields(text,prefix):
    return [dict(re.findall(r"(\w+)=(\S+)",line))
            for line in re.findall(re.escape(prefix)+r"([^\r\n]+)",text)]

def pool_events(text):
    rows=fields(text,"WDS Vulkan server residency: ")
    return [{k:int(v) if v.isdecimal() else v for k,v in row.items()} for row in rows]

def storage(text):
    rows=fields(text,"WDS Vulkan storage v2: ")
    keys=("candidate_bytes","unbuffered_bytes","verified_bytes","buffered_bytes","edge_bytes",
          "fallback_bytes","skipped","unbuffered_failures","buffered_failures","shared_memory_bytes")
    s={key:sum(int(row.get(key,0)) for row in rows) for key in keys}
    s["read_ms"]=sum(float(row.get("read_ms",0)) for row in rows)
    q=fields(text,"WDS Vulkan NVMe queue: ")
    s["queue_records"]=[{k:int(v) for k,v in row.items() if v.isdecimal()} for row in q if int(row.get("requests",0))>0]
    s["timing"]={key:sum(float(row.get(key,0)) for row in fields(text,"WDS Vulkan NVMe timing: "))
                 for key in ("unbuffered_ms","gpu_verify_ms","batch_wall_ms")}
    s["fast_bytes"]=sum(int(row.get("fast_bytes",0))
                        for row in fields(text,"WDS Vulkan NVMe admission: "))
    s["metadata_cache"]=[{k:float(v) if "." in v else int(v)
                          for k,v in row.items()}
                         for row in fields(text,"WDS Vulkan metadata cache: ")]
    s["gpu_publication_bytes"]=sum(int(row.get("gpu_publication_bytes",0)) for row in fields(text,"WDS Vulkan NVMe gpu_publication: "))
    s["gpu_publication_details"]=fields(text,"WDS Vulkan GPU ingress detail: ")
    return s

def good_storage(s,verify,expected=None,budget=64*2**20):
    n=s["candidate_bytes"]
    return (n>0 and (expected is None or n==expected)
            and s["unbuffered_bytes"]==n
            and s["verified_bytes"]==(n if verify else 0)
            and s["fast_bytes"]==(0 if verify else n)
            and bool(s["queue_records"])
            and all(row.get("inflight_budget_bytes",64*2**20)==budget and
                    0<row.get("inflight_limit_bytes",0)<=budget and
                    row.get("peak_pending_bytes",0)<=row.get("inflight_limit_bytes",0)
                    for row in s["queue_records"])
            and not any(s[k] for k in ("buffered_bytes","edge_bytes","fallback_bytes","skipped",
                                     "unbuffered_failures","buffered_failures","shared_memory_bytes")))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--device",default="Vulkan0")
    p.add_argument("--pool-mib",type=int,default=4096)
    p.add_argument("--idle-seconds",type=int,default=2)
    p.add_argument("--warm-seconds",type=int,default=8)
    p.add_argument("--port",type=int,default=18082)
    p.add_argument("--timeout",type=int,default=120)
    p.add_argument("--prewarm-buffer-bytes",help="CSV exact prior weight buffer capacities, prepare before initial model load; requires --fast --gpu-publication-cache.")
    p.add_argument("--gpu-publication-cache",action="store_true",help="Require actual GPU publication and staging reuse across warm and expired wakes; RAM ring remains device-owned after weight-pool expiry.")
    p.add_argument("--resident-prefetch",action="store_true",help="Load real weights once before demand; keep the same inference server ready, without idle unload.")
    p.add_argument("--prefetch-hold-seconds",type=float,default=2.0)
    p.add_argument("--fast",action="store_true",help="No-readback performance run; not full byte qualification")
    opt=p.parse_args()
    if opt.resident_prefetch and (not opt.fast or not opt.gpu_publication_cache or opt.prewarm_buffer_bytes or not 0<=opt.prefetch_hold_seconds<=120):
        p.error("--resident-prefetch requires --fast --gpu-publication-cache, no synthetic prewarm, and hold 0..120 s")
    if opt.prewarm_buffer_bytes and (not opt.fast or not opt.gpu_publication_cache or not re.fullmatch(r"[1-9][0-9]*(,[1-9][0-9]*){0,255}",opt.prewarm_buffer_bytes)):
        p.error("--prewarm-buffer-bytes requires --fast --gpu-publication-cache and positive decimal byte capacities")
    if (not re.fullmatch(r"Vulkan\d+",opt.device) or not 1<=opt.pool_mib<=65536
        or not 1<=opt.idle_seconds<=60 or not 3<=opt.warm_seconds<=120):
        p.error("Expected explicit Vulkan device, 1..65536 MiB pool, 1..60 s idle, 3..120 s warm retention")
    try:
        budget_mib=int(os.environ.get("WDS_NVME_INFLIGHT_MIB","256" if opt.gpu_publication_cache else "64"))
    except ValueError:
        p.error("WDS_NVME_INFLIGHT_MIB must be 64..256")
    if not 64<=budget_mib<=256: p.error("WDS_NVME_INFLIGHT_MIB must be 64..256")
    exe=opt.engine.resolve(strict=True);model=opt.model.resolve(strict=True)
    with socket.socket() as s: s.bind(("127.0.0.1",opt.port))
    help_run=subprocess.run([str(exe),"--help"],cwd=exe.parent,
                           stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace",timeout=30)
    if help_run.returncode or "wds-vulkan-server-residency-v1" not in help_run.stdout:
        p.error("Rebuild the server with the native server-residency marker")
    folder=Path(tempfile.mkdtemp(prefix="wds-vulkan-server-"))
    log=folder/"server.log"
    secret=secrets.token_hex(32)
    env={k:v for k,v in os.environ.items() if not k.upper().startswith("LLAMA_ARG_")}
    for key in ("ROOTS_KV_PAGE_MODE","ROOTS_KV_PAGE_DIR","ROOTS_QUEST_PAGES"):
        env.pop(key,None)
    env.update({"WDS_LLAMA_DIRECTSTORAGE":"0","WDS_LLAMA_DIRECTSTORAGE_FINAL":"0",
                "WDS_LLAMA_VULKAN_BAR":"1","WDS_LLAMA_VULKAN_BAR_VERIFY":"0" if opt.fast else "1",
                "WDS_NVME_SECTOR_LAYOUT":"1","WDS_NVME_STREAM":"1","WDS_NVME_PACK_SECTORS":"1",
                "WDS_NVME_COALESCE":"1","WDS_NVME_METADATA_CACHE":"1","WDS_NVME_TRACE":"0",
                "WDS_NVME_SERVER_POOL_MIB":str(opt.pool_mib),"WDS_NVME_SERVER_WARM_SECONDS":str(opt.warm_seconds)})
    env.pop("WDS_NVME_PREWARM_BUFFER_BYTES",None)
    if opt.prewarm_buffer_bytes: env["WDS_NVME_PREWARM_BUFFER_BYTES"]=opt.prewarm_buffer_bytes
    env.update({"WDS_NVME_GPU_PUBLICATION":"1" if opt.gpu_publication_cache else "0",
                "WDS_NVME_GPU_PUBLICATION_FAST":"1" if opt.gpu_publication_cache and opt.fast else "0",
                "WDS_NVME_GPU_PUBLICATION_CACHE":"1" if opt.gpu_publication_cache else "0"})
    if opt.gpu_publication_cache:
        env["WDS_NVME_INFLIGHT_MIB"]=str(budget_mib)
        env.setdefault("WDS_NVME_CHUNK_KIB","65536")
        env.setdefault("WDS_NVME_QUEUE_DEPTH","4")
    if opt.resident_prefetch:
        env["WDS_NVME_SERVER_POOL_MIB"]="0"
        env.pop("WDS_NVME_SERVER_WARM_SECONDS",None)
    args=[str(exe),"-m",str(model),"--host","127.0.0.1","--port",str(opt.port),
          "--api-key",secret,"--load-mode","mmap","-ngl","all","--device",opt.device,
          "--split-mode","none","--main-gpu","0","--fit","off","--no-warmup",
          "--ctx-size","2048","--parallel","1","--cache-ram","0","--spec-type","none",
          "--sleep-idle-seconds",str(-1 if opt.resident_prefetch else opt.idle_seconds),"--no-webui"]
    report={"engine":str(exe),"model":str(model),"pool_mib":opt.pool_mib,
            "idle_seconds":opt.idle_seconds,"warm_seconds":opt.warm_seconds,"fast":opt.fast,
            "inflight_budget_mib":budget_mib,"gpu_publication_cache_requested":opt.gpu_publication_cache,"resident_prefetch":opt.resident_prefetch,
            "qualified":False,"fast_observed":False,"native_p2p_qualified":False,"log":str(log)}
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def request(route,payload=None,timeout=2):
        req=urllib.request.Request(f"http://127.0.0.1:{opt.port}/{route}",
            data=None if payload is None else json.dumps(payload).encode("utf-8"),
            headers={"Authorization":"Bearer "+secret,"Content-Type":"application/json"})
        with opener.open(req,timeout=timeout) as response: return json.load(response)
    def read_log(): return log.read_text(encoding="utf-8",errors="replace")
    def wait_for(predicate,seconds,label):
        end=time.monotonic()+seconds
        while time.monotonic()<end:
            if proc.poll() is not None:
                raise RuntimeError(f"Owned engine exited {proc.returncode} while {label}")
            try:
                value=predicate()
                if value: return value
            except (OSError,urllib.error.URLError,json.JSONDecodeError):
                pass
            time.sleep(0.05)
        raise RuntimeError("Timed out "+label)
    def wait_event(name,count):
        def find():
            rows=[r for r in pool_events(read_log()) if r.get("event")==name]
            return rows[count-1] if len(rows)>=count else None
        return wait_for(find,opt.timeout+opt.warm_seconds,name)
    def complete():
        start=time.monotonic()
        result=request("completion",{"prompt":"The sum of two and three is",
            "n_predict":8,"temperature":0,"seed":42,"cache_prompt":False,
            "return_tokens":True,"stream":False},timeout=opt.timeout)
        tokens=result.get("tokens")
        if not isinstance(tokens,list) or not tokens or not all(isinstance(t,int) for t in tokens):
            raise RuntimeError("Missing generated token IDs")
        return {"tokens":tokens,"request_ms":1000*(time.monotonic()-start)}
    print("Native server residency log:",log,flush=True)
    start=time.monotonic()
    with log.open("w",encoding="utf-8") as output:
        proc=subprocess.Popen(args,cwd=exe.parent,env=env,stdout=output,stderr=subprocess.STDOUT)
        try:
            wait_for(lambda:request("health").get("status")=="ok",opt.timeout,"initial health")
            report["initial_ready_ms"]=1000*(time.monotonic()-start)
            if request("props").get("is_sleeping"):
                raise RuntimeError("Server entered sleep before initial decode; increase --idle-seconds")
            if opt.resident_prefetch:
                # The server owns the actual loaded model and context.
                # No synthetic bytes or second load are needed at demand.
                before=storage(read_log())
                report["prefetch_ms"]=report["initial_ready_ms"]
                report["prefetch_storage"]=before
                time.sleep(opt.prefetch_hold_seconds)
                if proc.poll() is not None or request("health").get("status")!="ok" or request("props").get("is_sleeping"):
                    raise RuntimeError("Prefetched server did not remain ready")
                report["requests"]=[complete(),complete(),complete()]
                after=storage(read_log())
                report["after_requests_storage"]=after
                unchanged=before==after
                parity=all(r["tokens"]==report["requests"][0]["tokens"] for r in report["requests"])
                clean=(good_storage(before,False,budget=budget_mib*2**20)
                       and before["gpu_publication_bytes"]>0
                       and bool(before["gpu_publication_details"])
                       and all(row.get("dedicated_transfer")=="1" for row in before["gpu_publication_details"]))
                report["no_weight_reload"]=unchanged
                report["identical_tokens"]=parity
                report["full_weight_coverage"]=clean
                report["fast_observed"]=clean and unchanged and parity
            else:
                report["initial"]=complete()
                print("Waiting for first idle park",flush=True)
                park1=wait_event("parked",1)
                wait_for(lambda:request("props").get("is_sleeping") is True,10,"first sleeping state")
                report["first_park"]=park1
                if not 0<park1["retained_bytes"]<=opt.pool_mib*2**20:
                    raise RuntimeError("First park did not retain bounded GPU capacity")
                report["warm_wake"]=complete()
                wake1=wait_event("woke",1)
                report["first_wake"]=wake1
                if wake1["hits"]<=park1["hits"] or wake1["reused_bytes"]<=park1["reused_bytes"]:
                    raise RuntimeError("Warm wake did not reuse GPU allocations")
                print("Waiting for second park and retention expiry",flush=True)
                park2=wait_event("parked",2)
                expired=wait_event("idle_expired",1)
                report["second_park"]=park2;report["expiry"]=expired
                if expired["hits"]!=park2["hits"] or expired["retained_bytes"]!=0 or expired["evicted_bytes"]<park2["retained_bytes"]:
                    raise RuntimeError("Idle expiry did not trim retained capacity")
                wait_for(lambda:request("props").get("is_sleeping") is True,10,"expired sleeping state")
                report["expired_wake"]=complete()
                wake2=wait_event("woke",2)
                report["second_wake"]=wake2
                if wake2["hits"]!=expired["hits"] or wake2["fresh_bytes"]<=expired["fresh_bytes"]:
                    raise RuntimeError("Expired wake unexpectedly reused released allocations")
                raw=read_log()
                # The first park terminates the initial load. Each woke
                # marker terminates one subsequent model load.
                markers=list(re.finditer(r"WDS Vulkan server residency: event=(parked|woke|idle_expired)\b[^\r\n]*",raw))
                boundaries=[m.end() for m in markers if m[1] in ("parked","woke")]
                first=next(m for m in markers if m[1]=="parked")
                wakes=[m for m in markers if m[1]=="woke"]
                if len(wakes)!=2: raise RuntimeError("Unexpected additional wake")
                reports=[storage(raw[:first.start()]),
                         storage(raw[first.end():wakes[0].start()]),
                         storage(raw[wakes[0].end():wakes[1].start()])]
                report["loads"]=reports
                n=reports[0]["candidate_bytes"]
                clean=all(good_storage(r,not opt.fast,n,budget_mib*2**20) for r in reports)
                hits=(len(reports[0]["metadata_cache"])==1
                      and reports[0]["metadata_cache"][0].get("metadata_hit")==0
                      and all(len(r["metadata_cache"])==1 and r["metadata_cache"][0].get("metadata_hit")==1
                              and r["metadata_cache"][0].get("vocab_hit")==1 for r in reports[1:]))
                parity=report["initial"]["tokens"]==report["warm_wake"]["tokens"]==report["expired_wake"]["tokens"]
                report["identical_tokens"]=parity;report["full_weight_coverage"]=clean
                report["metadata_hits"]=hits
                cache_ok=True
                if opt.gpu_publication_cache:
                    details=[row for r in reports for row in r["gpu_publication_details"]]
                    prewarm_rows=fields(raw,"WDS Vulkan pool prewarm: ")
                    report["prewarm"]=prewarm_rows
                    prewarm_ok=(not opt.prewarm_buffer_bytes or (len(prewarm_rows)==1 and int(prewarm_rows[0].get("bytes",0))==sum(map(int,opt.prewarm_buffer_bytes.split(","))) and park1["hits"]==len(opt.prewarm_buffer_bytes.split(",")) and park1["misses"]==0))
                    cache_ok=(prewarm_ok and all(r["gpu_publication_bytes"]>0 and r["gpu_publication_details"] for r in reports)
                              and bool(details) and all(row.get("cache_enabled")=="1" and row.get("dedicated_transfer")=="1" for row in details)
                              and details[0].get("cache_hit")==("1" if opt.prewarm_buffer_bytes else "0") and all(row.get("cache_hit")=="1" for row in details[1:]))
                    report["gpu_ingress_cache_observed"]=cache_ok
                success=clean and hits and parity and cache_ok
                report["qualified"]=success and not opt.fast
                report["fast_observed"]=success and opt.fast
        except (RuntimeError,OSError,ValueError,KeyError,StopIteration) as e:
            report["error"]=str(e).replace(secret,"[redacted]")
            report["failure_tail"]=[x.replace(secret,"[redacted]") for x in read_log().splitlines()[-100:]]
        finally:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired: proc.kill();proc.wait()
            report["owned_process_exited"]=proc.poll() is not None
    report["note"]="Pool trim reports released GGML allocations, not independently measured free VRAM. Existing Astro pressure unload still requires process termination. Slot/KV state is not retained by sleep."
    if opt.resident_prefetch:
        report["note"]="Explicit real-model prefetch, same owned process, no byte readback or synthetic data. No speculative model selection or physical peer DMA claim."
    (folder/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
    print("Report:",folder/"report.json")
    return 0 if (report["qualified"] or report["fast_observed"]) and report["owned_process_exited"] else 1

if __name__=="__main__":
    raise SystemExit(main())
