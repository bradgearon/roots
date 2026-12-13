#!/usr/bin/env python3
"""Spark spark2_5: one real streamed completion, optional pinned host FFN.
Uses original GGUF, not RootsMap (map-aware tensor adapter is pending).
No byte readback, synthetic warmup, speculation or idle reload.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import tempfile
import time
import urllib.request

def good_local_storage(mod, storage, budget=256*2**20):
    # Preserve raw counters; allow only bounded, accounted sector tails.
    n=storage["candidate_bytes"]
    edge=storage["edge_bytes"]
    if not (n>0 and 0<=edge<1024*1024 and edge<=n//1000
            and storage["unbuffered_bytes"]+edge==n
            and storage["gpu_publication_bytes"]>=storage["unbuffered_bytes"]):
        return False
    normalized=dict(storage,unbuffered_bytes=n,edge_bytes=0)
    return mod.good_storage(normalized,False,budget=budget)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--host-layers",type=int,default=1,help="First N FFN layers in Vulkan_Host; 0 keeps all weights GPU-resident.")
    p.add_argument("--prompt",default="Question: What is 2 + 3?\nAnswer:")
    p.add_argument("--lookahead-mib",type=int,default=0,help="One-split graph lookahead budget (0 disables).")
    p.add_argument("--resident-profile",choices=("default","transfer","offload","matched"),default="default",help="For --host-layers 0, isolate streaming queue and offload settings without moving weights to host.")
    p.add_argument("--resident-diagnostic",choices=("none","mapped","device-local","no-fusion","no-graph-optimize","submit16","submit1","concurrent"),default="none",
                   help="Isolate loader, memory placement, graph optimization and submission behavior in a fully resident run.")
    p.add_argument("--native-device-local",action="store_true",help="Experimental DMA publication into non-host-visible VRAM.")
    p.add_argument("--tokens",type=int,default=16)
    p.add_argument("--context",type=int,default=2048)
    p.add_argument("--timeout",type=int,default=120)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.native_device_local and a.resident_diagnostic!="none": p.error("native device-local requires no resident diagnostic override")
    if a.host_layers and (a.resident_profile!="default" or a.resident_diagnostic!="none"): p.error("resident controls are for --host-layers 0 only")
    if not 0<=a.lookahead_mib<=1024 or (a.lookahead_mib and not a.host_layers): p.error("lookahead requires host layers and 0..1024 MiB")
    if not 0<=a.host_layers<=28 or not 512<=a.context<=32768 or not 1<=a.tokens<a.context or a.timeout<=0:
        p.error("invalid host layer, context, token or timeout limit")
    a.engine=a.engine.resolve(strict=True)
    a.model=a.model.resolve(strict=True)
    if not a.engine.is_file() or not a.model.is_file() or a.model.suffix.lower()!=".gguf":
        p.error("use the original local Spark GGUF, not a .rootsmap")
    folder=a.out.resolve() if a.out else Path(tempfile.mkdtemp(prefix="roots-spark-stream-"))
    folder.mkdir(parents=True,exist_ok=True)
    log=folder/"server.log"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    secret=secrets.token_hex(32)
    env={k:v for k,v in os.environ.items() if not k.upper().startswith("LLAMA_ARG_")}
    for k in ("WDS_NVME_PREWARM_BUFFER_BYTES","WDS_NVME_SERVER_WARM_SECONDS",
              "ROOTS_KV_PAGE_MODE","ROOTS_KV_PAGE_DIR","ROOTS_QUEST_PAGES",
              "GGML_VK_ASYNC_USE_TRANSFER_QUEUE","GGML_OP_OFFLOAD_MIN_BATCH",
              "GGML_VK_DISABLE_FUSION","GGML_VK_DISABLE_GRAPH_OPTIMIZE","GGML_VK_MAX_NODES_PER_SUBMIT",
              "GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM","GGML_VK_PREFER_HOST_MEMORY","GGML_VK_ALLOW_SYSMEM_FALLBACK",
              "WDS_NVME_ROOTSMAP","WDS_NVME_ROOTS_MAP"):
        env.pop(k,None)
    env.update(WDS_LLAMA_DIRECTSTORAGE="0",WDS_LLAMA_DIRECTSTORAGE_FINAL="0",
               WDS_LLAMA_VULKAN_BAR="1",WDS_LLAMA_VULKAN_BAR_VERIFY="0",
               WDS_NVME_GPU_PUBLICATION="1",WDS_NVME_GPU_PUBLICATION_FAST="1",
               WDS_NVME_GPU_PUBLICATION_CACHE="1",WDS_NVME_SERVER_POOL_MIB="0",
               WDS_NVME_SECTOR_LAYOUT="1",WDS_NVME_STREAM="1",WDS_NVME_PACK_SECTORS="1",
               WDS_NVME_COALESCE="1",WDS_NVME_CHUNK_KIB="65536",WDS_NVME_QUEUE_DEPTH="4",
               WDS_NVME_INFLIGHT_MIB="256",WDS_NVME_INFERENCE_STREAM="1" if a.host_layers else "0",
               WDS_NVME_INFERENCE_TRACE="1" if a.host_layers else "0",
               WDS_NVME_LOOKAHEAD_MIB=str(a.lookahead_mib))
    cmd=[str(a.engine),"-m",str(a.model),"--device","Vulkan0","-ngl","all",
         "--split-mode","none","--main-gpu","0","--fit","off","--load-mode","mmap",
         "--no-warmup","--ctx-size",str(a.context),"--parallel","1",
         "-b","256","-ub","128","--cache-ram","0","--spec-type","none",
         "--sleep-idle-seconds","-1","--host","127.0.0.1","--port",str(port),
         "--api-key",secret,"--no-webui"]
    if a.host_layers:
        pattern=r"^blk\.("+"|".join(map(str,range(a.host_layers)))+r")\.ffn_(gate|up|down)\.weight$=Vulkan_Host"
        cmd+=["--override-tensor",pattern]
    use_transfer=bool(a.host_layers or a.resident_profile in ("transfer","matched"))
    use_offload=bool(a.host_layers or a.resident_profile in ("offload","matched"))
    if use_transfer: env["GGML_VK_ASYNC_USE_TRANSFER_QUEUE"]="1"
    if use_offload:
        cmd.append("--op-offload")
        env["GGML_OP_OFFLOAD_MIN_BATCH"]="1"
    env["WDS_NVME_DEVICE_LOCAL"]="1" if a.native_device_local else "0"
    if a.native_device_local: env["GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"]="1"
    diagnostic=a.resident_diagnostic
    mapped_control=diagnostic in ("mapped","device-local")
    if mapped_control:
        env.update(WDS_LLAMA_VULKAN_BAR="0",WDS_NVME_GPU_PUBLICATION="0",
                   WDS_NVME_GPU_PUBLICATION_FAST="0",WDS_NVME_GPU_PUBLICATION_CACHE="0")
    if diagnostic=="device-local": env["GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"]="1"
    if diagnostic=="no-fusion": env["GGML_VK_DISABLE_FUSION"]="1"
    if diagnostic=="no-graph-optimize": env["GGML_VK_DISABLE_GRAPH_OPTIMIZE"]="1"
    if diagnostic in ("submit16","submit1"): env["GGML_VK_MAX_NODES_PER_SUBMIT"]=diagnostic[6:]
    if diagnostic=="concurrent":
        # Same patched concurrent buffer allocation option as streaming,
        # but no host weight inputs, hence no eligible lookahead copies.
        env["WDS_NVME_LOOKAHEAD_MIB"]="128"
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def request(path,body=None,timeout=2):
        req=urllib.request.Request(f"http://127.0.0.1:{port}{path}",
            data=None if body is None else json.dumps(body).encode(),
            headers={"Authorization":"Bearer "+secret,"Content-Type":"application/json"})
        return opener.open(req,timeout=timeout)
    report={"model":str(a.model),"engine":str(a.engine),"source":"original_gguf",
            "rootsmap_used":False,"host_layers":a.host_layers,"lookahead_mib":a.lookahead_mib,"log":str(log),
            "resident_profile":a.resident_profile,"resident_diagnostic":diagnostic,
            "native_device_local_requested":a.native_device_local,
            "mapped_control_requested":mapped_control,"async_transfer_queue_requested":use_transfer,
            "explicit_op_offload_requested":use_offload,"offload_min_batch":env.get("GGML_OP_OFFLOAD_MIN_BATCH"),
            "fast_observed":False,"host_stream_observed":False}
    print("Spark native log:",log,flush=True)
    with log.open("wb") as output:
        started=time.perf_counter()
        proc=subprocess.Popen(cmd,cwd=a.engine.parent,env=env,stdout=output,stderr=subprocess.STDOUT)
        try:
            while True:
                if proc.poll() is not None: raise RuntimeError(f"engine exited {proc.returncode}")
                if time.perf_counter()-started>a.timeout: raise TimeoutError("model readiness timeout")
                try:
                    with request("/health") as response:
                        if json.load(response).get("status")=="ok": break
                except (OSError,ValueError): pass
                time.sleep(.05)
            report["ready_ms"]=(time.perf_counter()-started)*1000
            before=log.read_bytes()
            offset=len(before)
            start=time.perf_counter()
            parts=[];tokens=[];final=None;ttft=None
            print("Spark: ",end="",flush=True)
            with request("/completion",{"prompt":a.prompt,"n_predict":a.tokens,
                         "temperature":0,"seed":42,"stream":True,"cache_prompt":False,
                         "return_tokens":True},a.timeout) as response:
                for raw in response:
                    if not raw.startswith(b"data:"): continue
                    data=raw[5:].strip()
                    if data==b"[DONE]": break
                    event=json.loads(data)
                    if event.get("error"): raise RuntimeError(str(event["error"]))
                    if event.get("stop"):
                        final=event
                        break
                    part=event.get("content","")
                    ids=event.get("tokens",[])
                    if ttft is None and (part or ids):
                        ttft=(time.perf_counter()-start)*1000
                    parts.append(part);tokens.extend(ids)
                    print(part,end="",flush=True)
            print(flush=True)
            report.update(request_ms=(time.perf_counter()-start)*1000,ttft_ms=ttft,
                          text="".join(parts),tokens=tokens)
            if final is None or ttft is None or not final.get("tokens_predicted"):
                raise RuntimeError("missing streamed generation or final timings")
            report["timings"]=final.get("timings",{})
            # Allow the native logger to flush through process shutdown.
            report["stream_completed"]=True
        except Exception as e:
            report["error"]=str(e).replace(secret,"[redacted]")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired: proc.kill();proc.wait()
            report["owned_process_exited"]=proc.poll() is not None
    raw=log.read_bytes()
    if "ready_ms" in report:
        # Reuse the existing parser; this mixed-placement test deliberately
        # does not claim full-model GPU coverage (host tensors excluded).
        spec=importlib.util.spec_from_file_location("residency",Path(__file__).with_name("vulkan-server-residency-check.py"))
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        initial=mod.storage(raw[:offset].decode("utf-8",errors="replace"))
        later=raw[offset:].decode("utf-8",errors="replace")
        copies=re.findall(r"roots inference weight copy: bytes=(\d+) async=([01])",later)
        report["startup_storage"]=initial
        report["request_host_copy_bytes"]={"async":sum(int(n) for n,x in copies if x=="1"),
                                          "sync":sum(int(n) for n,x in copies if x=="0"),
                                          "calls":len(copies)}
        ahead=re.findall(r"roots inference lookahead: copies=(\d+) bytes=(\d+)",later)
        report["lookahead_copies"]=sum(int(n) for n,b in ahead)
        report["lookahead_bytes"]=sum(int(b) for n,b in ahead)
        report["lookahead_observed"]=bool(report["lookahead_copies"])
        report["host_stream_observed"]=bool(report["request_host_copy_bytes"]["async"])
        report["no_weight_reload"]=initial==mod.storage(raw.decode("utf-8",errors="replace"))
        report["fast_observed"]=(bool(report.get("stream_completed")) and
             (good_local_storage(mod,initial) if a.native_device_local else mod.good_storage(initial,False,budget=256*2**20)) and initial["gpu_publication_bytes"]>0 and
             report["no_weight_reload"] and (not a.host_layers or report["host_stream_observed"])
             and (not a.lookahead_mib or report["lookahead_observed"]))
    # Keep diagnostic output bounded; the original log retains all rows.
    text=raw.decode("utf-8",errors="replace")
    report["override_rows"]=list(dict.fromkeys(re.findall(r"roots inference override: ([^\r\n]+)",text)))[:100]
    report["route_rows"]=list(dict.fromkeys(re.findall(r"roots inference route: ([^\r\n]+)",text)))[:100]
    report["offload_rows"]=list(dict.fromkeys(re.findall(r"roots inference offload: ([^\r\n]+)",text)))[:100]
    report["backend_memory_rows"]=[line.strip() for line in text.splitlines()
        if re.search(r"(model|compute|KV|output).*buffer size|offload(ed|ing).*layers|Vulkan.*memory|Vulkan device limits",line,re.I)][:100]
    local_rows=re.findall(r"WDS Vulkan device-local publication: status=(\d+) tensors=(\d+) gpu_bytes=(\d+)",text)
    report["device_local_gpu_bytes"]=sum(int(n) for status,tensors,n in local_rows if status=="1")
    if a.native_device_local:
        report["fast_observed"]=bool(report["fast_observed"] and local_rows and all(status=="1" for status,_,_ in local_rows)
            and report["device_local_gpu_bytes"]>0 and report["device_local_gpu_bytes"]==report.get("startup_storage",{}).get("gpu_publication_bytes"))
    report["allocation_rows"]=[line.strip() for line in text.splitlines()
        if "model buffer size" in line or "Failed to allocate pinned memory" in line][:50]
    if a.host_layers and not report["host_stream_observed"]:
        report["diagnostic"]="No async host-weight copy observed. Inspect override, actual buffer and scheduling rows; this does not by itself prove CPU execution."
    report["note"]="Async host-weight copy acceptance is not proof of physical DMA overlap. No byte qualification; no RootsMap interception."
    if mapped_control:
        # A mapped control is not a fast GPU-publication pass. Never
        # silently promote the control to fast_observed.
        initial=report.get("startup_storage",{})
        report["mapped_control_observed"]=bool(report.get("stream_completed") and
            report.get("no_weight_reload") and initial.get("gpu_publication_bytes")==0 and
            initial.get("verified_bytes")==0)
    (folder/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
    print("Report:",folder/"report.json")
    return 0 if (report.get("mapped_control_observed") if mapped_control else report["fast_observed"]) and not report.get("error") else 1

if __name__=="__main__":
    raise SystemExit(main())
