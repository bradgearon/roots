"""Windows GPU storage hardware acceptance. Requires real GGUF on a local SSD.
Run when the desktop GPU is idle. No model download, no unrelated process termination.
Timing is observed for the current OS cache state; this does not flush the cache."""
import argparse
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

# The engine is loopback HTTP only. build_opener() installs an HTTPSHandler
# and eagerly loads Windows root certificates on every call even for HTTP.
# Use only the handlers required by this local, non-redirecting API.
def _loopback_opener():
    opener = urllib.request.OpenerDirector()
    opener.add_handler(urllib.request.HTTPHandler())
    opener.add_handler(urllib.request.HTTPDefaultErrorHandler())
    opener.add_handler(urllib.request.HTTPErrorProcessor())
    return opener


def request(port, route, payload=None, timeout=10):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(f"http://127.0.0.1:{port}/{route}", data=data,
                                 headers={"Content-Type": "application/json"})
    opener = _loopback_opener()
    with opener.open(req, timeout=timeout) as response:
        return json.load(response)

def startup_error(log, message):
    # Logs are written by the native child directly to a file. Do not
    # confuse its exception/abort with a Python interpreter failure.
    try:
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-120:]
    except OSError:
        tail = []
    print(f"\nNative engine log: {log}", flush=True)
    print("\n".join(tail) if tail else "(no native output)", flush=True)
    return RuntimeError(f"{message}; see {log}")


def run(exe, model, log, mode, port, timeout, device=None, batch_tensors=None, overrides=None):
    enabled = mode in ("staged", "final")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))
    env = dict(os.environ)
    env = {k: v for k, v in env.items() if not k.upper().startswith("LLAMA_ARG_")}
    env["WDS_LLAMA_DIRECTSTORAGE"] = "1" if enabled else "0"
    env["WDS_LLAMA_DIRECTSTORAGE_FINAL"] = "1" if mode == "final" else "0"
    env["WDS_LLAMA_DIRECTSTORAGE_VERIFY"] = "1" if enabled else "0"
    env["WDS_LLAMA_GDS_PROBE"] = "1" if mode == "gds-probe" else "0"
    env["WDS_LLAMA_VULKAN_BAR"] = "1" if mode in ("vulkan-bar","vulkan-fast") else "0"
    env["WDS_LLAMA_VULKAN_BAR_VERIFY"] = "1" if mode == "vulkan-bar" else "0"
    env["WDS_NVME_GPU_PUBLICATION"] = "0"
    env["WDS_NVME_GPU_PUBLICATION_FAST"] = "0"
    env.setdefault("WDS_NVME_TRACE", "0")
    # Fresh-process tests must not inherit a standalone server's warm
    # retention policy. Use the dedicated residency tests for that.
    env["WDS_NVME_SERVER_POOL_MIB"] = "0"
    env["WDS_NVME_SERVER_WARM_SECONDS"] = "0"
    if overrides:
        env.update(overrides)
    if batch_tensors is not None:
        env["WDS_NVME_BATCH_TENSORS"] = str(batch_tensors)
    if device is not None:
        for key in ("ROOTS_KV_PAGE_MODE", "ROOTS_KV_PAGE_DIR", "ROOTS_QUEST_PAGES"):
            env.pop(key, None)
    args = [str(exe), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
            "--load-mode", "none" if mode == "final" else "mmap", "-ngl", "all",
            "--ctx-size", "2048", "--parallel", "1", "--no-warmup", "--fit", "off"]
    if device is not None:
        args += ["--device", device, "--split-mode", "none", "--main-gpu", "0"]
    print(f"Starting {mode}: model={model} sector_layout={env.get('WDS_NVME_SECTOR_LAYOUT','default')}", flush=True)
    print(f"Native log: {log}", flush=True)
    started = time.monotonic()
    with log.open("w", encoding="utf-8") as output:
        proc = subprocess.Popen(args, cwd=exe.parent, env=env, stdout=output, stderr=subprocess.STDOUT)
        try:
            while time.monotonic() - started < timeout:
                if proc.poll() is not None:
                    raise startup_error(log, f"Owned engine exited {proc.returncode} (0x{proc.returncode & 0xffffffff:08X})")
                try:
                    if request(port, "health", timeout=2).get("status") == "ok":
                        if proc.poll() is not None:
                            raise startup_error(log, f"Engine exited during readiness: {proc.returncode}")
                        break
                except (OSError, urllib.error.URLError, json.JSONDecodeError):
                    time.sleep(0.025)
            else:
                raise startup_error(log, "Owned engine not ready before timeout")
            ready = time.monotonic() - started
            outputs = []
            for prompt in ["Complete the sentence: The sky is", "The sum of two and three is"]:
                result = request(port, "completion", {
                    "prompt": prompt, "n_predict": 24, "temperature": 0, "seed": 42,
                    "cache_prompt": False, "return_tokens": True, "stream": False
                }, timeout=120)
                tokens = result.get("tokens")
                if not isinstance(tokens, list) or not tokens or not all(isinstance(x, int) for x in tokens):
                    raise RuntimeError("The engine did not return actual token IDs")
                outputs.append({"tokens": tokens, "content": result.get("content"), "timings": result.get("timings")})
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    text = log.read_text(encoding="utf-8", errors="replace")
    matches = re.findall(r"WDS DirectStorage: completed (\d+) tensor\(s\), (\d+) bytes, ([\d.]+) ms", text)
    paths = re.findall(r"WDS DirectStorage: final allocation bytes=(\d+); staged bytes=(\d+)", text)
    final_bytes = sum(int(x[0]) for x in paths)
    staged_bytes = sum(int(x[1]) for x in paths)
    total_bytes = sum(int(x[1]) for x in matches)
    verified_bytes = sum(int(x) for x in re.findall(r"WDS DirectStorage: verified GPU bytes=(\d+)", text))
    if final_bytes + staged_bytes != total_bytes:
        raise RuntimeError(f"Inconsistent transfer counters; see {log}")
    probes = []
    for line in re.findall(r"WDS GDS probe: ([^\r\n]+)", text):
        fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
        if fields:
            probes.append({k: int(v) if re.fullmatch(r"-?\d+", v) else v for k, v in fields.items()})
    vk_paths = re.findall(r"WDS Vulkan BAR: tensors=(\d+) accepted_bytes=(\d+) edge_bytes=(\d+) verified_bytes=(\d+) skipped=(\d+) failures=(\d+) read_ms=([\d.]+) native_p2p_qualified=false", text)
    vk = {key: sum(int(row[i]) for row in vk_paths) for i, key in enumerate(
        ("tensors", "accepted_bytes", "edge_bytes", "verified_bytes", "skipped", "failures"))}
    vk["read_ms"] = sum(float(row[6]) for row in vk_paths)
    keys = ("tensors", "unbuffered_bytes", "buffered_bytes", "edge_bytes",
            "verified_bytes", "candidate_bytes", "fallback_bytes", "shared_memory_bytes",
            "skipped", "unbuffered_failures", "buffered_failures")
    rows = re.findall(r"WDS Vulkan storage v2: tensors=(\d+) unbuffered_bytes=(\d+) buffered_bytes=(\d+) edge_bytes=(\d+) verified_bytes=(\d+) candidate_bytes=(\d+) fallback_bytes=(\d+) shared_memory_bytes=(\d+) skipped=(\d+) unbuffered_failures=(\d+) buffered_failures=(\d+) read_ms=([\d.]+) native_p2p_qualified=false", text)
    portable = {key: sum(int(row[i]) for row in rows) for i, key in enumerate(keys)}
    portable["read_ms"] = sum(float(row[len(keys)]) for row in rows)
    portable["completed_bytes"] = portable["unbuffered_bytes"] + portable["buffered_bytes"] + portable["edge_bytes"]
    if portable["completed_bytes"] + portable["fallback_bytes"] != portable["candidate_bytes"]:
        raise RuntimeError(f"Inconsistent Vulkan storage coverage; see {log}")
    portable["record_count"] = len(rows)
    portable["activation_count"] = len(re.findall(r"WDS Vulkan storage activation v3:",text))
    portable["contexts"] = [dict(re.findall(r"(\w+)=(\d+)",line))
        for line in re.findall(r"WDS Vulkan storage context: ([^\r\n]+)",text)]
    admission = {}
    for line in re.findall(r"WDS Vulkan NVMe admission: ([^\r\n]+)",text):
        for key,value in re.findall(r"(\w+)=(\d+)",line):
            if key=="verify":
                admission[key]=max(admission.get(key,0),int(value))
            else:
                admission[key]=admission.get(key,0)+int(value)
    portable["admission"]=admission
    portable["fast_bytes"]=admission.get("fast_bytes",0)
    if admission and portable["verified_bytes"]+portable["fast_bytes"] != portable["completed_bytes"]:
        raise RuntimeError(f"Inconsistent verification/fast accounting; see {log}")
    if mode in ("vulkan-bar","vulkan-fast"):
        if not portable["activation_count"] and not rows:
            portable["activation_problem"]="No native load records: check engine/DLL version, flags and raw log."
        elif not portable["completed_bytes"]:
            portable["activation_problem"]="Native loader admitted zero storage bytes; inspect context/admission counters and raw log."
        if portable.get("activation_problem"):
            print(f"{mode}: {portable['activation_problem']} Log: {log}",flush=True)
    queue_records = []
    for line in re.findall(r"WDS Vulkan NVMe queue: ([^\r\n]+)", text):
        queue_records.append({k: int(v) for k,v in re.findall(r"(\w+)=(\d+)",line)})
    portable["queue"] = {
        "batches": sum(x.get("batches",0) for x in queue_records),
        "requests": sum(x.get("requests",0) for x in queue_records),
        **{key:max((x.get(key,0) for x in queue_records),default=0)
           for key in ("effective_depth","effective_chunk_bytes","inflight_limit_bytes","inflight_budget_bytes","peak_pending_bytes","peak_pending","peak_batch_tensors","peak_pending_tensors",
                       "peak_unbuffered_tensors","peak_buffered_tensors")},
        "records": queue_records,
    }
    for label, target in (("timing","timing"),("layout","layout"),("envelopes","envelopes"),
                          ("stream","stream"),("staging","staging"),("gpu_publication","gpu_publication"),("setup","setup"),("model_phase","model_phase")):
        values = {}
        for line in re.findall(r"WDS Vulkan NVMe " + label + r": ([^\r\n]+)", text):
            for key, value in re.findall(r"(\w+)=([\d.]+)", line):
                # Counts and durations sum across separate GGML contexts;
                # configuration fields are maxima, not totals.
                n = float(value) if "." in value else int(value)
                if key in ("verify_chunk_bytes","coalescing","enabled","batch_limit","batch_byte_limit","peak_submitted_spans","capacity_bytes","streaming_copy"):
                    values[key] = max(values.get(key,0),n)
                else:
                    values[key] = values.get(key,0)+n
        portable[target] = values
    portable["gpu_publication_details"]=[dict(re.findall(r"(\w+)=([^\s]+)",line))
        for line in re.findall(r"WDS Vulkan GPU ingress detail: ([^\r\n]+)",text)]
    staging=portable["staging"]
    if staging.get("enabled") and (staging.get("direct_gpu_io_bytes") or
            staging.get("staged_io_bytes",0)+portable["gpu_publication"].get("gpu_publication_bytes",0)!=portable["stream"].get("physical_io_bytes",0)):
        raise RuntimeError(f"Inconsistent Vulkan RAM staging counters; see {log}")
    if staging.get("streamed_copy_bytes",0)>staging.get("staged_io_bytes",0):
        raise RuntimeError(f"Inconsistent streaming copy counters; see {log}")
    sector_records = [{k:int(v) for k,v in re.findall(r"(\w+)=(\d+)",line)}
                      for line in re.findall(r"WDS Vulkan sector allocation: ([^\r\n]+)",text)]
    portable["sector_allocation"] = {
        **{k:sum(x.get(k,0) for x in sector_records)
           for k in ("planned","incompatible","planned_bytes","allocation_bytes","padding_bytes","buffers")},
        "records":sector_records,
        "rejections":[dict(re.findall(r"(\w+)=([^\s]+)",line))
                      for line in re.findall(r"WDS Vulkan sector rejected: ([^\r\n]+)",text)],
        "plans":[{k:int(v) for k,v in re.findall(r"(\w+)=(\d+)",line)}
                 for line in re.findall(r"WDS Vulkan sector plan: ([^\r\n]+)",text)],
    }
    if mode in ("vulkan-bar","vulkan-fast") and portable["candidate_bytes"] and not portable["sector_allocation"]["planned"]:
        print(f"{mode}: sector allocator did not admit weights; rejections={portable['sector_allocation']['rejections']}",flush=True)
    envelopes=portable["envelopes"]
    if envelopes.get("weight_bytes",0)>portable["unbuffered_bytes"]:
        raise RuntimeError(f"Envelope weight accounting exceeds actual unbuffered bytes; see {log}")
    if envelopes.get("io_bytes",0)<envelopes.get("weight_bytes",0):
        raise RuntimeError(f"Envelope IO accounting is inconsistent; see {log}")
    for route in ("unbuffered","buffered"):
        ms = portable["timing"].get(route+"_ms",0)
        if ms > 0:
            portable[route+"_mib_s"] = portable[route+"_bytes"] / 2**20 * 1000 / ms
    if portable["candidate_bytes"]:
        portable["unbuffered_candidate_fraction"] = portable["unbuffered_bytes"]/portable["candidate_bytes"]
        portable["completed_candidate_fraction"] = portable["completed_bytes"]/portable["candidate_bytes"]
    portable["all_candidate_bytes_unbuffered"] = bool(portable["candidate_bytes"]) and portable["unbuffered_bytes"]==portable["candidate_bytes"]
    if portable["read_ms"] > 0:
        portable["observed_read_mib_s"] = (portable["unbuffered_bytes"] + portable["buffered_bytes"]) / 2**20 * 1000 / portable["read_ms"]
    # Native model-phase timings avoid the health polling granularity.
    # Do not attribute this residual to any particular subsystem.
    portable["startup_breakdown"]={
        "ready_ms":ready*1000,
        "storage_ms":portable["read_ms"],
        "other_wall_ms":max(0,ready*1000-portable["read_ms"]),
        "tensor_phase_ms":portable["model_phase"].get("tensor_phase_ms"),
        "physical_bytes_per_request":portable["stream"].get("physical_io_bytes",0)/portable["queue"]["requests"] if portable["queue"]["requests"] else None,
    }
    return {"mode": mode, "ready_seconds": ready, "outputs": outputs, "gds_probes": probes, "vulkan_bar": vk, "portable_vulkan_storage": portable,
            "final_bytes": final_bytes, "staged_bytes": staged_bytes, "verified_bytes": verified_bytes,
            "directstorage_tensors": sum(int(x[0]) for x in matches),
            "directstorage_bytes": sum(int(x[1]) for x in matches),
            "directstorage_transfer_ms": sum(float(x[2]) for x in matches), "log": str(log)}

def compare_private(engine, model, folder, opt, optimized, mapped):
    # Same engine/model, same QD/chunk configuration. Restore the prior
    # private-sector allocation and 64-tensor/256 MiB drain boundaries.
    a=optimized["portable_vulkan_storage"]
    def settings(storage):
        return {(r.get("chunk_bytes"),r.get("configured_depth"),r.get("inflight_budget_bytes",64*2**20)) for r in storage["queue"]["records"] if r.get("requests",0)}
    cfg=settings(a)
    if len(cfg)!=1 or any(not k or not d or k%1024 or m%2**20 or not 64*2**20<=m<=256*2**20 for k,d,m in cfg):
        raise RuntimeError("Cannot establish one optimized queue configuration for private-sector A/B")
    chunk,depth,budget=next(iter(cfg))
    previous=run(engine,model,folder/"vulkan-private-sectors.log","vulkan-fast",opt.port,opt.timeout,opt.device,
                 overrides={"WDS_NVME_SECTOR_LAYOUT":"1","WDS_NVME_STREAM":"0",
                            "WDS_NVME_PACK_SECTORS":"0","WDS_NVME_BATCH_TENSORS":"64","WDS_NVME_BATCH_MIB":"256",
                            "WDS_NVME_CHUNK_KIB":str(chunk//1024),"WDS_NVME_QUEUE_DEPTH":str(depth),
                            "WDS_NVME_INFLIGHT_MIB":str(budget//2**20)})
    b=previous["portable_vulkan_storage"]
    identical_queue=settings(b)==cfg
    tokens=lambda r:[x["tokens"] for x in r["outputs"]]
    same=bool(a["candidate_bytes"]) and all(a[k]==b[k] for k in
        ("candidate_bytes","unbuffered_bytes","buffered_bytes","edge_bytes","fallback_bytes","completed_bytes"))
    ok=(same and identical_queue and a["fast_bytes"]==a["completed_bytes"]==a["candidate_bytes"]
        and b["fast_bytes"]==b["completed_bytes"] and
        a.get("unbuffered_candidate_fraction")==b.get("unbuffered_candidate_fraction")==1
        and a["stream"].get("enabled")==1 and b["stream"].get("enabled")==0
        and tokens(previous)==tokens(optimized)==tokens(mapped))
    return {"qualified_comparison":ok,"identical_storage_route_coverage":same,
            "identical_queue_settings":identical_queue,"chunk_bytes":chunk,"configured_depth":depth,"inflight_budget_bytes":budget,
            "private":previous,
            "optimized_ready_seconds":optimized["ready_seconds"],
            "private_ready_seconds":previous["ready_seconds"],
            "ready_ratio_private_over_optimized":previous["ready_seconds"]/optimized["ready_seconds"] if ok else None,
            "storage_ratio_private_over_optimized":b["read_ms"]/a["read_ms"] if ok and a["read_ms"]>0 else None,
            "private_requests":b["queue"]["requests"],"optimized_requests":a["queue"]["requests"],
            "private_batches":b["queue"]["batches"],"optimized_batches":a["queue"]["batches"],
            "note":"Same binary and weight route; cache state and other system activity uncontrolled. Ratios include both packing and batching changes."}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--port", default=18081, type=int)
    parser.add_argument("--timeout", default=180, type=int)
    parser.add_argument("--minimum-staged-mib", default=1, type=int,
                        help="Require at least this much staged transfer; increase for release qualification.")
    parser.add_argument("--gds-probe", action="store_true", help="Load actual CUDA model weights and query NVIDIA driver capabilities; never qualify native storage DMA.")
    parser.add_argument("--vulkan-bar", action="store_true", help="Verify native Vulkan model loading into mapped GPU memory.")
    parser.add_argument("--mapped-only", action="store_true", help="Run only ordinary mapped loading on the same Vulkan device, with experimental storage disabled.")
    parser.add_argument("--vulkan-gpu-publication", action="store_true", help="Require actual GPU publication via the backend transfer queue; use --vulkan-bar for byte qualification or --vulkan-fast for no-readback smoke testing.")
    parser.add_argument("--vulkan-fast", action="store_true", help="Compare experimental Vulkan loading WITHOUT full GPU readback against ordinary mapped loading; never mark byte-qualified.")
    parser.add_argument("--compare-fast", action="store_true", help="With --vulkan-bar, also benchmark fast mode without readback.")
    parser.add_argument("--compare-private-sectors",action="store_true",help="A/B optimized fast stream against prior private-sector batches; requires --vulkan-fast or --compare-fast.")
    parser.add_argument("--device", default="Vulkan0", help="Vulkan GPU device from --list-devices.")
    parser.add_argument("--minimum-vulkan-mib", type=int, default=1)
    parser.add_argument("--minimum-unbuffered-fraction", type=float, default=0.0,
                        help="Required fraction of actual candidate weight bytes read unbuffered (0..1; 1 requires every byte, excludes padding).")
    parser.add_argument("--allow-buffered-only", action="store_true", help="Qualify Vulkan loading even if unbuffered bytes are below threshold; never claim peer DMA.")
    parser.add_argument("--require-parallel-tensors", action="store_true", help="Require multiple actual tensor ranges simultaneously outstanding; not merely a multi-tensor batch.")
    parser.add_argument("--compare-single-tensor", action="store_true", help="Also run the same verified Vulkan storage path with batch size 1.")
    opt = parser.parse_args()
    if opt.vulkan_gpu_publication and (not (opt.vulkan_bar or opt.vulkan_fast) or opt.compare_fast or opt.compare_single_tensor or opt.compare_private_sectors):
        parser.error("--vulkan-gpu-publication requires --vulkan-bar or --vulkan-fast without additional comparison modes")
    if opt.compare_private_sectors and not (opt.vulkan_fast or (opt.vulkan_bar and opt.compare_fast)):
        parser.error("--compare-private-sectors requires a fast Vulkan run")
    if not 0 <= opt.minimum_unbuffered_fraction <= 1:
        parser.error("--minimum-unbuffered-fraction must be 0..1")
    if opt.minimum_unbuffered_fraction and not (opt.vulkan_bar or opt.vulkan_fast):
        parser.error("coverage threshold requires a Vulkan experiment")
    if (opt.require_parallel_tensors or opt.compare_single_tensor or opt.compare_fast) and not opt.vulkan_bar:
        parser.error("tensor comparison options require --vulkan-bar")
    if sum((opt.gds_probe,opt.vulkan_bar,opt.vulkan_fast,opt.mapped_only))>1:
        parser.error("select one experiment")
    engine, model = opt.engine.resolve(strict=True), opt.model.resolve(strict=True)
    folder = Path(tempfile.mkdtemp(prefix="wds-dstorage-"))
    if opt.minimum_staged_mib < 1:
        parser.error("--minimum-staged-mib must be positive")
    if opt.mapped_only:
        if not re.fullmatch(r"Vulkan\d+",opt.device):
            parser.error("require Vulkan device name")
        mapped=run(engine,model,folder/"vulkan-mapped.log","mapped",opt.port,opt.timeout,opt.device)
        report={"mapped":mapped,"native_p2p_qualified":False}
        (folder/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps(report,indent=2))
        print("Report:",folder/"report.json")
        return 0
    if opt.vulkan_bar or opt.vulkan_fast:
        help_run=subprocess.run([str(engine),"--help"],cwd=engine.parent,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace",timeout=30)
        if help_run.returncode or "wds-vulkan-bar-fast-v3" not in help_run.stdout:
            parser.error(f"Engine does not advertise the new Vulkan fast-v3 capability: {engine}. Rebuild/select the patched Release engine and matching DLLs.")
        if opt.minimum_unbuffered_fraction and "wds-vulkan-sector-v4" not in help_run.stdout:
            parser.error("Sector layout capability is missing; rebuild/select matching Release binaries.")
        if opt.compare_private_sectors and "wds-vulkan-stream-v5" not in help_run.stdout:
            parser.error("Stream-v5 engine missing; rebuild/select matching Release binaries.")
        print(f"Engine: {engine}",flush=True)
        for name in ("llama.dll","ggml-vulkan.dll","llama-common.dll"):
            dll=engine.parent/name
            if dll.exists():
                print(f"  {name}: {dll.stat().st_size:,} bytes",flush=True)
        if opt.minimum_vulkan_mib < 1 or not re.fullmatch(r"Vulkan\d+", opt.device):
            parser.error("require a positive byte threshold and Vulkan device name")
        mode="vulkan-fast" if opt.vulkan_fast else "vulkan-bar"
        experimental = run(engine, model, folder / (mode+".log"), mode, opt.port, opt.timeout, opt.device,
                           overrides={"WDS_NVME_GPU_PUBLICATION":"1" if opt.vulkan_gpu_publication else "0",
                                      "WDS_NVME_GPU_PUBLICATION_FAST":"1" if opt.vulkan_gpu_publication and opt.vulkan_fast else "0"})
        mapped = run(engine, model, folder / "vulkan-mapped.log", "mapped", opt.port, opt.timeout, opt.device)
        parity = [x["tokens"] for x in experimental["outputs"]] == [x["tokens"] for x in mapped["outputs"]]
        if opt.vulkan_fast:
            storage=experimental["portable_vulkan_storage"]
            observed=(storage["activation_count"]>0 and storage["fast_bytes"]==storage["completed_bytes"]
                      and storage["completed_bytes"]>=opt.minimum_vulkan_mib*2**20
                      and storage["verified_bytes"]==0 and mapped["portable_vulkan_storage"]["completed_bytes"]==0
                      and parity)
            if opt.vulkan_gpu_publication:
                publication=storage["gpu_publication"]
                observed=observed and publication.get("gpu_publication_bytes",0)>=opt.minimum_vulkan_mib*2**20 and publication.get("gpu_publication_submissions",0)>0 and storage["fallback_bytes"]==0 and storage["unbuffered_failures"]==0 and storage["buffered_failures"]==0
            coverage_met=storage.get("unbuffered_candidate_fraction",0)>=opt.minimum_unbuffered_fraction
            report={"fast_load_observed":observed,"vulkan_read_qualified":False,"native_p2p_qualified":False,
                    "unbuffered_coverage_met":coverage_met,"minimum_unbuffered_fraction":opt.minimum_unbuffered_fraction,
                    "greedy_token_parity":parity,"experimental":experimental,"mapped":mapped,
                    "ready_time_ratio_mapped_over_fast":mapped["ready_seconds"]/experimental["ready_seconds"] if observed else None,
                    "note":"No full byte readback; matching tokens are a smoke test, not byte qualification. Cache state uncontrolled."}
            if opt.compare_private_sectors:
                report["private_sector_comparison"]=compare_private(engine,model,folder,opt,experimental,mapped)
                observed=observed and report["private_sector_comparison"]["qualified_comparison"]
            (folder/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
            print(json.dumps(report,indent=2))
            print("Report:",folder/"report.json")
            return 0 if observed and coverage_met else 1
        vk = experimental["vulkan_bar"]
        qualified = (vk["accepted_bytes"] >= opt.minimum_vulkan_mib * 1024**2
                     and vk["verified_bytes"] == vk["accepted_bytes"] and vk["failures"] == 0
                     and mapped["vulkan_bar"]["accepted_bytes"] == 0
                     and experimental["directstorage_bytes"] == mapped["directstorage_bytes"] == 0 and parity)
        portable = experimental["portable_vulkan_storage"]
        if portable["record_count"]:
            baseline = mapped["portable_vulkan_storage"]
            complete = portable["completed_bytes"]
            coverage_ok = (complete >= opt.minimum_vulkan_mib * 1024**2
                           and portable["verified_bytes"] == complete
                           and baseline["completed_bytes"] == 0
                           and experimental["directstorage_bytes"] == mapped["directstorage_bytes"] == 0 and parity)
            unbuffered_ok = coverage_ok and portable["unbuffered_bytes"] >= opt.minimum_vulkan_mib * 1024**2
            qualified = coverage_ok and (unbuffered_ok or opt.allow_buffered_only)
        else:
            coverage_ok = qualified
            unbuffered_ok = qualified
        coverage_met=portable.get("unbuffered_candidate_fraction",0)>=opt.minimum_unbuffered_fraction
        qualified=qualified and coverage_met
        if opt.vulkan_gpu_publication:
            publication=portable.get("gpu_publication",{})
            qualified=qualified and publication.get("gpu_publication_bytes",0)>=opt.minimum_vulkan_mib*2**20 and publication.get("gpu_publication_submissions",0)>0
        queue_stats = portable["queue"]
        parallel = coverage_ok and queue_stats["peak_pending_tensors"] >= 2
        if opt.require_parallel_tensors:
            qualified = qualified and parallel
        serial = None
        comparison = None
        if opt.compare_single_tensor:
            serial = run(engine, model, folder / "vulkan-single-tensor.log", "vulkan-bar", opt.port, opt.timeout, opt.device, batch_tensors=1)
            serial_storage = serial["portable_vulkan_storage"]
            serial_ok = (serial_storage["completed_bytes"] > 0
                         and serial_storage["verified_bytes"] == serial_storage["completed_bytes"]
                         and serial_storage["queue"]["peak_batch_tensors"] == 1
                         and [x["tokens"] for x in serial["outputs"]] == [x["tokens"] for x in mapped["outputs"]])
            comparison = {"single_tensor_verified":serial_ok}
            same_routes = serial_storage["completed_bytes"]>0 and portable["completed_bytes"]>0 and all(serial_storage[k]==portable[k] for k in
                              ("candidate_bytes","unbuffered_bytes","buffered_bytes","edge_bytes","fallback_bytes"))
            comparison["identical_storage_route_coverage"] = same_routes
            if serial_ok and coverage_ok and portable["read_ms"] > 0:
                comparison["ready_time_ratio_serial_over_batched"] = serial["ready_seconds"] / experimental["ready_seconds"]
                if same_routes:
                    comparison["read_time_ratio_serial_over_batched"] = serial_storage["read_ms"] / portable["read_ms"]
                else:
                    comparison["read_time_comparison_note"] = "Coalescing or fallback changed route coverage; raw times are not an isolated scheduler comparison."
            qualified = qualified and serial_ok
        fast=None
        if opt.compare_fast:
            fast=run(engine,model,folder/"vulkan-fast.log","vulkan-fast",opt.port,opt.timeout,opt.device)
            fs=fast["portable_vulkan_storage"]
            fast["fast_load_observed"]=(fs["activation_count"]>0 and fs["completed_bytes"]>0
                and fs["fast_bytes"]==fs["completed_bytes"] and fs["verified_bytes"]==0
                and [x["tokens"] for x in fast["outputs"]]==[x["tokens"] for x in mapped["outputs"]])
        private_comparison=compare_private(engine,model,folder,opt,fast,mapped) if opt.compare_private_sectors else None
        report = {"vulkan_read_qualified": qualified, "vulkan_mapped_destination_qualified": coverage_ok,
                  "private_sector_comparison":private_comparison,
                  "fast_run":fast,
                  "unbuffered_coverage_met":coverage_met,"minimum_unbuffered_fraction":opt.minimum_unbuffered_fraction,
                  "parallel_tensor_reads_observed": parallel,
                  "single_tensor_comparison": comparison, "single_tensor_run": serial,
                  "vulkan_unbuffered_qualified": unbuffered_ok, "native_p2p_qualified": False,
                  "greedy_token_parity": parity, "experimental": experimental, "mapped": mapped,
                  "note": "Buffered and unbuffered reads are accounted separately; shared-memory GPU bytes are not discrete VRAM. Verified bytes and inference are not proof of physical SSD peer DMA."}
        (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        print("Report:", folder / "report.json")
        return 0 if qualified and (private_comparison is None or private_comparison["qualified_comparison"]) else 1
    if opt.gds_probe:
        # Only launch the ordinary mapped loader. The native hook asks the
        # CUDA driver about existing weight buffers; no DirectStorage transfer.
        probe = run(engine, model, folder / "gds-probe.log", "gds-probe", opt.port, opt.timeout)
        mapped = run(engine, model, folder / "mapped.log", "mapped", opt.port, opt.timeout)
        parity = [x["tokens"] for x in probe["outputs"]] == [x["tokens"] for x in mapped["outputs"]]
        records = probe["gds_probes"]
        observed = bool(records) and all(
            {"cuda", "context", "driver", "rdma", "vmm_rdma", "pointer_rdma", "confirmed_nvme", "provider", "native_peer_bytes"} <= set(p)
            and p["cuda"] == p["context"] and p["driver"] > 0
            and p["provider"] == "absent" and p["native_peer_bytes"] == 0 for p in records)
        ok = observed and parity and not mapped["gds_probes"] and not probe["directstorage_bytes"] and not mapped["directstorage_bytes"]
        report = {"probe_completed": ok, "native_peer_dma_qualified": False,
                  "greedy_token_parity": parity, "probe": probe, "mapped": mapped,
                  "note": "A completed probe is not a native DMA transfer. Windows storage-provider mapping is still unavailable."}
        (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        print("Report:", folder / "report.json")
        return 0 if ok else 1
    # First run has no intentional prewarming by another test.
    staged = run(engine, model, folder / "staged.log", "staged", opt.port, opt.timeout)
    mapped = run(engine, model, folder / "mapped.log", "mapped", opt.port, opt.timeout)
    tokens = lambda result: [x["tokens"] for x in result["outputs"]]
    parity = tokens(staged) == tokens(mapped)
    qualified = (staged["staged_bytes"] >= opt.minimum_staged_mib * 1024**2 and
                 staged["verified_bytes"] == staged["staged_bytes"] and
                 staged["final_bytes"] == 0 and mapped["directstorage_bytes"] == 0 and parity)
    report = {"qualified": qualified, "greedy_token_parity": parity,
              "minimum_staged_mib": opt.minimum_staged_mib, "staged": staged, "mapped": mapped,
              "note": "Observed cache state, not a controlled cold-cache benchmark or exhaustive numerical proof."}
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("Report:", folder / "report.json")
    return 0 if qualified else 1

if __name__ == "__main__":
    raise SystemExit(main())
