#!/usr/bin/env python3
"""Local, parity-gated Roots storage + residency calibration (no shell)."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import bisect
import time

ROOT = Path(__file__).resolve().parents[1]
PROMPT = "Write a short C++ hello world."
# Single source of truth for CLI candidates and their native switches.
# Values are (chunk MiB, parallel, pipeline, persistent workers).
STRIPED_ROUTES = {
    "striped-serial": (8, False, False, False),
    "striped-128": (128, True, False, False),
    "striped-256": (256, True, False, False),
    "striped-pipe-64": (64, True, True, False),
    "striped-pipe-128": (128, True, True, False),
    "striped-pipe-workers-64": (64, True, True, True),
    "striped-pipe-q4": (64, True, True, True),
    "striped-pipe-q8": (64, True, True, True),
}
QUEUE_ROUTES = {"striped-pipe-q4": (4, 4096), "striped-pipe-q8": (8, 8192)}
ROUTES = ("stock", "resident", *STRIPED_ROUTES)

def identity(path, digest=False):
    p = Path(path).resolve(strict=True)
    if not p.is_file():
        raise ValueError("Expected regular file")
    s = p.stat()
    result = dict(path=str(p), bytes=s.st_size, mtime_ns=s.st_mtime_ns)
    if digest:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1024*1024), b""):
                h.update(chunk)
        result["sha256"] = h.hexdigest()
    return result

def map_identity(path):
    m = identity(path, True)
    p = Path(m["path"])
    if p.stat().st_size > 128*1024*1024:
        raise ValueError("RootsMap too large")
    with p.open(encoding="utf-8") as f:
        header = f.readline().split()
        if len(header)!=5 or header[0]!="ROOTS_STRIPE_1" or not 1<=int(header[3])<=16:
            raise ValueError("Invalid RootsMap header")
        shards = []
        for _ in range(int(header[3])):
            # Native std::quoted escapes quote and backslash.
            line=f.readline().strip()
            if not re.fullmatch(r'"(?:[^"\\]|\\["\\])*"',line):
                raise ValueError("Invalid shard path")
            shard=re.sub(r'\\(["\\])',r'\1',line[1:-1])
            if not Path(shard).is_absolute():
                raise ValueError("Expected absolute shard path")
            shards.append(identity(shard))
    m["shards"]=shards
    m["logical_bytes"]=int(header[1])
    return m

def find_maps(roots, limit=256):
    """Bounded inventory: model directories only, no drive-wide search."""
    seen=set(); maps=[]
    for root in roots:
        root=Path(root)
        if not root.is_dir():
            continue
        root=root.resolve()
        for folder, dirs, names in os.walk(root,followlinks=False):
            folder=Path(folder)
            key=os.path.normcase(str(folder))
            if key in seen:
                dirs[:]=[]
                continue
            if len(seen)>=limit:
                return sorted(set(maps))
            seen.add(key)
            dirs[:]=sorted(n for n in dirs if len(folder.relative_to(root).parts)<3
                           and not (folder/n).is_symlink()
                           and not getattr(folder/n,"is_junction",lambda:False)())
            for name in sorted(names):
                candidate=folder/name
                if candidate.suffix.lower()==".rootsmap" and candidate.is_file() and not candidate.is_symlink():
                    maps.append(candidate.resolve())
                    if len(maps)>=1024:
                        return sorted(set(maps))
    return sorted(set(maps))

def matching_map(model, candidate, diagnostic=None):
    """Validate complete map geometry, then compare deterministic samples.
    This is a discovery check, not a full cryptographic model comparison.
    """
    def fail(reason):
        if diagnostic is not None:diagnostic.append(reason)
        return False
    model=Path(model)
    candidate=Path(candidate)
    size=model.stat().st_size
    if candidate.stat().st_size>128*1024*1024:
        return fail("manifest exceeds size limit")
    with candidate.open(encoding="utf-8") as f:
        header=f.readline().split()
        if len(header)!=5 or header[0]!="ROOTS_STRIPE_1":
            return fail("invalid or unsupported RootsMap header")
        logical,stripe,lanes,count=map(int,header[1:])
        if logical!=size:return fail(f"model size changed: map={logical} bytes, source={size} bytes")
        if not 0<stripe<=64*1024*1024 or not 1<=lanes<=16 or not 1<=count<=1000000:
            return fail("invalid stripe geometry")
        if count!=(size+stripe-1)//stripe:
            return fail("stripe count does not cover source")
        paths=[]
        for _ in range(lanes):
            line=f.readline().strip()
            if not re.fullmatch(r'"(?:[^"\\]|\\["\\])*"',line):
                return False
            path=Path(re.sub(r'\\(["\\])',r'\1',line[1:-1]))
            if not path.is_absolute():return fail(f"nonabsolute shard path: {path}")
            if not path.is_file():return fail(f"missing or inaccessible shard: {path}")
            paths.append(path)
        if len(set(paths))!=lanes:
            return fail("duplicate shard paths")
        sample_size=min(size,65536)
        offsets=sorted({(size-sample_size)*i//8 for i in range(9)})
        wanted={j for off in offsets for j in range(off//stripe,(off+sample_size-1)//stripe+1)}
        selected={}
        totals=[0]*lanes
        at=0
        for j in range(count):
            vals=f.readline().split()
            if len(vals)!=4:
                return fail(f"invalid stripe record {j}")
            logical_off,physical,n,lane=map(int,vals)
            if not 0<=lane<lanes or logical_off!=at or physical!=totals[lane] or n!=min(stripe,size-at) or n<=0:
                return fail(f"stripe geometry mismatch at record {j}")
            if j in wanted:
                selected[j]=(physical,n,lane)
            totals[lane]+=n
            at+=n
        if at!=size or f.read(1):return fail("manifest coverage or trailing data mismatch")
        for path,n in zip(paths,totals):
            if path.stat().st_size!=n:return fail(f"shard length mismatch: {path}; expected {n}, got {path.stat().st_size}")
    from contextlib import ExitStack
    with ExitStack() as stack:
        original=stack.enter_context(model.open("rb"))
        shards=[stack.enter_context(path.open("rb")) for path in paths]
        for off in offsets:
            original.seek(off); expected=original.read(sample_size)
            pos=off; parts=[]; left=sample_size
            while left:
                physical,n,lane=selected[pos//stripe]
                rel=pos%stripe
                take=min(left,n-rel)
                shards[lane].seek(physical+rel)
                data=shards[lane].read(take)
                if len(data)!=take:
                    return fail(f"short read from shard {paths[lane]} at {physical+rel}")
                parts.append(data);pos+=take;left-=take
            if b"".join(parts)!=expected:
                return fail(f"source/shard content mismatch at logical byte {off}; rebuild from original GGUF")
    return True

def map_problem(model,candidate):
    reasons=[]
    try:
        if matching_map(model,candidate,reasons):return None
        return reasons[0] if reasons else "invalid manifest or shard path"
    except (OSError,ValueError,UnicodeError) as ex:return str(ex)

def discover_map(model, roots, explicit=None, inventory=None):
    model=Path(model).resolve(strict=True)
    if explicit:
        candidate=Path(explicit).resolve(strict=True)
        problem=map_problem(model,candidate)
        if problem:raise ValueError(f"RootsMap {candidate}: {problem}. Use roots rootsmap MODEL --repair --map PATH.")
        return candidate
    adjacent=model.with_suffix(".rootsmap")
    if adjacent.is_file() and matching_map(model,adjacent):
        return adjacent
    matches=[]
    for candidate in inventory if inventory is not None else find_maps([model.parent,*roots]):
        try:
            if matching_map(model,candidate):
                matches.append(candidate)
        except (OSError,ValueError,UnicodeError):
            continue
    if len(matches)>1:
        # Exact byte samples can match multiple cache layouts. Do not
        # silently choose a different generation; require explicit map.
        raise ValueError("Multiple matching RootsMaps: "+", ".join(str(x) for x in matches[:8])+"; specify --map")
    return matches[0] if matches else None

def plan_cache_channels(size, candidates):
    """Choose at most three distinct available local volume roots.
    Equal weights are a starting point; explicit weighted paths can override.
    Capacity is checked again by the native writer before publication.
    """
    available=[]
    seen=set()
    for directory,weight in candidates:
        directory=Path(directory).resolve()
        weight=int(weight)
        if not 1<=weight<=1000000:
            raise ValueError("Cache weight outside 1..1000000")
        if os.name=="nt":
            volume=directory.anchor.casefold()
            if not re.fullmatch(r"[a-z]:\\",volume):
                raise ValueError("Only local drive-letter cache directories are allowed")
        else:
            volume=str(directory)
        if volume in seen:
            continue
        parent=directory
        while not parent.exists() and parent!=parent.parent:
            parent=parent.parent
        if not parent.is_dir():
            continue
        try:
            free=shutil.disk_usage(parent).free
        except OSError:
            continue
        seen.add(volume)
        available.append((directory,weight,free))
    # Try all selected disks first; remove the least-capacious disk only
    # if the planned weighted allocation cannot safely fit.
    stripe=64*1024**2
    margin=256*1024**2
    while available:
        used=[0]*len(available)
        for off in range(0,size,stripe):
            n=min(stripe,size-off)
            best=0
            for i in range(1,len(available)):
                if (used[i]+n)*available[best][1] < (used[best]+n)*available[i][1]:
                    best=i
            used[best]+=n
        bad=[i for i,(_,_,free) in enumerate(available) if used[i]+margin>free]
        if not bad:
            return [(directory,weight) for directory,weight,_ in available]
        available.pop(min(bad,key=lambda i:available[i][2]))
    raise ValueError("Insufficient disk space for a new RootsMap plus safety margin")

def prepare_map(engine,model,manifest,channels=None):
    model=Path(model).resolve(strict=True);manifest=Path(manifest).resolve()
    if manifest.exists() or not manifest.parent.is_dir():
        raise ValueError("Map already exists or manifest parent is missing")
    if model.suffix.lower()!=".gguf" or re.search(r"-\d{5}-of-\d{5}\.gguf$",model.name,re.I):
        raise ValueError("First-run preparation requires a single-file GGUF")
    if channels is None:
        channels=[(Path(f"{letter}:/roots-cache"),1) for letter in ("C","R","U") if Path(f"{letter}:/").is_dir()]
        if not channels:channels=[(model.parent/"roots-cache",1)]
    planned=plan_cache_channels(model.stat().st_size,channels)
    for directory,_ in planned:
        directory.mkdir(parents=True,exist_ok=True)
    args=[str(Path(engine).resolve(strict=True)),"prepare-map",str(model),str(manifest)]
    for directory,weight in planned:
        args += [str(directory),str(weight)]
    print(f"single_map_preparing=yes lanes={len(planned)} logical_bytes={model.stat().st_size}",flush=True)
    start=time.perf_counter()
    subprocess.run(args,check=True)
    if not matching_map(model,manifest):
        raise ValueError("New RootsMap failed geometry/sample verification")
    print(f"single_map_prepared=yes path={manifest} seconds={time.perf_counter()-start:.3f}",flush=True)
    return manifest

def hardware():
    exe=shutil.which("nvidia-smi")
    gpu=None
    if exe:
        try:
            gpu=subprocess.check_output([exe,"--query-gpu=uuid,name,driver_version,memory.total","--format=csv,noheader"],text=True,timeout=15).strip()
        except (OSError,subprocess.SubprocessError):
            pass
    if not gpu:
        raise ValueError("Cannot identify CUDA hardware with nvidia-smi")
    return dict(machine=platform.node(), os=platform.platform(), gpu=gpu,
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                cuda_device_order=os.environ.get("CUDA_DEVICE_ORDER"))

def config(a):
    if not (1<=a.layers_a<=256 and 1<=a.layers_b<=256 and 1<=a.budget_mib<=16384
            and 1<=a.tokens<=1024 and 256<=a.context<=32768 and 1<=a.threads<=128
            and 1<=a.threads_batch<=128):
        raise ValueError("Invalid execution bounds")
    return dict(engine=identity(a.engine,True), model_a=identity(a.model_a),
                model_b=identity(a.model_b), map_b=map_identity(a.map_b) if a.map_b else None,
                hardware=hardware(), device="CUDA0", architecture=a.architecture,
                layers_a=a.layers_a,layers_b=a.layers_b,budget_mib=a.budget_mib,
                tokens=a.tokens,context=a.context,threads=a.threads,
                threads_batch=a.threads_batch,prompt=a.prompt)

def command(c,route):
    if route not in ROUTES:
        raise ValueError("Unknown route")
    args=[c["engine"]["path"],"interleave","--model",c["model_a"]["path"],
          "--model-b",c["model_b"]["path"],"--device",c["device"],
          "--gpu-layers",str(c["layers_a"]),"--gpu-layers-b",str(c["layers_b"]),
          "--context",str(c["context"]),"--tokens",str(c["tokens"]),
          "--slice","4","--repeat","1","--threads",str(c["threads"]),
          "--threads-batch",str(c["threads_batch"]),"--quiet","1","--prompt",c["prompt"]]
    if route!="stock":
        args+=["--page-b","weights","--page-auto-b","1","--page-resident-only-b","1",
               "--page-resident-lean-b","1","--page-budget-b-mib",str(c["budget_mib"])]
        if c["architecture"]=="qwen2":
            args+=["--page-qwen2-b","1"]
    if route.startswith("striped-"):
        if not c["map_b"]:
            raise ValueError("Striped route needs a matching map")
        chunk, parallel, pipeline, workers = STRIPED_ROUTES[route]
        args+=["--map-b",c["map_b"]["path"],"--map-parallel",str(int(parallel)),
               "--map-read-mib",str(chunk)]
        if pipeline:
            args+=["--map-pipeline","1"]
        if workers:
            args+=["--map-workers","1"]
        if route in QUEUE_ROUTES:
            depth,io_chunk=QUEUE_ROUTES[route]
            args+=["--map-queue-depth",str(depth),"--map-io-chunk-kib",str(io_chunk)]
    return args

def fields(line):
    return dict(re.findall(r"([a-zA-Z0-9_]+)=([^\s]+)",line))

def evaluate(lines,route,code):
    b=None;session=None;parity=False;resident=False
    for line in lines:
        f=fields(line)
        if line.startswith("live_session ") and f.get("model")=="b":
            session=f
        elif line.startswith("live_generation ") and f.get("mode")=="interleaved" and f.get("model")=="b":
            b=f
        elif line.startswith("live_interleave round=1 "):
            parity=f.get("token_parity")=="yes" and f.get("validated")=="yes" and f.get("model_reloads")=="0" and f.get("context_recreates")=="0"
        elif line.startswith("live_page_resident_profile ") and f.get("model")=="b":
            resident=f.get("validated")=="yes" and f.get("resident_only")=="yes" and f.get("evictions")=="0" and int(f.get("lean_windows","0"))>0
    if code or not parity or not b or not session or (route!="stock" and not resident):
        raise ValueError("Parity, resident invariant or execution failed")
    if route.startswith("striped-"):
        if session.get("source")!="rootsmap" or int(session.get("weight_read_bytes","0"))<=0 or b.get("rootsmap_reload_bytes")!="0":
            raise ValueError("Striped source not actually exercised")
        if route!="striped-serial" and int(session.get("parallel_reads","0"))<=0:
            raise ValueError("No cross-shard parallel read")
    if route.startswith("striped-pipe-"):
        if int(session.get("read_ahead_bytes","0"))<=0 or not 0<int(session.get("staging_peak_bytes","0"))<=256*1024*1024:
            raise ValueError("Pipelined read-ahead not exercised or cap exceeded")
    if route in QUEUE_ROUTES and int(session.get("queue_requests","0"))<=0:
        raise ValueError("Completion queue not exercised")
    if route in STRIPED_ROUTES and STRIPED_ROUTES[route][3]:
        if int(session.get("disk_workers","0"))<2 or int(session.get("disk_worker_jobs","0"))<=0 or int(session.get("pipeline_worker_jobs","0"))<=0:
            raise ValueError("Persistent workers not exercised")
    if not b.get("tokens"):
        raise ValueError("Missing token sequence")
    result={k:float(v) for k,v in {
        "load_ms":session["load_ms"],"context_ms":session["context_ms"],
        "prefill_ms":b["prefill_ms"],"decode_ms":b["decode_active_ms"],
        "tps":b["active_generated_tps"]}.items()}
    if any(not math.isfinite(x) or x<=0 for x in result.values()):
        raise ValueError("Invalid timing")
    result.update(route=route, startup_ms=result["load_ms"]+result["context_ms"]+result["prefill_ms"],
                  parallel_reads=int(session.get("parallel_reads","0")),
                  raw_read_bytes=int(session.get("raw_read_bytes","0")),
                  read_ahead_bytes=int(session.get("read_ahead_bytes","0")),
                  queue_requests=int(session.get("queue_requests","0")),
                  queue_fallback_bytes=int(session.get("queue_fallback_bytes","0")),
                  queue_peak_pending=int(session.get("queue_peak_pending","0")),
                  disk_workers=int(session.get("disk_workers","0")),
                  disk_worker_jobs=int(session.get("disk_worker_jobs","0")),
                  pipeline_worker_jobs=int(session.get("pipeline_worker_jobs","0")),
                  staging_peak_bytes=int(session.get("staging_peak_bytes","0")),
                  read_publish_overlap_ms=float(session.get("read_publish_overlap_ms","0")),
                  token_digest=hashlib.sha256(b["tokens"].encode()).hexdigest())
    result["total_ms"]=result["startup_ms"]+result["decode_ms"]
    return result

def attempt(c,route,logdir):
    for n in (1,2):
        with (logdir/f"{route}-attempt{n}.log").open("w",encoding="utf-8") as log:
            try:
                p=subprocess.run(command(c,route),stdout=log,stderr=subprocess.STDOUT,
                                 env=dict(os.environ,GGML_OP_OFFLOAD_MIN_BATCH="1"),timeout=600)
            except subprocess.TimeoutExpired:
                print(f"optimizer_candidate={route} qualified=no attempt={n} reason=timeout",flush=True)
                continue
        try:
            row=evaluate((logdir/f"{route}-attempt{n}.log").read_text(encoding="utf-8",errors="replace").splitlines(),route,p.returncode)
            row["attempts"]=n
            print(f"optimizer_candidate={route} qualified=yes attempts={n} tps={row['tps']:.4f} startup_ms={row['startup_ms']:.3f}",flush=True)
            return row
        except (ValueError,KeyError) as e:
            print(f"optimizer_candidate={route} qualified=no attempt={n} reason={e}",flush=True)
    return None

def choose(rows,goal,threshold):
    # Stock can win decode-only workloads; a resident route must win
    # among resident candidates when the requested goal is reclaimable VRAM.
    eligible=[r for r in rows if goal!="resident" or r["route"]!="stock"]
    if not eligible:
        raise ValueError("No qualifying route for objective")
    key={"startup":"startup_ms","decode":"decode_ms","total":"total_ms","resident":"total_ms"}[goal]
    best=eligible[0]
    for r in eligible[1:]:
        if r[key]<best[key]*(1-threshold/100):
            best=r
    return best

def tune(a):
    c=config(a)
    routes=["stock","resident"]
    if c["map_b"]:
        routes+=list(a.striped_routes or ROUTES[2:])
    logdir=Path(tempfile.mkdtemp(prefix="roots-optimize-",dir=a.logs))
    rows=[];failed=[]
    for route in routes:
        try:
            row=attempt(c,route,logdir)
        except subprocess.TimeoutExpired:
            row=None
        if row and (not rows or row["token_digest"]==rows[0]["token_digest"]):
            rows.append(row)
        else:
            failed.append(route)
        if route=="stock" and not rows:
            raise ValueError("Stock reference failed; no optimization profile")
    if a.require_map and not any(r["route"].startswith("striped-") for r in rows):
        raise ValueError("No integrated striped route qualified")
    if a.require_pipeline and not any(r["route"].startswith("striped-pipe-") for r in rows):
        raise ValueError("No pipelined striped route qualified")
    best=choose(rows,a.goal,a.minimum_win_pct)
    # Check file identity again before publishing. Model files must be
    # immutable during calibration; metadata is not a full content hash.
    if config(a)!=c:
        raise ValueError("Hardware or source identity changed during tuning")
    profile=dict(version=1,config=c,goal=a.goal,selected=best["route"],
                 candidates=rows,failed=failed,measurement="single-round process startup; OS cache state uncontrolled")
    out=Path(a.output).resolve()
    if out.exists():
        raise ValueError("Profile exists; choose a new output path")
    with out.open("x",encoding="utf-8") as f:
        json.dump(profile,f,indent=2);f.write("\n")
    print(f"optimizer_validated=yes selected={best['route']} candidates={len(rows)} failed={len(failed)}",flush=True)
    return 0

def replay(a):
    p=json.loads(Path(a.profile).read_text(encoding="utf-8"))
    if p.get("version")!=1:
        raise ValueError("Unknown profile schema")
    c=p["config"]
    for k in ("engine","model_a","model_b"):
        if identity(c[k]["path"],k=="engine")!=c[k]:
            raise ValueError("Stale profile file identity")
    if c["map_b"] and map_identity(c["map_b"]["path"])!=c["map_b"]:
        raise ValueError("Stale striped map identity")
    if hardware()!=c["hardware"]:
        raise ValueError("Stale hardware profile")
    if p["selected"] not in [r["route"] for r in p["candidates"]]:
        raise ValueError("Missing selected candidate")
    # This is a qualification replay, not a persistent inference service.
    args=command(c,p["selected"])
    if a.print_command:
        print(json.dumps(args))
        return 0
    return subprocess.run(args,env=dict(os.environ,GGML_OP_OFFLOAD_MIN_BATCH="1")).returncode

# Single-model calibration. It uses ordinary stock GPU placement for
# both original and striped sources, not interleaved paging. The selected
# model stays resident for every request in that process.
def single_command(c,route,prompt=None,tokens=None,repeat=1):
    if route!="stock" and route not in STRIPED_ROUTES:
        raise ValueError("Unknown single-model route")
    args=[c["engine"]["path"],"run","--device",c["device"],
          "--gpu-layers",str(c["layers"]),"--context",str(c["context"]),
          "--threads",str(c["threads"]),"--threads-batch",str(c["threads_batch"]),
          "--tokens",str(c["tokens"] if tokens is None else tokens),"--repeat",str(repeat),
          "--quiet","1","--prompt",c["prompt"] if prompt is None else prompt]
    if route=="stock":
        return args+["--model",c["model"]["path"]]
    if not c["map"]:
        raise ValueError("Mapped route requires verified map")
    chunk,parallel,pipeline,workers=STRIPED_ROUTES[route]
    args+=["--map",c["map"]["path"],"--map-read-mib",str(chunk),"--map-parallel",str(int(parallel))]
    if pipeline:args+=["--map-pipeline","1"]
    if workers:args+=["--map-workers","1"]
    if route in QUEUE_ROUTES:
        depth,io_chunk=QUEUE_ROUTES[route]
        args+=["--map-queue-depth",str(depth),"--map-io-chunk-kib",str(io_chunk)]
    return args

def single_result(lines,route,code):
    source="stock" if route=="stock" else "rootsmap"
    load=None;req=None;passed=False
    for line in lines:
        if line.startswith("source="+source+" "):
            f=fields(line)
            if "model_load_ms" in f:load=f
            if f.get("request")=="1":req=f
        elif line=="resident_requests_validated=yes":passed=True
    if code or not passed or not load or not req or not req.get("tokens"):
        raise ValueError("Single model inference failed")
    row=dict(route=route,load_ms=float(load["model_load_ms"]),context_ms=float(load["context_ms"]),
        first_token_ms=float(req["first_token_ms"]),decode_ms=float(req["decode_ms"]),
        tps=float(req["decode_tps"]),generated=int(req["generated"]),
        token_digest=hashlib.sha256(req["tokens"].encode()).hexdigest(),
        source_read_GBps=float(load.get("source_read_GBps","0")),
        raw_read_bytes=int(load.get("raw_read_bytes","0")),
        source_read_bytes=int(load.get("source_read_bytes","0")),
        queue_requests=int(load.get("queue_requests","0")))
    if any(not math.isfinite(row[k]) or row[k]<=0 for k in ("load_ms","context_ms","first_token_ms","decode_ms","tps")) or row["generated"]<2:
        raise ValueError("Invalid single-model timing or too few tokens")
    if route!="stock":
        chunk,parallel,pipeline,workers=STRIPED_ROUTES[route]
        if req.get("rootsmap_reload_bytes")!="0" or row["source_read_bytes"]<=0 or row["source_read_GBps"]<=0:
            raise ValueError("Mapped source not exercised")
        if parallel and int(load.get("parallel_reads","0"))<=0:
            raise ValueError("Parallel reads not exercised")
        if pipeline and (int(load.get("read_ahead_bytes","0"))<=0 or not 0<int(load.get("staging_peak_bytes","0"))<=256*1024*1024):
            raise ValueError("Pipeline not exercised")
        if workers and (int(load.get("disk_worker_jobs","0"))<=0 or int(load.get("pipeline_worker_jobs","0"))<=0):
            raise ValueError("Persistent workers not exercised")
        if route in QUEUE_ROUTES and row["queue_requests"]<=0:
            raise ValueError("Queue not exercised")
    row["startup_ms"]=row["load_ms"]+row["context_ms"]+row["first_token_ms"]
    row["total_ms"]=row["startup_ms"]+row["decode_ms"]
    return row

def single_native_diagnostic(lines, code):
    """Report bounded loader diagnostics, never prompt or generated text."""
    if not code:
        return "exit_code=0"
    for line in reversed(lines):
        if not line.startswith("roots-llama: "):
            continue
        message=line[len("roots-llama: "):].strip()
        match=re.fullmatch(r"(stock user loader requested absent tensor|tensor type/size mismatch|tensor shape mismatch): ([A-Za-z0-9_.-]{1,160})",message)
        if match:
            kind={"stock user loader requested absent tensor":"absent_tensor",
                  "tensor type/size mismatch":"tensor_type_size",
                  "tensor shape mismatch":"tensor_shape"}[match[1]]
            return f"exit_code={code} native_error={kind} tensor={match[2]}"
        if re.fullmatch(r"RootsMap queued read failed: [0-9]+",message):
            return f"exit_code={code} native_error=queued_read io_code={message.rsplit(' ',1)[-1]}"
        known={"stock llama callback model load failed":"callback_model_load",
               "RootsMap is not a readable GGUF":"gguf_metadata",
               "split GGUF is not supported by this adapter":"split_gguf",
               "unsupported tensor destination":"tensor_destination",
               "RootsMap shard length mismatch":"shard_length",
               "RootsMap opened shard length mismatch":"opened_shard_length",
               "context initialization failed":"context_init",
               "model loading failed":"model_load",
               "prompt decode failed":"prompt_decode",
               "generation decode failed":"generation_decode"}
        return f"exit_code={code} native_error={known.get(message,'unclassified')}"
    return f"exit_code={code} native_error=no_marker"

def single_attempt(c,route,logdir):
    for n in (1,2):
        path=logdir/f"{route}-attempt{n}.log"
        with path.open("w",encoding="utf-8") as log:
            try:
                proc=subprocess.run(single_command(c,route),stdout=log,stderr=subprocess.STDOUT,
                    env=dict(os.environ,GGML_OP_OFFLOAD_MIN_BATCH="1"),timeout=600)
            except subprocess.TimeoutExpired:
                print(f"single_candidate={route} qualified=no attempt={n} reason=timeout",flush=True)
                continue
        try:
            lines=path.read_text(encoding="utf-8",errors="replace").splitlines()
            row=single_result(lines,route,proc.returncode)
            row["attempts"]=n
            print(f"single_candidate={route} qualified=yes attempts={n} tps={row['tps']:.3f} startup_ms={row['startup_ms']:.3f} source_read_GBps={row['source_read_GBps']:.3f} raw_read_bytes={row['raw_read_bytes']}",flush=True)
            return row
        except (ValueError,KeyError) as e:
            diagnostic=single_native_diagnostic(lines,proc.returncode)
            print(f"single_candidate={route} qualified=no attempt={n} reason={e} {diagnostic} local_log={path.parent.name}/{path.name}",flush=True)
    return None

def check_single_profile(profile):
    if profile.get("version")!=2 or profile.get("kind")!="single-model":
        raise ValueError("Expected single-model profile")
    c=profile["config"]
    if identity(c["engine"]["path"],True)!=c["engine"] or identity(c["model"]["path"])!=c["model"]:
        raise ValueError("Stale engine or model identity")
    if c["map"] and map_identity(c["map"]["path"])!=c["map"]:
        raise ValueError("Stale RootsMap or shard identity")
    if hardware()!=c["hardware"]:
        raise ValueError("Stale hardware profile")
    if profile["selected"] not in [r["route"] for r in profile["candidates"]]:
        raise ValueError("Unqualified profile route")
    return c

def optimize_single(a):
    if not (1<=a.layers<=256 and 2<=a.tokens<=1024 and 256<=a.context<=32768
            and 1<=a.threads<=128 and 1<=a.threads_batch<=128 and 0<=a.minimum_win_pct<100):
        raise ValueError("Invalid optimization bounds")
    out=Path(a.output).resolve()
    if out.is_file():
        profile=json.loads(out.read_text(encoding="utf-8"))
        c=check_single_profile(profile)
        if (c["engine"]!=identity(a.engine,True) or c["model"]!=identity(a.model)
            or c["layers"]!=a.layers or c["context"]!=a.context or c["tokens"]!=a.tokens
            or c["threads"]!=a.threads or c["threads_batch"]!=a.threads_batch or c["prompt"]!=a.prompt
            or profile["goal"]!=a.goal or profile["minimum_win_pct"]!=a.minimum_win_pct
            or profile["requested_routes"]!=list(a.routes) or (a.require_map and not c["map"])
            or (a.map and (not c["map"] or Path(a.map).resolve()!=Path(c["map"]["path"])))):
            raise ValueError("Existing profile has different settings; choose a new output")
        print(f"single_optimizer_reused=yes selected={profile['selected']}",flush=True)
        return 0
    roots=a.search_root or [Path("R:/models"),Path("U:/models"),Path("C:/models")]
    requested=Path(a.map).resolve() if a.map else None
    chosen=discover_map(a.model,roots,requested if requested and requested.exists() else None)
    if requested and not requested.exists() and chosen is not None:
        raise ValueError("A matching map already exists; use it rather than duplicate the cache")
    if chosen is None and not a.no_build_map:
        chosen=prepare_map(a.engine,a.model,requested or Path(a.model).resolve().with_suffix(".rootsmap"),a.cache_channel)
    if chosen:
        print(f"single_map_discovered=yes path={chosen}",flush=True)
    elif a.require_map:
        raise ValueError("No matching RootsMap found")
    else:
        print("single_map_discovered=no; qualifying original GGUF only",flush=True)
    c=dict(engine=identity(a.engine,True),model=identity(a.model),
           map=map_identity(chosen) if chosen else None,hardware=hardware(),device="CUDA0",
           layers=a.layers,context=a.context,tokens=a.tokens,threads=a.threads,
           threads_batch=a.threads_batch,prompt=a.prompt)
    routes=["stock",*(a.routes if chosen else [])]
    logdir=Path(tempfile.mkdtemp(prefix="roots-single-",dir=a.logs))
    rows=[];failed=[]
    for route in routes:
        row=single_attempt(c,route,logdir)
        if row and (not rows or row["token_digest"]==rows[0]["token_digest"]):
            rows.append(row)
        else:
            failed.append(route)
        if route=="stock" and not rows:
            raise ValueError("Stock reference failed")
    if a.require_map and not any(r["route"]!="stock" for r in rows):
        raise ValueError("No mapped route passed parity")
    key={"startup":"startup_ms","decode":"decode_ms","total":"total_ms"}[a.goal]
    best=rows[0]
    for row in rows[1:]:
        if row[key]<best[key]*(1-a.minimum_win_pct/100):
            best=row
    profile=dict(version=2,kind="single-model",config=c,goal=a.goal,selected=best["route"],
        minimum_win_pct=a.minimum_win_pct,requested_routes=list(a.routes),
        candidates=rows,failed=failed,measurement="one inference round per candidate; uncontrolled OS cache; read rate is reader call throughput")
    check_single_profile(profile)
    with out.open("x",encoding="utf-8") as f:
        json.dump(profile,f,indent=2);f.write("\n")
    print(f"single_optimizer_validated=yes selected={best['route']} candidates={len(rows)} failed={len(failed)} tps={best['tps']:.3f} source_read_GBps={best['source_read_GBps']:.3f}",flush=True)
    return 0

def run_single_profile(a):
    profile=json.loads(Path(a.profile).read_text(encoding="utf-8"))
    c=check_single_profile(profile)
    if not 1<=a.repeat<=20 or (a.tokens is not None and not 1<=a.tokens<=1024):
        raise ValueError("Invalid run bounds")
    args=single_command(c,profile["selected"],a.prompt,a.tokens,a.repeat)
    if a.print_command:
        print(json.dumps(args));return 0
    return subprocess.run(args,env=dict(os.environ,GGML_OP_OFFLOAD_MIN_BATCH="1")).returncode

def self_test():
    sample=["live_session model=b source=stock load_ms=50 context_ms=10",
        "live_generation mode=interleaved round=1 model=b prefill_ms=5 decode_active_ms=10 active_generated_tps=100 tokens=1,2,",
        "live_interleave round=1 token_parity=yes model_reloads=0 context_recreates=0 validated=yes"]
    row=evaluate(sample,"stock",0)
    assert row["startup_ms"]==65 and row["total_ms"]==75
    try:
        evaluate(sample,"resident",0)
    except ValueError:
        pass
    else:
        raise AssertionError("Missing residency should fail")
    assert choose([row,dict(row,route="resident",total_ms=74)],"total",5)["route"]=="stock"
    assert choose([row,dict(row,route="resident",total_ms=70)],"total",5)["route"]=="resident"
    config_fixture = dict(engine={"path":"engine.exe"},model_a={"path":"A.gguf"},
        model_b={"path":"B.gguf"},map_b={"path":"B.rootsmap"},device="CUDA0",
        architecture="qwen2",layers_a=256,layers_b=26,budget_mib=8192,
        context=1024,tokens=16,threads=20,threads_batch=24,prompt=PROMPT)
    for route in ROUTES:
        args=command(config_fixture,route)
        assert args[:2]==["engine.exe","interleave"]
        options=dict(zip(args[2::2],args[3::2]))
        assert options["--repeat"]=="1"
        assert options["--gpu-layers-b"]=="26"
        assert ("--page-resident-only-b" in options)==(route!="stock")
        if route in STRIPED_ROUTES:
            chunk,parallel,pipeline,workers=STRIPED_ROUTES[route]
            assert options["--map-b"]=="B.rootsmap"
            assert options["--map-read-mib"]==str(chunk)
            assert options["--map-parallel"]==str(int(parallel))
            assert ("--map-pipeline" in options)==pipeline
            assert ("--map-workers" in options)==workers
            assert not pipeline or parallel and chunk*2<=256
            assert not workers or parallel
            if route in QUEUE_ROUTES:
                depth,io_chunk=QUEUE_ROUTES[route]
                assert options["--map-queue-depth"]==str(depth)
                assert options["--map-io-chunk-kib"]==str(io_chunk)
            else:
                assert "--map-queue-depth" not in options
        else:
            assert "--map-b" not in options
    mapped = [
        "live_session model=b source=rootsmap load_ms=50 context_ms=10 weight_read_bytes=100 parallel_reads=2 read_ahead_bytes=50 staging_peak_bytes=128 disk_workers=2 disk_worker_jobs=4 pipeline_worker_jobs=1 queue_requests=16 queue_peak_pending=2",
        sample[1]+" rootsmap_reload_bytes=0",
        sample[2],
        "live_page_resident_profile model=b validated=yes resident_only=yes evictions=0 lean_windows=10",
    ]
    for route in STRIPED_ROUTES:
        assert evaluate(mapped,route,0)["route"]==route
    try:
        evaluate([line.replace("pipeline_worker_jobs=1","pipeline_worker_jobs=0") for line in mapped],
                 "striped-pipe-workers-64",0)
    except ValueError:
        pass
    else:
        raise AssertionError("Missing persistent-worker coverage should fail")
    try:
        evaluate([line.replace("queue_requests=16","queue_requests=0") for line in mapped],"striped-pipe-q4",0)
    except ValueError:
        pass
    else:
        raise AssertionError("Missing queue coverage should fail")
    single_fixture=dict(engine={"path":"engine.exe"},model={"path":"A.gguf"},
        map={"path":"A.rootsmap"},device="CUDA0",layers=256,context=1024,
        tokens=16,threads=20,threads_batch=24,prompt=PROMPT)
    for route in ("stock",*STRIPED_ROUTES):
        args=single_command(single_fixture,route)
        assert args[1]=="run" and "--model-b" not in args
        assert ("--map" in args)==(route!="stock")
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        model=root/"fixture.gguf"; data=bytes(range(256))*33;model.write_bytes(data)
        shard=root/"fixture.bin";shard.write_bytes(data)
        mp=root/"different-name.rootsmap"
        # Native quoted paths escape backslashes.
        quoted=str(shard.resolve()).replace("\\","\\\\").replace('"','\\"')
        mp.write_text(f'ROOTS_STRIPE_1 {len(data)} 65536 1 1\n"{quoted}"\n0 0 {len(data)} 0\n',encoding="utf-8")
        assert matching_map(model,mp)
        assert discover_map(model,[root])==mp.resolve()
        shard.write_bytes(b"x"*len(data))
        assert not matching_map(model,mp)
    assert single_native_diagnostic(["roots-llama: stock user loader requested absent tensor: output.weight"],1) == "exit_code=1 native_error=absent_tensor tensor=output.weight"
    assert single_native_diagnostic(["roots-llama: private text /path"],1) == "exit_code=1 native_error=unclassified"
    assert single_native_diagnostic(["roots-llama: RootsMap queued read failed: 87"],1) == "exit_code=1 native_error=queued_read io_code=87"
    print(f"optimizer_self_test validated=yes routes={len(ROUTES)} single_routes={1+len(STRIPED_ROUTES)}")
    return 0

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    sub.add_parser("self-test")
    one=sub.add_parser("optimize",help="Calibrate one model and reuse a saved profile")
    for name in ("engine","model","output"):
        one.add_argument("--"+name,required=True,type=Path)
    one.add_argument("--map",type=Path)
    one.add_argument("--search-root",type=Path,action="append")
    one.add_argument("--layers",type=int,default=256)
    one.add_argument("--context",type=int,default=1024)
    one.add_argument("--tokens",type=int,default=32)
    one.add_argument("--threads",type=int,default=20)
    one.add_argument("--threads-batch",type=int,default=24)
    one.add_argument("--prompt",default=PROMPT)
    one.add_argument("--goal",choices=("startup","decode","total"),default="total")
    one.add_argument("--minimum-win-pct",type=float,default=5)
    one.add_argument("--routes",nargs="+",choices=tuple(STRIPED_ROUTES),default=["striped-pipe-workers-64","striped-pipe-q4","striped-pipe-q8"])
    one.add_argument("--logs",type=Path)
    one.add_argument("--require-map",action="store_true")
    one.add_argument("--no-build-map",action="store_true",help="Only use existing maps; never allocate a new disk cache")
    one.add_argument("--cache-channel",nargs=2,metavar=("DIRECTORY","WEIGHT"),action="append")
    run=sub.add_parser("run-profile",help="Run the selected single-model route without tuning again")
    run.add_argument("--profile",required=True,type=Path)
    run.add_argument("--prompt")
    run.add_argument("--tokens",type=int)
    run.add_argument("--repeat",type=int,default=1)
    run.add_argument("--print-command",action="store_true")
    t=sub.add_parser("tune")
    for name in ("engine","model-a","model-b","output"):
        t.add_argument("--"+name,required=True,type=Path)
    t.add_argument("--map-b",type=Path)
    t.add_argument("--architecture",choices=("gemma4","qwen2"),required=True)
    t.add_argument("--layers-a",type=int,default=256)
    t.add_argument("--layers-b",type=int,required=True)
    t.add_argument("--budget-mib",type=int,required=True)
    t.add_argument("--context",type=int,default=1024)
    t.add_argument("--tokens",type=int,default=16)
    t.add_argument("--threads",type=int,default=20)
    t.add_argument("--threads-batch",type=int,default=24)
    t.add_argument("--prompt",default=PROMPT)
    t.add_argument("--goal",choices=("startup","decode","total","resident"),default="resident")
    t.add_argument("--minimum-win-pct",type=float,default=5)
    t.add_argument("--logs",type=Path)
    t.add_argument("--require-map",action="store_true")
    t.add_argument("--require-pipeline",action="store_true")
    t.add_argument("--striped-routes",nargs="+",choices=ROUTES[2:])
    r=sub.add_parser("replay")
    r.add_argument("--profile",required=True,type=Path)
    r.add_argument("--print-command",action="store_true")
    # Keep the qualified Vulkan startup tuner separate from CUDA.
    mesh=sub.add_parser("mesh",help="Index and verify local model range packages")
    mesh.add_argument("args",nargs=argparse.REMAINDER)
    shift=sub.add_parser("probe-shift",help="Sample exact RCP1 shift compression on model bytes")
    shift.add_argument("--engine",required=True,type=Path)
    shift.add_argument("--model",required=True,type=Path)
    v=sub.add_parser("startup")
    v.add_argument("args",nargs=argparse.REMAINDER)
    a=p.parse_args()
    if a.action=="self-test":return self_test()
    if a.action=="optimize":return optimize_single(a)
    if a.action=="run-profile":return run_single_profile(a)
    if a.action=="probe-shift":
        return subprocess.run([str(a.engine.resolve(strict=True)),"probe-shift",str(a.model.resolve(strict=True))]).returncode
    if a.action=="mesh":
        args=a.args[1:] if a.args and a.args[0]=="--" else a.args
        return subprocess.run([sys.executable,str(ROOT/"scripts/roots-model-ranges.py"),*args]).returncode
    if a.action=="startup":
        args=a.args[1:] if a.args and a.args[0]=="--" else a.args
        return subprocess.run([sys.executable,str(ROOT/"tests/tune-roots-startup-profile.py"),*args]).returncode
    if a.action=="tune":
        if not 0<=a.minimum_win_pct<100 or ((a.require_map or a.require_pipeline or a.striped_routes) and not a.map_b):
            raise ValueError("Invalid tuning options")
        return tune(a)
    return replay(a)

if __name__=="__main__":
    try:
        sys.exit(main())
    except (OSError,ValueError,KeyError,subprocess.SubprocessError) as e:
        print(f"roots-optimize: {e}",file=sys.stderr)
        sys.exit(1)
