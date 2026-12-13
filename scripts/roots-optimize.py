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
    return m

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
    print(f"optimizer_self_test validated=yes routes={len(ROUTES)}")
    return 0

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    sub.add_parser("self-test")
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
    v=sub.add_parser("startup")
    v.add_argument("args",nargs=argparse.REMAINDER)
    a=p.parse_args()
    if a.action=="self-test":return self_test()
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
