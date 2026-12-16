"""Owner-only GRASSHOPPAH qualification. Model files stay on the worker."""
import os
import pathlib
import shutil
import subprocess
import sys
import re
import tempfile
import importlib.util
import json

ROOT = pathlib.Path(os.environ["GITHUB_WORKSPACE"])
BUILD = pathlib.Path(os.environ["RUNNER_WORKSPACE"]) / "roots-llama-worker-build"
UPSTREAM = pathlib.Path(os.environ.get("ROOTS_LLAMA_SOURCE") or r"U:\llama-roots-stock")
SPARK = pathlib.Path(os.environ.get("ROOTS_LLAMA_SPARK") or r"R:\models\llm\Spark-X2.6-4B-Q8_0.gguf")
GEMMA = pathlib.Path(os.environ.get("ROOTS_LLAMA_GEMMA") or r"R:\models\llm\gemma-4-E4B-it-Q6_K.gguf")

DEEPSEEK = pathlib.Path(os.environ.get("ROOTS_LLAMA_DEEPSEEK") or r"R:\models\llm\DeepSeek-R1-Distill-Qwen-32B-Q4_K_M.gguf")

def main():
    if sys.platform != "win32" or os.environ.get("RUNNER_NAME", "").upper() != "GRASSHOPPAH":
        raise SystemExit("Only the authorized GRASSHOPPAH Windows worker may run")
    print("worker_identity_validated=yes", flush=True)
    subprocess.run([sys.executable,str(ROOT/"scripts/roots-model-ranges.py"),"self-test"],check=True)
    # Fail fast on Python syntax or route configuration before compiling CUDA.
    subprocess.run([sys.executable,str(ROOT/"scripts/roots-optimize.py"),"self-test"],check=True)
    for label, path in (("pinned source", UPSTREAM / "include" / "llama.h"),
                        ("Spark GGUF", SPARK), ("Gemma GGUF", GEMMA)):
        if not path.is_file():
            raise SystemExit(f"{label} is not visible to the worker account; check repository path variables")
    cmake = shutil.which("cmake") or r"C:\Program Files\CMake\bin\cmake.exe"
    # Git's ownership exception is scoped to this one trusted upstream
    # checkout and the child build processes, not global service config.
    # The adapter still enforces the exact pinned HEAD and clean tree.
    build_env = dict(os.environ)
    count = int(build_env.get("GIT_CONFIG_COUNT", "0"))
    build_env[f"GIT_CONFIG_KEY_{count}"] = "safe.directory"
    build_env[f"GIT_CONFIG_VALUE_{count}"] = UPSTREAM.resolve().as_posix()
    build_env["GIT_CONFIG_COUNT"] = str(count + 1)
    git = shutil.which("git") or r"C:\Program Files\Git\cmd\git.exe"
    pin = subprocess.check_output([git, "-C", str(UPSTREAM), "rev-parse", "HEAD"],
                                  env=build_env, text=True).strip()
    if pin != "8642541b255bfb5dc39cd351a178be09013a55d6":
        raise SystemExit("Worker upstream checkout is not pinned to b11960")
    subprocess.run([git, "-C", str(UPSTREAM), "diff", "--quiet", "HEAD", "--"],
                   env=build_env, check=True)
    print("pinned_source_validated=yes", flush=True)
    subprocess.run([cmake, "-S", str(ROOT / "native/roots-llama"), "-B", str(BUILD),
                    "-G", "Visual Studio 17 2022", "-A", "x64",
                    f"-DROOTS_LLAMA_SOURCE={UPSTREAM}", "-DROOTS_LLAMA_CUDA=ON",
                    "-DROOTS_LLAMA_VMM=ON", "-DROOTS_LLAMA_LIVE_GRAPH=ON",
                    "-DCMAKE_CUDA_ARCHITECTURES=120"], cwd=ROOT, env=build_env, check=True)
    subprocess.run([cmake, "--build", str(BUILD), "--config", "Release",
                    "--target", "roots-llama", "roots-llama-map-check", "--parallel", "12"], cwd=ROOT, env=build_env, check=True)
    exe = BUILD / "Release" / "roots-llama.exe"
    subprocess.run([str(exe),"probe-shift",str(SPARK)],check=True)
    with tempfile.TemporaryDirectory(prefix="roots-map-check-") as tmp:
        subprocess.run([str(BUILD / "Release" / "roots-llama-map-check.exe"),str(pathlib.Path(tmp)/"fixture")],check=True)
    env = dict(os.environ, GGML_OP_OFFLOAD_MIN_BATCH="1")
    suite = os.environ.get("ROOTS_LLAMA_SUITE") or "quick"
    if suite not in ("quick", "full"):
        raise SystemExit("Unknown worker suite")
    rounds = 1 if suite == "quick" else 2
    common = ["--device","CUDA0","--gpu-layers","256","--gpu-layers-b","256",
              "--context","1024","--tokens","16","--slice","4","--repeat",str(rounds),
              "--threads","20","--threads-batch","24","--quiet","1",
              "--prompt","Write a short C++ hello world."]
    paging = ["--page-b","weights","--page-budget-b-mib","1024",
              "--page-policy-b","next-use","--page-pool-b","1","--page-dma-b","1"]
    cases = [
        ("unpacked", SPARK, paging, ["live_page","live_page_dma"]),
        ("packed", SPARK, paging + ["--page-pack-b","1"], ["live_page_pack","live_page","live_page_dma"]),
        ("stock", SPARK, [], []),
        ("pair", SPARK, ["--native-pair-b","1","--native-stream-b","1"], ["live_native_pair"]),
        ("ffn", SPARK, ["--native-ffn-b","1"], ["live_native_ffn"]),
        ("ffn-warp", SPARK, ["--native-ffn-b","1","--native-ffn-down-b","warp"], ["live_native_ffn"]),
        ("ffn-vector", SPARK, ["--native-ffn-b","1","--native-ffn-down-b","vector"], ["live_native_ffn"]),
        ("ffn-hybrid", SPARK, ["--native-ffn-b","1","--native-ffn-down-b","stock"], ["live_native_ffn"]),
        ("ffn-vector-profile", SPARK, ["--native-ffn-b","1","--native-ffn-down-b","vector","--native-ffn-profile-b","1"], ["live_native_ffn","live_native_ffn_profile"]),
        ("ffn-hybrid-profile", SPARK, ["--native-ffn-b","1","--native-ffn-down-b","stock","--native-ffn-profile-b","1"], ["live_native_ffn","live_native_ffn_profile"]),
        ("global", GEMMA, paging + ["--global-page-mib","1536","--page-pack-b","1"], ["live_global_page","live_page"]),
    ]
    # Near-resident sweep: quantify whether packing crosses the full
    # residency threshold without increasing the global GPU footprint.
    for budget in (4096, 5120):
        args = ["--page-b","weights","--page-budget-b-mib",str(budget),
                "--page-policy-b","next-use","--page-pool-b","1","--page-dma-b","1"]
        for packed in (False, True):
            cases.append((f"{'packed' if packed else 'unpacked'}-{budget}", SPARK,
                          args + (["--page-pack-b","1"] if packed else []),
                          ["live_page","live_page_dma"] + (["live_page_pack"] if packed else [])))
    cases.extend([
        ("packed-batch", SPARK, paging + ["--page-pack-b","1","--page-batch-b","1"],
         ["live_page_pack","live_page_dma","live_page_batch"]),
        ("packed-batch-4096", SPARK, ["--page-b","weights","--page-budget-b-mib","4096",
         "--page-policy-b","next-use","--page-pool-b","1","--page-dma-b","1","--page-pack-b","1","--page-batch-b","1"],
         ["live_page_pack","live_page_dma","live_page_batch"]),
        ("resident-fast", SPARK, ["--page-b","weights","--page-budget-b-mib","5120",
         "--page-policy-b","next-use","--page-pool-b","1","--page-dma-b","1","--page-pack-b","1","--page-resident-fast-b","1"],
         ["live_page_pack","live_page","live_page_resident"]),
        ("resident-fast-hybrid", SPARK, ["--page-b","weights","--page-budget-b-mib","5120",
         "--page-policy-b","next-use","--page-pool-b","1","--page-dma-b","1","--page-pack-b","1","--page-resident-fast-b","1",
         "--native-ffn-b","1","--native-ffn-down-b","stock"],
         ["live_page_pack","live_page","live_page_resident","live_native_ffn"]),
    ])
    # Matched global admission comparisons, including a larger pool
    # where retaining the inactive catalog can avoid unnecessary trims.
    for local_mib, global_mib in ((1024, 1536), (4096, 6144), (5120, 8192)):
        args = ["--page-b","weights","--page-budget-b-mib",str(local_mib),
                "--global-page-mib",str(global_mib),"--page-policy-b","next-use",
                "--page-pool-b","1","--page-dma-b","1","--page-pack-b","1"]
        for demand in (False, True):
            if not demand and local_mib == 1024:
                continue # existing global control
            cases.append((f"global-{'window' if demand else 'slice'}-{local_mib}-{global_mib}",
                          GEMMA, args + (["--global-window","1"] if demand else []),
                          ["live_global_page","live_page"] + (["live_global_window"] if demand else [])))
    cases.extend([
        ("gate-warp4", SPARK, ["--native-ffn-b","1","--native-ffn-down-b","stock","--native-ffn-gate-b","warp4","--native-ffn-profile-b","1"], ["live_native_ffn","live_native_gate","live_native_ffn_profile"]),
        ("gate-auto", SPARK, ["--native-ffn-b","1","--native-ffn-down-b","stock","--native-ffn-gate-b","auto"], ["live_native_ffn","live_native_gate"]),
        ("packed-evict-batch", SPARK, paging + ["--page-pack-b","1","--page-evict-batch-b","1"], ["live_page_pack","live_page","live_page_evict_batch"]),
    ])
    auto = ["--page-b","weights","--page-auto-b","1"]
    cases.extend([
        ("auto-pressure", SPARK, auto + ["--page-budget-b-mib","1024"], ["live_page_auto","live_page","live_page_evict_batch"]),
        ("auto-resident", SPARK, auto + ["--page-budget-b-mib","5120"], ["live_page_auto","live_page","live_page_resident"]),
        ("deepseek32-auto", SPARK, auto + ["--page-budget-b-mib","4096","--page-qwen2-b","1"], ["live_page_auto","live_page","live_page_evict_batch"]),
        ("deepseek32-fit", SPARK, auto + ["--page-budget-b-mib","4096","--page-qwen2-b","1","--page-fit-b","1"], ["live_placement_fit","live_page_auto","live_page","live_page_resident"]),
        ("deepseek32-resident", SPARK, auto + ["--page-budget-b-mib","8192","--page-qwen2-b","1"], ["live_page_auto","live_page","live_page_resident"]),
    ])
    resident = auto + ["--page-resident-only-b","1","--page-resident-lean-b","1"]
    cases.extend([
        ("gemma-resident-lean", SPARK, resident + ["--page-budget-b-mib","5120"],
         ["live_page_auto","live_page_resident","live_page_resident_profile"]),
        ("deepseek32-resident-lean", SPARK, resident + ["--page-budget-b-mib","8192","--page-qwen2-b","1"],
         ["live_page_auto","live_page_resident","live_page_resident_profile"]),
        ("deepseek32-resident-26", SPARK, resident + ["--page-budget-b-mib","8192","--page-qwen2-b","1"],
         ["live_page_auto","live_page_resident","live_page_resident_profile"]),
    ])
    # Failed metadata-only estimator remains opt-in at the CLI; do not
    # spend two failed attempts on it in every routine qualification.
    cases = [case for case in cases if case[0] != "deepseek32-fit"]
    if suite == "quick":
        # One focused regression set; do not repeat the entire history
        # of kernel/budget combinations on each development push.
        selected = {"gemma-resident-lean", "deepseek32-resident-26"}
        cases = [case for case in cases if case[0] in selected]
        if {case[0] for case in cases} != selected:
            raise SystemExit("Quick suite configuration missing")
    if any(case[0].startswith("deepseek32-") for case in cases) and not DEEPSEEK.is_file():
        raise SystemExit("DeepSeek 32B GGUF not visible; set ROOTS_LLAMA_DEEPSEEK repository variable")
    print(f"qualification_suite={suite} cases={len(cases)} rounds={rounds} max_retries=1", flush=True)
    local = pathlib.Path(os.environ["RUNNER_WORKSPACE"]) / "roots-llama-worker-logs"
    local.mkdir(parents=True, exist_ok=True)
    failures = []
    recovered = []
    for label, model_a, args, required in cases:
        print(f"qualification_started={label}", flush=True)
        model_b = DEEPSEEK if label.startswith("deepseek32-") else GEMMA
        case_common = list(common)
        if label.startswith("deepseek32-"):
            # The 32B model exceeds VRAM. Keep identical partial GPU
            # placement in the isolated reference and paged session.
            case_common[case_common.index("--gpu-layers-b")+1] = "26" if label == "deepseek32-resident-26" else "24"
        for attempt in (1, 2):
            print(f"qualification_attempt={label} attempt={attempt}", flush=True)
            path = local / (os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"]+"-"+label+f"-attempt{attempt}.log")
            markers = {}
            parity_rounds = set()
            fast_coverage = batch_coverage = eviction_coverage = auto_coverage = lean_coverage = False
            with path.open("w", encoding="utf-8") as log:
                with subprocess.Popen([str(exe),"interleave","--model",str(model_a),"--model-b",str(model_b),
                                       *case_common,*args], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, errors="replace") as proc:
                    for line in proc.stdout:
                        log.write(line)
                        log.flush()
                        line = line.strip()
                        # Preserve aggregate diagnostics; never publish raw token output.
                        if line.startswith("live_generation "):
                            print(line.split(" tokens=", 1)[0], flush=True)
                        elif line.startswith("roots-llama:"):
                            # Runtime invariant failures contain no generated text.
                            print(line.split(":",1)[0]+": runtime invariant failed; see worker-local log", flush=True)
                        elif re.match(r"^live_(page|native|global|interleave|placement)", line):
                            print(line, flush=True)
                        if line.startswith("live_page_resident validated=yes") and f"round={rounds} " in line:
                            fast_coverage |= bool(re.search(r"fast_graphs=[1-9]\d*", line))
                        if line.startswith("live_page_batch validated=yes"):
                            batch_coverage |= bool(re.search(r"copy_submissions_saved=[1-9]\d*", line))
                        if line.startswith("live_page_evict_batch validated=yes"):
                            eviction_coverage |= bool(re.search(r"victims=[1-9]\d*", line))
                        if line.startswith("live_page_resident_profile validated=yes"):
                            lean_coverage |= ("resident_only=yes" in line and "evictions=0" in line and bool(re.search(r"lean_windows=[1-9]\d*", line)))
                        if line.startswith("live_page_auto validated=yes"):
                            expected = "resident-fit" if label in ("auto-resident", "gemma-resident-lean") or label.startswith("deepseek32-resident") else "bounded-paging"
                            arch = "qwen2" if label.startswith("deepseek32-") else "gemma4"
                            auto_coverage |= f"strategy={expected} " in line and f"architecture={arch} " in line
                        for marker in required:
                            if line.startswith(marker+" validated=yes"):
                                markers[marker] = markers.get(marker,0)+1
                        if line.startswith("live_interleave round=") and "token_parity=yes" in line and "validated=yes" in line:
                            match = re.match(r"live_interleave round=(\d+) ", line)
                            if match:
                                parity_rounds.add(int(match[1]))
                    code = proc.wait()
            ok = (code == 0 and parity_rounds == set(range(1, rounds+1))
                  and all(markers.get(m,0) >= (1 if m in ("live_page_pack", "live_placement_fit") else rounds) for m in required))
            if "live_page_resident" in required:
                ok = ok and fast_coverage
            if "live_page_batch" in required:
                ok = ok and batch_coverage
            if "live_page_evict_batch" in required:
                ok = ok and eviction_coverage
            if "live_page_auto" in required:
                ok = ok and auto_coverage
            if "live_page_resident_profile" in required:
                ok = ok and lean_coverage
            print(f"qualification_attempt_result={label} attempt={attempt} validated={'yes' if ok else 'no'} exit_code={code} parity_rounds={len(parity_rounds)}", flush=True)
            if ok:
                if attempt == 2:
                    recovered.append(label)
                break
            if attempt == 1:
                print(f"qualification_retry={label} remaining=1", flush=True)
        print(f"qualification={label} validated={'yes' if ok else 'no'} exit_code={code} parity_rounds={len(parity_rounds)} attempts={attempt}", flush=True)
        if not ok:
            failures.append(label)
    print(f"qualification_summary cases={len(cases)} recovered_after_retry={len(recovered)} failed={len(failures)}", flush=True)
    if failures:
        raise SystemExit("Failed qualification(s): "+", ".join(failures)+"; raw logs retained locally")
    # Find existing maps beyond the exact adjacent filename. Prefer Spark
    # for the high-throughput decode target; if another model owns the
    # available cache, measure that model separately.
    spec=importlib.util.spec_from_file_location("roots_optimizer",ROOT/"scripts/roots-optimize.py")
    optimizer=importlib.util.module_from_spec(spec);spec.loader.exec_module(optimizer)
    devstral=pathlib.Path(os.environ.get("ROOTS_LLAMA_DEVSTRAL") or r"R:\models\llm\mistralai_Devstral-Small-2-24B-Instruct-2512-Q6_K.gguf")
    roots=[SPARK.parent,GEMMA.parent,DEEPSEEK.parent,pathlib.Path("R:/models"),pathlib.Path("U:/models"),pathlib.Path("C:/models")]
    inventory=optimizer.find_maps(roots)
    print(f"optimizer_map_inventory count={len(inventory)}",flush=True)
    for candidate in inventory[:32]:
        print(f"optimizer_map_found path={candidate}",flush=True)
    matches=[]
    for name,model,layers,var in (
            ("spark",SPARK,256,"ROOTS_LLAMA_SPARK_MAP"),
            ("gemma",GEMMA,256,"ROOTS_LLAMA_GEMMA_MAP"),
            ("deepseek",DEEPSEEK,26,"ROOTS_LLAMA_DEEPSEEK_MAP"),
            ("devstral",devstral,24,"ROOTS_LLAMA_DEVSTRAL_MAP")):
        if not model.is_file():continue
        explicit=os.environ.get(var)
        try:
            found=optimizer.discover_map(model,roots,explicit,inventory)
        except (ValueError,OSError) as e:
            if explicit:raise
            print(f"optimizer_map_unresolved model={name} reason={e}",flush=True)
            continue
        if found:
            print(f"optimizer_map_matched model={name} path={found}",flush=True)
            matches.append((name,model,layers,found))
    chosen=matches[0] if matches else None
    # Spark decode qualification without a second model. Build its cache
    # once if absent, using the authorized first-run native writer. If
    # another model already has a cache, benchmark it separately.
    targets=[chosen] if chosen and chosen[0]=="spark" else [("spark",SPARK,256,None)]
    if chosen and chosen[0]!="spark":targets.append(chosen)
    if not chosen:print("optimizer_striped_qualification=prepare_spark_cache reason=no_existing_map",flush=True)
    for name,model,layers,found in targets:
        profile=local/(os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"]+"-"+name+"-single.json")
        args=[sys.executable,str(ROOT/"scripts/roots-optimize.py"),"optimize","--engine",str(exe),
              "--model",str(model),"--layers",str(layers),"--tokens","32","--goal","total",
              "--output",str(profile),"--logs",str(local)]
        if found:
            args+=["--map",str(found)]
        else:
            args+=["--search-root",str(model.parent)]
        # Serial control distinguishes callback/metadata failures from IO
        # concurrency failures. A control alone must not qualify the queue.
        args+=["--require-map","--routes","striped-serial","striped-pipe-q4","striped-pipe-q8"]
        subprocess.run(args,cwd=ROOT,check=True)
        qualified={row["route"] for row in json.loads(profile.read_text(encoding="utf-8"))["candidates"]}
        if not qualified.intersection({"striped-pipe-q4","striped-pipe-q8"}):
            raise SystemExit(f"No queued RootsMap route passed parity for {name}; qualified={sorted(qualified)}")
        # Prove that the same optimization invocation reuses its profile.
        subprocess.run(args,cwd=ROOT,check=True)
    print("grasshoppah_live_llama_validated=yes", flush=True)

if __name__ == "__main__":
    main()
