"""Focused local-only preferred Spark image + live scheduler qualification."""
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def main():
    if sys.platform!="win32" or os.environ.get("RUNNER_NAME","").upper()!="GRASSHOPPAH":
        raise SystemExit("unauthorized worker")
    root=pathlib.Path(os.environ["GITHUB_WORKSPACE"])
    build=pathlib.Path(os.environ["RUNNER_WORKSPACE"])/"roots-llama-worker-build"
    upstream=pathlib.Path(os.environ.get("ROOTS_LLAMA_SOURCE") or r"U:\llama-roots-stock")
    spark=pathlib.Path(os.environ.get("ROOTS_LLAMA_SPARK") or r"R:\models\llm\Spark-X2.6-4B-Q8_0.gguf")
    if not spark.is_file() or not (upstream/"include"/"llama.h").is_file():
        raise SystemExit("local Spark or pinned source not visible")
    env=dict(os.environ);n=int(env.get("GIT_CONFIG_COUNT","0"))
    env.update({f"GIT_CONFIG_KEY_{n}":"safe.directory",f"GIT_CONFIG_VALUE_{n}":upstream.resolve().as_posix(),
        "GIT_CONFIG_COUNT":str(n+1)})
    cmake=shutil.which("cmake") or r"C:\Program Files\CMake\bin\cmake.exe"
    def run(*args):subprocess.run([str(x) for x in args],cwd=root,env=env,check=True)
    run(cmake,"-S",root/"native/roots-llama","-B",build,"-G","Visual Studio 17 2022","-A","x64",
        f"-DROOTS_LLAMA_SOURCE={upstream}","-DROOTS_LLAMA_CUDA=ON","-DROOTS_LLAMA_VMM=ON",
        "-DROOTS_LLAMA_LIVE_GRAPH=ON","-DCMAKE_CUDA_ARCHITECTURES=120","-DROOTS_LLAMA_RCT_PROBE=ON")
    run(cmake,"--build",build,"--config","Release","--target","rct-live-probe","--parallel","6")
    # One persistent preferred archive only. Hash original model, pinned
    # engine and all source dependencies affecting encoding/packing.
    source=root/"native/computational-tensor"
    names=("spark-fixture.py","spark-probe.cpp","spark-layer-probe.cpp","row-feedback.h",
        "refine-bench.cpp","refine-format.h","mixed-budget.h","ffn-executable.h",
        "rcp-rvq-assembly.h","resident-graph.h")
    profile={"profile":"spark-5bit-2res-feedback2-closed8-v1","model_sha256":sha(spark),
        "engine":"8642541b255bfb5dc39cd351a178be09013a55d6",
        "encoder_sha256":{name:sha(source/name) for name in names}}
    profile["encoder_sha256"]["rcp_codec"]=sha(root/"native/memory-fabric/transfer-compression/compression-assembly.h")
    cache=pathlib.Path(os.environ["RUNNER_WORKSPACE"])/"roots-rct-preferred-v1"
    cache.mkdir(exist_ok=True)
    image=cache/"closed.rff1";meta=cache/"manifest.json"
    good=False
    try:
        saved=json.loads(meta.read_text(encoding="utf-8"))
        good=(saved["profile"]==profile and image.is_file() and image.stat().st_size<=256*1024**2 and saved["archive_sha256"]==sha(image))
    except (OSError,ValueError,KeyError,TypeError):pass
    if os.environ.get("RCT_REBUILD_PREFERRED")=="1":good=False
    print(f"rct_preferred_cache={'hit' if good else 'miss'} profile={profile['profile']}",flush=True)
    if not good:
        run(cmake,"--build",build,"--config","Release","--target","rct-layer-probe","--parallel","6")
        layer=pathlib.Path(os.environ["RUNNER_TEMP"])/("roots-rct-preferred-"+os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"])
        exe=build/"Release"/"rct-layer-probe.exe"
        if layer.exists():raise RuntimeError("preferred work directory already exists")
        try:
            run(sys.executable,source/"spark-fixture.py","--layer",spark,layer)
            run(exe,"capture",spark,layer)
            if (layer/"ffn-activation.txt").read_text().strip()!="geglu":raise RuntimeError("qualified Spark GEGLU not observed")
            run(exe,"encode-preferred",layer)
            run(exe,"feedback-preferred",layer)
            run(exe,"closed-preferred",spark,layer)
            tmp=layer/"closed.rff1"
            run(exe,"pack",layer,"closed",tmp)
            # Publish via temporary files on the cache volume; JSON hash
            # rejects any interrupted or partially replaced pair.
            new_image=cache/"closed.rff1.tmp";new_meta=cache/"manifest.json.tmp"
            shutil.copyfile(tmp,new_image)
            new_meta.write_text(json.dumps({"profile":profile,"archive_sha256":sha(new_image)},sort_keys=True),encoding="utf-8")
            os.replace(new_image,image);os.replace(new_meta,meta)
            print(f"rct_preferred_cached=yes archive_bytes={image.stat().st_size} local_only=yes",flush=True)
        finally:
            if layer.is_dir():shutil.rmtree(layer)
            for p in (cache/"closed.rff1.tmp",cache/"manifest.json.tmp"):p.unlink(missing_ok=True)
    # Exactly one new targeted test; warmup includes actual GPU parity.
    run(build/"Release"/"rct-live-probe.exe",spark,image)

if __name__=="__main__":main()
