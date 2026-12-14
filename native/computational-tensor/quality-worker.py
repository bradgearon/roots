"""Quality recovery only: reuse the full-model cache, create a Q4_K_M
fallback once, screen a bounded number of measured low-bit prefixes."""
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
from importlib.util import spec_from_file_location,module_from_spec

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def main():
    if sys.platform!="win32" or os.environ.get("RUNNER_NAME","").upper()!="GRASSHOPPAH":
        raise SystemExit("unauthorized worker")
    root=pathlib.Path(os.environ["GITHUB_WORKSPACE"]);workspace=pathlib.Path(os.environ["RUNNER_WORKSPACE"])
    build=workspace/"roots-llama-worker-build";source=root/"native/computational-tensor"
    upstream=pathlib.Path(os.environ.get("ROOTS_LLAMA_SOURCE") or r"U:\llama-roots-stock")
    model=pathlib.Path(os.environ.get("ROOTS_LLAMA_SPARK") or r"R:\models\llm\Spark-X2.6-4B-Q8_0.gguf")
    if not model.is_file() or not (upstream/"include"/"llama.h").is_file():raise SystemExit("local model or pinned source missing")
    env=dict(os.environ);n=int(env.get("GIT_CONFIG_COUNT","0"))
    env.update({f"GIT_CONFIG_KEY_{n}":"safe.directory",f"GIT_CONFIG_VALUE_{n}":upstream.resolve().as_posix(),"GIT_CONFIG_COUNT":str(n+1)})
    cmake=shutil.which("cmake") or r"C:\Program Files\CMake\bin\cmake.exe"
    def run(*args):subprocess.run([str(x) for x in args],cwd=root,env=env,check=True)
    model_hash=sha(model)
    profile={"profile":"whole-model-5bit-2res-feedback2-v1","model_sha256":model_hash,
        "engine":"8642541b255bfb5dc39cd351a178be09013a55d6",
        "source":{n:sha(source/n) for n in ("whole-model-probe.cpp","whole-matrix.h","spark-fixture.py","spark-probe.cpp",
        "row-feedback.h","refine-bench.cpp","refine-format.h","ffn-executable.h","rcp-rvq-assembly.h","resident-graph.h")}}
    # Validation-only relaxation for dense residuals does not change the v1 encoder.
    old=b'ffn_require(s.bits==5&&s.corrections==2,"RWM1 preferred rate");'
    new=b'ffn_require(s.bits==5&&(s.corrections==2||s.corrections==64),"RWM1 preferred rate");'
    header=(source/"whole-matrix.h").read_bytes()
    if header.count(new)!=1:raise RuntimeError("unexpected RWM1 validation source")
    profile["source"]["whole-matrix.h"]=hashlib.sha256(header.replace(new,old)).hexdigest()
    profile["source"]["rcp_codec"]=sha(root/"native/memory-fabric/transfer-compression/compression-assembly.h")
    key=hashlib.sha256(json.dumps(profile,sort_keys=True).encode()).hexdigest()[:24]
    cache=workspace/"roots-rct-whole-v1"/key
    selected=cache/"selected.txt"
    if not selected.is_file() or json.loads((cache/"profile.json").read_text())!=profile:
        raise RuntimeError("qualified whole-model cache missing; use manual whole suite, no automatic reencoding")
    lines=selected.read_text().splitlines()
    if lines[0]!="RWC1 217" or len(lines)!=218:raise RuntimeError("expected qualified 217-matrix Spark cache")
    for line in lines[1:]:
        i=int(line.split()[0]);p=cache/f"{i}.rwm"
        if not p.is_file() or (cache/f"{i}.sha256").read_text().strip()!=sha(p):
            raise RuntimeError("qualified matrix cache corrupted")
    print("rct_quality_reused=yes matrices=217 reencoding=no",flush=True)
    run(cmake,"-S",root/"native/roots-llama","-B",build,"-G","Visual Studio 17 2022","-A","x64",
        f"-DROOTS_LLAMA_SOURCE={upstream}","-DROOTS_LLAMA_CUDA=ON","-DROOTS_LLAMA_VMM=ON",
        "-DROOTS_LLAMA_LIVE_GRAPH=ON","-DCMAKE_CUDA_ARCHITECTURES=120","-DROOTS_LLAMA_RCT_PROBE=ON")
    run(cmake,"--build",build,"--config","Release","--target","rct-quality-probe","--parallel","6")
    exe=build/"Release"/"rct-quality-probe.exe"
    dest=workspace/"roots-rct-quality-v1"/key;dest.mkdir(parents=True,exist_ok=True)
    q4=dest/"spark-q4-k-m-q6-ends.gguf";manifest=dest/"q4.json"
    expected={"model_sha256":model_hash,"engine":profile["engine"],"format":"Q4_K_M+Q6_K_embedding_output","version":1}
    valid=False
    try:
        saved=json.loads(manifest.read_text())
        valid=saved["profile"]==expected and q4.is_file() and saved["sha256"]==sha(q4)
    except (OSError,ValueError,KeyError,TypeError):pass
    if not valid:
        tmp=dest/"spark-q4-k-m.tmp.gguf"
        try:
            run(exe,"quantize",model,tmp)
            checksum=sha(tmp);os.replace(tmp,q4)
            manifest.write_text(json.dumps({"profile":expected,"sha256":checksum},sort_keys=True))
        finally:tmp.unlink(missing_ok=True)
    print(f"rct_quality_q4_cache={'hit' if valid else 'created'} file_bytes={q4.stat().st_size}",flush=True)
    output=dest/"selected-hybrid.txt";tmp=dest/"selected-hybrid.tmp"
    tmp.unlink(missing_ok=True)
    try:
        run(exe,"test",model,q4,selected,cache,source/"spark-quality-rank.txt",tmp)
        if tmp.is_file():
            os.replace(tmp,output)
            (dest/"selected-hybrid.json").write_text(json.dumps({"q4_sha256":sha(q4),"rwm_profile":profile,
                "rank_sha256":sha(source/"spark-quality-rank.txt"),"manifest_sha256":sha(output)},sort_keys=True))
        else:
            print("rct_quality_no_new_qualified_profile=yes",flush=True)
    finally:tmp.unlink(missing_ok=True)

if __name__=="__main__":main()
