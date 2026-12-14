"""Publish and launch a normal native executable from the qualified 12-matrix hybrid.
No encoding, quantization, or automatic retry."""
import concurrent.futures
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def link_or_copy(src,dst):
    try:os.link(src,dst)
    except OSError:shutil.copyfile(src,dst)

def manifest(path,lines):
    path.write_text("RWC1 "+str(len(lines))+"\n"+"\n".join(lines)+"\n",encoding="ascii")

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
    profile={"profile":"whole-model-5bit-2res-feedback2-v1","model_sha256":sha(model),
        "engine":"8642541b255bfb5dc39cd351a178be09013a55d6",
        "source":{n:sha(source/n) for n in ("whole-model-probe.cpp","whole-matrix.h","spark-fixture.py","spark-probe.cpp",
        "row-feedback.h","refine-bench.cpp","refine-format.h","ffn-executable.h","rcp-rvq-assembly.h","resident-graph.h")}}
    # Hash the exact v1 header by undoing the single validation-only change.
    old=b'ffn_require(s.bits==5&&s.corrections==2,"RWM1 preferred rate");'
    new=b'ffn_require(s.bits==5&&(s.corrections==2||s.corrections==64),"RWM1 preferred rate");'
    header=(source/"whole-matrix.h").read_bytes()
    if header.count(new)!=1:raise RuntimeError("unexpected RWM1 validation source")
    profile["source"]["whole-matrix.h"]=hashlib.sha256(header.replace(new,old)).hexdigest()
    profile["source"]["rcp_codec"]=sha(root/"native/memory-fabric/transfer-compression/compression-assembly.h")
    key=hashlib.sha256(json.dumps(profile,sort_keys=True).encode()).hexdigest()[:24]
    cache=workspace/"roots-rct-whole-v1"/key
    quality=workspace/"roots-rct-quality-v1"/key
    if json.loads((cache/"profile.json").read_text())!=profile:raise RuntimeError("v1 cache binding")
    q4=quality/"spark-q4-k-m-q6-ends.gguf"
    qualified=quality/"selected-hybrid.txt";qualified_meta=json.loads((quality/"selected-hybrid.json").read_text())
    rank=source/"spark-quality-rank.txt"
    if qualified_meta["rwm_profile"]!=profile or qualified_meta["q4_sha256"]!=sha(q4) or qualified_meta["rank_sha256"]!=sha(rank) or qualified_meta["manifest_sha256"]!=sha(qualified):
        raise RuntimeError("qualified hybrid binding failed")
    fixed_lines=qualified.read_text().splitlines()
    if fixed_lines[0]!="RQH1 4" or len(fixed_lines)!=5:raise RuntimeError("expected qualified four-matrix hybrid")
    lines=(cache/"selected.txt").read_text().splitlines()
    if lines[0]!="RWC1 217" or len(lines)!=218:raise RuntimeError("v1 selected catalog")
    records={line.split()[-1]:line for line in lines[1:]}
    fixed=[line.split()[1] for line in fixed_lines[1:]]
    ordered=[line.split()[0] for line in rank.read_text().splitlines()]
    if fixed!=ordered[:4]:raise RuntimeError("qualified rank changed")
    upgrades=[name for name in ordered if name not in fixed][:8]
    if len(upgrades)!=8 or len(set(fixed+upgrades))!=12:raise RuntimeError("dense candidate rank")
    for name in fixed+upgrades:
        i=int(records[name].split()[0]);p=cache/f"{i}.rwm"
        if (cache/f"{i}.sha256").read_text().strip()!=sha(p):raise RuntimeError("source archive corrupted")
    run(cmake,"-S",root/"native/roots-llama","-B",build,"-G","Visual Studio 17 2022","-A","x64",
        f"-DROOTS_LLAMA_SOURCE={upstream}","-DROOTS_LLAMA_CUDA=ON","-DROOTS_LLAMA_VMM=ON",
        "-DROOTS_LLAMA_LIVE_GRAPH=ON","-DCMAKE_CUDA_ARCHITECTURES=120","-DROOTS_LLAMA_RCT_PROBE=ON")
    run(cmake,"--build",build,"--config","Release","--target","roots-rct","--parallel","6")
    exe=build/"Release"/"roots-rct.exe"
    dense_profile={"v1":profile,"hybrid_sha256":sha(qualified),"rank_sha256":sha(rank),
        "q4_sha256":qualified_meta["q4_sha256"],"encoder":sha(source/"dense-residual.h"),"format":"RWM1-5bit-dense64-v1"}
    dense_key=hashlib.sha256(json.dumps(dense_profile,sort_keys=True).encode()).hexdigest()[:24]
    dest=workspace/"roots-rct-dense-v1"/dense_key
    if json.loads((dest/"profile.json").read_text())!=dense_profile:raise RuntimeError("dense cache binding")
    def verified(i):
        try:return (dest/f"{i}.sha256").read_text().strip()==sha(dest/f"{i}.rwm")
        except OSError:return False
    def publish(i,src):
        target=dest/f"{i}.rwm";tmp=dest/f"{i}.rwm.tmp";ht=dest/f"{i}.sha256.tmp"
        shutil.copyfile(src,tmp);ht.write_text(sha(tmp),encoding="ascii")
        os.replace(tmp,target);os.replace(ht,dest/f"{i}.sha256")
    profile_path=dest/"qualified.json"
    published=json.loads(profile_path.read_text())
    if published["profile"]!=dense_profile or published["qualified"] is not True or len(published["matrices"])!=12:
        raise RuntimeError("qualified dense profile missing")
    binding={"dense_profile_sha256":sha(profile_path),"runtime_source_sha256":sha(source/"bridge-gpu.cu"),
        "qualification_source_sha256":sha(source/"runtime-speed.h"),"q4_sha256":qualified_meta["q4_sha256"]}
    runtime=workspace/"roots-rct-runtime-v1"/hashlib.sha256(json.dumps(binding,sort_keys=True).encode()).hexdigest()[:24]
    # Runtime selection is optional until its separate qualification completes.
    # Never select an optimized mode solely because it exists in the source.
    mode="legacy";runtime_record=runtime/"qualified.json"
    try:
        result=json.loads(runtime_record.read_text())
        if result["binding"]==binding and result["qualified"] is True and result["mode"] in ("legacy","fused-graph","fused-direct"):
            mode=result["mode"]
    except (OSError,ValueError,KeyError,TypeError):pass
    selected=[]
    for k,record in enumerate(published["matrices"]):
        name=(fixed+upgrades)[k];i=int(records[name].split()[0]);quota=2 if k<4 else 64
        if record["name"]!=name or record["id"]!=i or record["quota"]!=quota:raise RuntimeError("qualified matrix binding")
        src=(cache if k<4 else dest)/f"{i}.rwm"
        if record["sha256"]!=sha(src):raise RuntimeError("qualified archive changed")
        selected.append((i,src,record["sha256"],records[name]))
    # A versioned, immutable package next to the original model. The base
    # GGUF remains conventional; no source data or executable is uploaded.
    package_root=model.parent/"roots-rct"/"Spark-X2.6-4B-hybrid"
    package_root.mkdir(parents=True,exist_ok=True)
    package_binding={"mode":mode,"dense_manifest_sha256":sha(profile_path),"q4_sha256":qualified_meta["q4_sha256"],
        "exe_sha256":sha(exe)}
    package_key=hashlib.sha256(json.dumps(package_binding,sort_keys=True).encode()).hexdigest()[:20]
    package=package_root/package_key
    stage=package_root/(package_key+".stage-"+os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"])
    launcher='@echo off\r\nsetlocal\r\nif defined CUDA_PATH set "PATH=%CUDA_PATH%\\bin;%CUDA_PATH%\\bin\\x64;%PATH%"\r\n"%~dp0roots-rct.exe" %*\r\nexit /b %errorlevel%\r\n'
    try:
        if package.exists():
            if json.loads((package/"binding.json").read_text())!=package_binding or sha(package/"roots-rct.exe")!=package_binding["exe_sha256"]:
                raise RuntimeError("existing package binding mismatch")
            trial_dir=package
        else:
            stage.mkdir();(stage/"weights").mkdir()
            shutil.copyfile(exe,stage/"roots-rct.exe")
            # Link the existing Q4 base when on the same volume; otherwise copy.
            link_or_copy(q4,stage/"base.gguf")
            for i,src,checksum,line in selected:link_or_copy(src,stage/"weights"/f"{i}.rwm")
            manifest(stage/"selection.txt",[line for _,_,_,line in selected])
            sel=stage/"selection.txt"
            lines=[f"RPK1 {mode} {q4.stat().st_size} {qualified_meta['q4_sha256']} {sel.stat().st_size} {sha(sel)} {len(selected)}"]
            for i,src,checksum,_ in selected:lines.append(f"{i} {src.stat().st_size} {checksum}")
            (stage/"package.rct").write_text("\n".join(lines)+"\n",encoding="ascii")
            (stage/"binding.json").write_text(json.dumps(package_binding,sort_keys=True),encoding="utf-8")
            (stage/"run.cmd").write_bytes(launcher.encode("ascii"))
            (stage/"README.txt").write_text(
                "Qualified Spark hybrid: original Q8 GGUF is not required.\n"
                "Run run.cmd --prompt \"Explain why the sky is blue.\" --tokens 96\n"
                "Run run.cmd without arguments for independent interactive prompts.\n"
                "Run run.cmd --speed for resident context reuse and bounded parallel package verification.\n"
                "Run run.cmd --speed-test for a warmed token-parity and 160 TPS measurement.\n"
                "Chat formatting uses the actual model Jinja by default; --raw requests completion.\n"
                "The package requires the installed RTX 5080 CUDA driver/toolkit and MSVC runtime.\n"
                "base.gguf retains the conventional Q4/Q6 tensors on disk; selected payloads are not loaded into VRAM.\n"
                "No model training or teacher model is used at generation time.\n",encoding="utf-8")
            trial_dir=stage
        # Run the actual installed executable, not the probe. Its loader
        # verifies every file, audits native GPU projections, and generates text.
        cuda=os.environ.get("CUDA_PATH")
        if cuda:env["PATH"]=str(pathlib.Path(cuda)/"bin")+os.pathsep+str(pathlib.Path(cuda)/"bin"/"x64")+os.pathsep+env.get("PATH","")
        print(f"rct_exec_test_start=yes mode={mode} matrices={len(selected)} reencoding=no",flush=True)
        run(trial_dir/"roots-rct.exe","--self-test")
        if trial_dir==stage:os.replace(stage,package)
        # Publish the stable launcher only after actual generation succeeds.
        current=package_root/"run-current.cmd"
        tmp=package_root/("run-current-"+os.environ["GITHUB_RUN_ID"]+".tmp")
        try:
            tmp.write_bytes(('@echo off\r\ncall "%~dp0'+package_key+'\\run.cmd" %*\r\nexit /b %errorlevel%\r\n').encode("ascii"))
            os.replace(tmp,current)
        finally:tmp.unlink(missing_ok=True)
        print(f"rct_exec_published=yes mode={mode} executable={package/'roots-rct.exe'} launcher={current} package={package}",flush=True)
        print(f'Run: "{current}" --prompt "Explain why the sky is blue." --tokens 96',flush=True)
    finally:
        if stage.is_dir():shutil.rmtree(stage)

if __name__=="__main__":main()
