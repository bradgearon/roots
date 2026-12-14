"""Bounded chat-calibrated compression expansion.
Keep the actual-answer qualified 12-matrix package untouched. Encode only
the next eight dense candidates, screen eight then four if necessary, and
publish a smaller package only after free-running quality and speed gates.
No automatic retry for build/runtime failures."""
import concurrent.futures
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

from executable_worker_helpers import sha, link_or_copy, manifest

def main():
    if sys.platform!="win32" or os.environ.get("RUNNER_NAME","").upper()!="GRASSHOPPAH":
        raise SystemExit("unauthorized worker")
    root=pathlib.Path(os.environ["GITHUB_WORKSPACE"]);workspace=pathlib.Path(os.environ["RUNNER_WORKSPACE"])
    build=workspace/"roots-llama-worker-build";source=root/"native/computational-tensor"
    upstream=pathlib.Path(os.environ.get("ROOTS_LLAMA_SOURCE") or r"U:\llama-roots-stock")
    model=pathlib.Path(os.environ.get("ROOTS_LLAMA_SPARK") or r"R:\models\llm\Spark-X2.6-4B-Q8_0.gguf")
    if not model.is_file() or not (upstream/"include"/"llama.h").is_file():raise RuntimeError("local source unavailable")
    env=dict(os.environ);n=int(env.get("GIT_CONFIG_COUNT","0"))
    env.update({f"GIT_CONFIG_KEY_{n}":"safe.directory",f"GIT_CONFIG_VALUE_{n}":upstream.resolve().as_posix(),"GIT_CONFIG_COUNT":str(n+1)})
    if env.get("CUDA_PATH"):
        cuda=pathlib.Path(env["CUDA_PATH"]);env["PATH"]=str(cuda/"bin")+os.pathsep+str(cuda/"bin"/"x64")+os.pathsep+env.get("PATH","")
    cmake=shutil.which("cmake") or r"C:\Program Files\CMake\bin\cmake.exe"
    def run(*args):
        subprocess.run([str(x) for x in args],cwd=root,env=env,check=True)
    def measure(*args):
        p=subprocess.run([str(x) for x in args],cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
            encoding="utf-8",errors="replace")
        print(p.stdout,flush=True)
        return p
    profile={"profile":"whole-model-5bit-2res-feedback2-v1","model_sha256":sha(model),
        "engine":"8642541b255bfb5dc39cd351a178be09013a55d6",
        "source":{n:sha(source/n) for n in ("whole-model-probe.cpp","whole-matrix.h","spark-fixture.py","spark-probe.cpp",
        "row-feedback.h","refine-bench.cpp","refine-format.h","ffn-executable.h","rcp-rvq-assembly.h","resident-graph.h")}}
    old=b'ffn_require(s.bits==5&&s.corrections==2,"RWM1 preferred rate");'
    new=b'ffn_require(s.bits==5&&(s.corrections==2||s.corrections==64),"RWM1 preferred rate");'
    header=(source/"whole-matrix.h").read_bytes()
    if header.count(new)!=1:raise RuntimeError("unexpected RWM1 validation source")
    profile["source"]["whole-matrix.h"]=hashlib.sha256(header.replace(new,old)).hexdigest()
    profile["source"]["rcp_codec"]=sha(root/"native/memory-fabric/transfer-compression/compression-assembly.h")
    key=hashlib.sha256(json.dumps(profile,sort_keys=True).encode()).hexdigest()[:24]
    cache=workspace/"roots-rct-whole-v1"/key
    if json.loads((cache/"profile.json").read_text())!=profile:raise RuntimeError("sparse cache binding")
    rank=source/"spark-quality-rank.txt"
    quality=workspace/"roots-rct-quality-v1"/key
    q4_meta=json.loads((quality/"selected-hybrid.json").read_text())
    if q4_meta["rwm_profile"]!=profile or q4_meta["rank_sha256"]!=sha(rank):raise RuntimeError("ranking source binding")
    package_root=model.parent/"roots-rct"/"Spark-X2.6-4B-hybrid"
    current=package_root/"run-current.cmd";original_launcher=current.read_bytes()
    match=re.search(r'call "%~dp0([0-9a-f]{20})\\run\.cmd" %\*',original_launcher.decode("ascii"),re.I)
    if not match:raise RuntimeError("current launcher invalid")
    baseline=package_root/match.group(1)
    base_manifest=(baseline/"package.rct").read_text().splitlines()
    h=base_manifest[0].split()
    if len(h)!=7 or h[0] not in ("RPK1","RPK2") or h[1]!="fused-direct" or h[6]!="12" or len(base_manifest)<13:
        raise RuntimeError("expected previously qualified 12-matrix fused-direct package")
    # The loading worker has already published RPK2. Retain its exact
    # base-block integrity table when replacing only the selected matrices.
    archive_rows=base_manifest[1:13];block_rows=base_manifest[13:]
    if h[0]=="RPK2":
        if not block_rows:raise RuntimeError("missing RPK2 block table")
        block,blocks=map(int,block_rows[0].split())
        if not 1024**2<=block<=32*1024**2 or block&(block-1) or blocks!=(int(h[2])+block-1)//block or blocks>16384 or len(block_rows)!=blocks+1:
            raise RuntimeError("RPK2 block table geometry")
        if any(not re.fullmatch(r"[0-9a-f]{64}",value) for value in block_rows[1:]):
            raise RuntimeError("RPK2 block digest")
    elif block_rows:raise RuntimeError("unexpected RPK1 trailing data")
    if h[3]!=q4_meta["q4_sha256"] or sha(baseline/"base.gguf")!=h[3]:raise RuntimeError("base model binding")
    sel=baseline/"selection.txt"
    if sha(sel)!=h[5] or sel.stat().st_size!=int(h[4]):raise RuntimeError("baseline selection binding")
    existing=sel.read_text().splitlines()
    if existing[0]!="RWC1 12" or len(existing)!=13:raise RuntimeError("baseline selected catalog")
    fixed=existing[1:];catalog=(cache/"selected.txt").read_text().splitlines()
    if catalog[0]!="RWC1 217" or len(catalog)!=218:raise RuntimeError("sparse catalog binding")
    records={line.split()[-1]:line for line in catalog[1:]}
    ordered=[line.split()[0] for line in rank.read_text().splitlines()]
    fixed_names=[line.split()[-1] for line in fixed]
    if fixed_names!=ordered[:12] or any(records[n]!=line for n,line in zip(fixed_names,fixed)):
        raise RuntimeError("unexpected baseline ranking")
    upgrades=ordered[12:20]
    if len(upgrades)!=8 or len(set(fixed_names+upgrades))!=20:raise RuntimeError("candidate extent")
    for line,record in zip(fixed,archive_rows):
        i,nbytes,digest=record.split();p=baseline/"weights"/f"{i}.rwm"
        if i!=line.split()[0] or p.stat().st_size!=int(nbytes) or sha(p)!=digest:raise RuntimeError("baseline archive binding")
    for name in upgrades:
        i=int(records[name].split()[0]);p=cache/f"{i}.rwm"
        if (cache/f"{i}.sha256").read_text().strip()!=sha(p):raise RuntimeError("sparse candidate archive corrupted")
    run(cmake,"-S",root/"native/roots-llama","-B",build,"-G","Visual Studio 17 2022","-A","x64",
        f"-DROOTS_LLAMA_SOURCE={upstream}","-DROOTS_LLAMA_CUDA=ON","-DROOTS_LLAMA_VMM=ON",
        "-DROOTS_LLAMA_LIVE_GRAPH=ON","-DCMAKE_CUDA_ARCHITECTURES=120","-DROOTS_LLAMA_RCT_PROBE=ON")
    run(cmake,"--build",build,"--config","Release","--target","rct-generation-check","rct-quality-probe","--parallel","6")
    check=build/"Release"/"rct-generation-check.exe";encoder=build/"Release"/"rct-quality-probe.exe"
    def suite(package):
        p=measure(check,"--suite",package)
        p.check_returncode()
        rows=[line for line in p.stdout.splitlines() if line.startswith("rct_chat_suite=yes ")]
        if len(rows)!=1:raise RuntimeError("missing suite result")
        return dict(field.split("=",1) for field in rows[0].split())
    control=suite(baseline)
    if int(control["matrices"])!=12:raise RuntimeError("baseline suite binding")
    if control["quality_qualified"]!="yes" or int(control["measured_decode_tokens"])<24:
        print("rct_chat_expand_completed=yes new_profile=no reason=baseline_suite_not_qualified original_launcher_preserved=yes",flush=True);return
    old_tps=float(control["decode_tps"])
    if old_tps<=0:raise RuntimeError("invalid baseline speed")
    floor=max(160.0,old_tps*.90) if old_tps>=160 else old_tps*.95
    binding={"sparse_profile":profile,"baseline_manifest":sha(baseline/"package.rct"),
        "ranking":sha(rank),"encoder":sha(source/"dense-residual.h"),"capture":sha(source/"generation-check.cpp"),
        "template":sha(source/"native-chat-template.h"),"runtime":sha(source/"bridge-gpu.cu"),
        "executable":sha(baseline/"roots-rct.exe"),"candidates":upgrades}
    dest=workspace/"roots-rct-chat-expand-v1"/hashlib.sha256(json.dumps(binding,sort_keys=True).encode()).hexdigest()[:24]
    dest.mkdir(parents=True,exist_ok=True)
    def verified(i):
        try:return (dest/f"{i}.sha256").read_text().strip()==sha(dest/f"{i}.rwm")
        except OSError:return False
    with tempfile.TemporaryDirectory(prefix="roots-rct-chat-expand-",dir=os.environ["RUNNER_TEMP"]) as t:
        temp=pathlib.Path(t)
        missing=[name for name in upgrades if not verified(int(records[name].split()[0]))]
        print(f"rct_chat_expand_plan=yes baseline_matrices=12 additional_matrices=8 encode_count={len(missing)} speed_floor_tps={floor:.3f}",flush=True)
        if missing:
            candidate=temp/"candidates.txt";manifest(candidate,[records[name] for name in missing])
            run(check,"--capture-chat",model,candidate,temp)
            captured=(temp/"selected.txt").read_text().splitlines()
            if captured[0]!=f"RWC1 {len(missing)}" or set(captured[1:])!={records[name] for name in missing}:
                raise RuntimeError("chat capture catalog mismatch")
            def encode(name):
                i=int(records[name].split()[0]);out=temp/f"{i}.rwm"
                run(encoder,"dense-encode",model,temp/"selected.txt",i,temp,cache/f"{i}.rwm",out)
                checksum=sha(out);tmp=dest/f"{i}.rwm.tmp";ht=dest/f"{i}.sha256.tmp"
                shutil.copyfile(out,tmp);ht.write_text(checksum,encoding="ascii")
                os.replace(tmp,dest/f"{i}.rwm");os.replace(ht,dest/f"{i}.sha256")
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(4,len(missing))) as pool:
                for f in concurrent.futures.as_completed([pool.submit(encode,name) for name in missing]):f.result()
        for name in upgrades:
            if not verified(int(records[name].split()[0])):raise RuntimeError("candidate archive corrupted")
        # Try the larger group first; only a measured quality/speed rejection
        # triggers the smaller group. Runtime failure stops immediately.
        for count in (8,4):
            added=[records[name] for name in upgrades[:count]]
            images=[]
            for k,line in enumerate(fixed+added):
                i=int(line.split()[0]);p=(baseline/"weights" if k<12 else dest)/f"{i}.rwm"
                images.append((i,p,p.stat().st_size,sha(p)))
            pkg_binding={"expansion":binding,"count":count,"images":[(i,n,h) for i,_,n,h in images]}
            pkg_key=hashlib.sha256(json.dumps(pkg_binding,sort_keys=True).encode()).hexdigest()[:20]
            package=package_root/pkg_key
            stage=package_root/(pkg_key+".stage-"+os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"])
            try:
                if package.exists():
                    if json.loads((package/"binding.json").read_text())!=json.loads(json.dumps(pkg_binding)):
                        raise RuntimeError("existing candidate binding")
                    trial=package
                else:
                    stage.mkdir();(stage/"weights").mkdir()
                    link_or_copy(baseline/"base.gguf",stage/"base.gguf")
                    shutil.copyfile(baseline/"roots-rct.exe",stage/"roots-rct.exe")
                    shutil.copyfile(baseline/"run.cmd",stage/"run.cmd")
                    for i,p,_,_ in images:link_or_copy(p,stage/"weights"/f"{i}.rwm")
                    selection=stage/"selection.txt";manifest(selection,fixed+added)
                    rows=[f"{h[0]} fused-direct {h[2]} {h[3]} {selection.stat().st_size} {sha(selection)} {12+count}"]
                    rows += [f"{i} {nbytes} {digest}" for i,_,nbytes,digest in images]
                    rows += block_rows
                    (stage/"package.rct").write_text("\n".join(rows)+"\n",encoding="ascii")
                    (stage/"binding.json").write_text(json.dumps(pkg_binding,sort_keys=True),encoding="utf-8")
                    (stage/"README.txt").write_text("Chat-qualified Spark hybrid expansion. Run run.cmd --speed for interactive prompts. Original Q8 not required. Q4 base payloads remain on disk. Preserves the baseline package loading format.\n",encoding="utf-8")
                    trial=stage
                score=suite(trial)
                if int(score["matrices"])!=12+count:raise RuntimeError("candidate suite binding")
                ok=(score["quality_qualified"]=="yes" and int(score["measured_decode_tokens"])>=24
                    and float(score["decode_tps"])>=floor and int(score["logical_weight_bytes"])<int(control["logical_weight_bytes"]))
                print(f"rct_chat_expand_screen=yes matrices={12+count} accepted={'yes' if ok else 'no'} baseline_tps={old_tps:.3f} candidate_tps={score['decode_tps']} baseline_bytes={control['logical_weight_bytes']} candidate_bytes={score['logical_weight_bytes']}",flush=True)
                if not ok:continue
                smoke=measure(trial/"roots-rct.exe","--self-test")
                if smoke.returncode:
                    if "rct_exec_functional_gate=yes" in smoke.stdout and "quality_qualified=no" in smoke.stdout:
                        print(f"rct_chat_expand_original_gate_failed=yes matrices={12+count}",flush=True);continue
                    smoke.check_returncode()
                if "rct_exec_functional_gate=yes passed=3 total=3 quality_qualified=yes" not in smoke.stdout:
                    raise RuntimeError("actual executable acceptance evidence missing")
                if current.read_bytes()!=original_launcher:raise RuntimeError("launcher advanced concurrently; refusing overwrite")
                if trial==stage:os.replace(stage,package)
                tmp=package_root/("run-current-"+os.environ["GITHUB_RUN_ID"]+".tmp")
                try:
                    tmp.write_bytes(('@echo off\r\ncall "%~dp0'+pkg_key+'\\run.cmd" %*\r\nexit /b %errorlevel%\r\n').encode("ascii"))
                    os.replace(tmp,current)
                finally:tmp.unlink(missing_ok=True)
                print(f"rct_chat_expand_published=yes matrices={12+count} logical_weight_bytes={score['logical_weight_bytes']} decode_tps={score['decode_tps']} package={package} launcher={current}",flush=True)
                return
            finally:
                if stage.is_dir():shutil.rmtree(stage)
        print("rct_chat_expand_completed=yes new_profile=no reason=quality_or_speed_gate original_launcher_preserved=yes",flush=True)

if __name__=="__main__":main()
