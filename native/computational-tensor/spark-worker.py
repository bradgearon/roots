"""Owner-only local Spark calibration and full-decoder quality probe."""
import os
import pathlib
import shutil
import subprocess
import sys

def main():
    if sys.platform!="win32" or os.environ.get("RUNNER_NAME","").upper()!="GRASSHOPPAH":
        raise SystemExit("unauthorized worker")
    root=pathlib.Path(os.environ["GITHUB_WORKSPACE"])
    local=pathlib.Path(sys.argv[1])
    build=pathlib.Path(os.environ["RUNNER_WORKSPACE"])/"roots-llama-worker-build"
    upstream=pathlib.Path(os.environ.get("ROOTS_LLAMA_SOURCE") or r"U:\llama-roots-stock")
    spark=pathlib.Path(os.environ.get("ROOTS_LLAMA_SPARK") or r"R:\models\llm\Spark-X2.6-4B-Q8_0.gguf")
    if not spark.is_file() or not (upstream/"include"/"llama.h").is_file():
        raise SystemExit("local Spark or pinned source not visible")
    env=dict(os.environ)
    n=int(env.get("GIT_CONFIG_COUNT","0"))
    env.update({f"GIT_CONFIG_KEY_{n}":"safe.directory",f"GIT_CONFIG_VALUE_{n}":upstream.resolve().as_posix(),
                "GIT_CONFIG_COUNT":str(n+1)})
    cmake=shutil.which("cmake") or r"C:\Program Files\CMake\bin\cmake.exe"
    def run(*args): subprocess.run([str(x) for x in args],cwd=root,env=env,check=True)
    run(cmake,"-S",root/"native/roots-llama","-B",build,"-G","Visual Studio 17 2022","-A","x64",
        f"-DROOTS_LLAMA_SOURCE={upstream}","-DROOTS_LLAMA_CUDA=ON","-DROOTS_LLAMA_VMM=ON",
        "-DROOTS_LLAMA_LIVE_GRAPH=ON","-DCMAKE_CUDA_ARCHITECTURES=120","-DROOTS_LLAMA_RCT_PROBE=ON")
    run(cmake,"--build",build,"--config","Release","--target","rct-spark-probe","rct-layer-probe","--parallel","6")
    exe=build/"Release"/"rct-spark-probe.exe"
    fixture=local/"spark-matrix.bin";acts=local/"rct-activations.bin";packed=local/"rct-refined.bin"
    base=local/"rct-uncalibrated.bin"
    try:
        run(exe,"capture",spark,fixture,acts)
        run(local/"Release"/"rct-refine-bench.exe",fixture,base)
        run(local/"Release"/"rct-refine-bench.exe",fixture,packed,"--calibration",acts)
        run(exe,"compare",spark,fixture,base,"uncalibrated")
        run(exe,"compare",spark,fixture,packed,"hessian")
        layer=local/"rct-layer0"
        layer_exe=build/"Release"/"rct-layer-probe.exe"
        try:
            run(sys.executable,root/"native/computational-tensor/spark-fixture.py","--layer",spark,layer)
            run(layer_exe,"capture",spark,layer)
            run(layer_exe,"encode",layer)
            run(layer_exe,"compare",spark,layer,"budget")
            run(layer_exe,"compare",spark,layer,"quality")
            run(layer_exe,"feedback",layer)
            run(layer_exe,"compare",spark,layer,"feedback")
            run(layer_exe,"closed-loop",spark,layer)
            run(layer_exe,"compare",spark,layer,"closed")
            run(layer_exe,"compare-expanded",spark,layer,"feedback")
            run(layer_exe,"compare-expanded",spark,layer,"closed")
            run(layer_exe,"mixed",layer)
            run(layer_exe,"compare-expanded",spark,layer,"mixed")
            gate=(layer/"ffn-activation.txt").read_text().strip()
            if gate=="unsupported":
                print("rff1_skipped=yes reason=unsupported_observed_gate_graph",flush=True)
            else:
                for tier in ("closed","mixed"):
                    archive=layer/(tier+".rff1")
                    run(layer_exe,"pack",layer,tier,archive)
                    run(local/"Release"/"rct-ffn-executable.exe",archive,layer/"a-0-0-0.bin")
                    run(layer_exe,"compare-native",spark,layer,tier)
            # Optional explicit model or bounded discovery in the known local
            # model directory. Never download weights or load a huge model.
            import importlib.util
            spec=importlib.util.spec_from_file_location("rct_fixture",root/"native/computational-tensor/spark-fixture.py")
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            explicit=os.environ.get("ROOTS_LLAMA_MOE")
            paths=[pathlib.Path(explicit)] if explicit else [spark]+sorted(spark.parent.glob("*.gguf"))[:64]
            selected=None
            for p in paths:
                try:
                    if not p.is_file() or p.stat().st_size>10*1024**3:continue
                    _,_,_,meta=module.catalog(p)
                    arch=meta.get("general.architecture","")
                    if meta.get(arch+".expert_count",0)>1 and meta.get("split.count",1)==1:
                        selected=p;break
                except (OSError,ValueError,UnicodeError):continue
            if selected:
                trace=layer/"routes.txt"
                run(layer_exe,"routes",selected,trace)
                if trace.is_file():run(sys.executable,root/"native/computational-tensor/route-policy.py",trace)
                else:raise RuntimeError("selected MoE did not produce an actual trace")
            else:
                print("rct_router_capture_skipped=yes reason=no_eligible_local_single_file_moe_under_10GiB",flush=True)
        finally:
            if layer.is_dir():shutil.rmtree(layer)
    finally:
        base.unlink(missing_ok=True)
        acts.unlink(missing_ok=True)
if __name__=="__main__":main()
