#!/usr/bin/env python3
"""Cross-platform build and staged distribution; no Python inference."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]

def call(*args):
    subprocess.run([str(x) for x in args], check=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("cpu", "cuda", "vulkan"), default="cpu")
    p.add_argument("--llama-source", type=Path)
    p.add_argument("--tensor-only", action="store_true")
    p.add_argument("--ndk", type=Path)
    p.add_argument("--abi", choices=("arm64-v8a", "x86_64"), default="arm64-v8a")
    p.add_argument("--android-api", type=int, default=28)
    p.add_argument("--ort-root", type=Path)
    p.add_argument("--cuda-architectures", default="86;120")
    p.add_argument("--cuda-profile", choices=("full", "compact"), default="full")
    p.add_argument("--parallel", type=int, default=4)
    p.add_argument("--skip-tests", action="store_true")
    p.add_argument("--generator")
    a = p.parse_args()
    if a.cuda_profile == "compact" and a.backend != "cuda":
        p.error("--cuda-profile compact requires --backend cuda")
    if a.parallel < 1:
        p.error("--parallel must be positive")
    system = platform.system().lower()
    if system not in ("windows", "linux", "darwin"):
        p.error("unsupported host OS")
    arch = {"amd64":"x64","x86_64":"x64","aarch64":"arm64","arm64":"arm64"}.get(platform.machine().lower())
    if not arch:
        p.error("64-bit host required")
    if a.ndk:
        if a.backend == "cuda" or a.tensor_only or a.android_api < 28:
            p.error("Android requires CPU/Vulkan and API >= 28; mobile adapter is included")
        platform_id = "android-" + a.abi
    else:
        platform_id = ("macos" if system == "darwin" else system) + "-" + arch
        if not a.tensor_only and not a.llama_source:
            p.error("desktop generation requires --llama-source; use --tensor-only for the portable tensor SDK")
        if a.backend == "cuda" and system == "darwin":
            p.error("CUDA is unavailable on macOS")
    suffix = platform_id + "-" + a.backend + ("-tensor" if a.tensor_only else "")
    if a.backend == "cuda" and a.cuda_profile == "compact":
        suffix += "-compact"
    build = ROOT / "build" / ("roots-sdk-" + suffix)
    dist = ROOT / "dist" / ("roots-" + suffix)
    dist.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["cmake", "-S", ROOT/"sdk", "-B", build,
           "-DCMAKE_BUILD_TYPE=Release", "-DROOTS_SDK_BACKEND="+{"cpu":"CPU","cuda":"CUDA","vulkan":"Vulkan"}[a.backend],
           "-DROOTS_SDK_MODEL_HOST="+("OFF" if a.tensor_only else "ON"),
           "-DBUILD_TESTING="+("OFF" if a.ndk else "ON")]
    if a.generator:
        cmd += ["-G", a.generator]
    elif system == "windows" and not a.ndk:
        cmd += ["-G", "Visual Studio 17 2022", "-A", "ARM64" if arch=="arm64" else "x64"]
    elif a.ndk:
        cmd += ["-G", "Ninja"]
    if a.llama_source:
        cmd += ["-DROOTS_LLAMA_SOURCE="+str(a.llama_source.resolve(strict=True))]
    if a.backend == "cuda":
        cmd += ["-DCMAKE_CUDA_ARCHITECTURES="+a.cuda_architectures,
                "-DROOTS_SDK_CUDA_PROFILE="+a.cuda_profile]
    if a.ndk:
        toolchain = a.ndk.resolve(strict=True)/"build/cmake/android.toolchain.cmake"
        if not toolchain.is_file():
            p.error("invalid Android NDK")
        cmd += ["-DCMAKE_TOOLCHAIN_FILE="+str(toolchain), "-DANDROID_ABI="+a.abi,
                "-DANDROID_PLATFORM=android-"+str(a.android_api), "-DANDROID_STL=c++_static"]
        if a.ort_root:
            cmd += ["-DROOTS_MOBILE_ORT_ROOT="+str(a.ort_root.resolve(strict=True))]
    call(*cmd)
    call("cmake", "--build", build, "--config", "Release", "--target", "roots-sdk", "--parallel", a.parallel)
    if not a.ndk and not a.skip_tests:
        call("cmake", "--build", build, "--config", "Release", "--target", "roots-sdk-checks", "--parallel", a.parallel)
        call("ctest", "--test-dir", build, "-C", "Release", "--output-on-failure", "--no-tests=error",
             "-R", "^(roots-native-run-cli|roots-sdk-posix-transport|roots-runtime-.*|roots-mixed-contract|roots-intent-contract|roots-tiering-contract|rax-operation-memo|rax-persistent-memo|rax-hierarchical-memo|rax-attention-evaluation|rax-kv-mesh-reference|rax-kv-metadata-persistence|rax-attention-evaluation-gpu|rax-kv-streaming-mesh-gpu|rax-kv-transfer-gpu)$")
    stage = Path(tempfile.mkdtemp(prefix=dist.name+".staging-", dir=dist.parent))
    call("cmake", "--install", build, "--config", "Release", "--component", "Runtime", "--prefix", stage)
    ext = ".exe" if system=="windows" and not a.ndk else ""
    def require(name):
        path = stage/"bin"/(name+ext)
        if not path.is_file():
            raise RuntimeError("missing staged component: "+str(path))
        return path
    runtime = require("roots-runtime-cli")
    if a.ndk:
        require("roots-mobile-api")
        require("roots-mobile-packed-check")
        require("roots-mobile-dma-check")
        print("Android cross-build only: run device checks with adb before release.")
    else:
        cli = require("roots")
        call(runtime, "info")
        call(cli, "--help")
        call(cli, "runtime", "info")
        if not a.tensor_only:
            require("roots-llama")
            if a.backend == "cuda":
                require("roots-rax-host")
                if system == "windows":
                    require("roots-rct")
                    call(cli, "--self-test-native-run")
    # Inventory actual installed files rather than estimating from toolkit
    # archive sizes. A remaining compiler DLL may be a transitive dependency.
    inventory = [{"path":p.relative_to(stage).as_posix(),"bytes":p.stat().st_size}
                 for p in sorted(stage.rglob("*")) if p.is_file()]
    total = sum(f["bytes"] for f in inventory)
    report = {"profile":a.cuda_profile if a.backend == "cuda" else a.backend,
              "cuda_architectures":a.cuda_architectures if a.backend == "cuda" else None,
              "total_bytes_excluding_report":total,"files":inventory}
    (stage/"share/roots/package-size.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print("Package payload: %.2f MiB" % (total / 1048576))
    for f in sorted(inventory,key=lambda f:f["bytes"],reverse=True)[:10]:
        print("  %8.2f MiB  %s" % (f["bytes"]/1048576,f["path"]))
    if a.backend=="cuda" and a.cuda_profile=="compact":
        for f in inventory:
            if Path(f["path"]).name.lower().startswith(("nvrtc","nvjitlink","libnvjitlink")):
                print("Retained compiler dependency (not removed blindly):",f["path"])
    backup = dist.with_name(dist.name+".backup-"+str(os.getpid()))
    if dist.exists():
        if backup.exists():
            raise RuntimeError("backup already exists: "+str(backup))
        dist.rename(backup)
    try:
        stage.rename(dist)
    except BaseException:
        if backup.exists() and not dist.exists():
            backup.rename(dist)
        raise
    print("Roots package:", dist)
    if a.skip_tests:
        print("WARNING: tests skipped; development package only.")

if __name__ == "__main__":
    main()
