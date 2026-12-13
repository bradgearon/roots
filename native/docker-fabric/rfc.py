#!/usr/bin/env python3
"""Compile a bounded Roots RFA program to a native host executable."""
import argparse
import os
from pathlib import Path
import shutil
import re
import sys
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--gpu", choices=("cuda", "ram"), default="cuda")
    parser.add_argument("--budget-mib", type=int, default=1024)
    parser.add_argument("-O", type=int, choices=range(4), default=3, help="0 retains affine instructions; 1..3 pre-fold, also sets ptxas optimization")
    parser.add_argument("--embed-cubin", action="store_true")
    parser.add_argument("--arch", help="comma-separated CUDA targets, e.g. sm_120,sm_86")
    parser.add_argument("--ptxas", type=Path, help="explicit path to CUDA ptxas")
    portability = parser.add_mutually_exclusive_group()
    portability.add_argument("--portable", dest="portable", action="store_true", default=True)
    portability.add_argument("--no-portable", dest="portable", action="store_false")
    parser.add_argument("--emit-ptx", type=Path, help="export portable module PTX into a directory")
    parser.add_argument("--emit-plan", type=Path, help="export generated C++ execution plan")
    parser.add_argument("--force", action="store_true", help="replace an existing output after a successful build")
    args = parser.parse_args()
    if args.embed_cubin:
        if args.gpu != "cuda":
            parser.error("CUBIN embedding requires --gpu cuda")
        args.arch = args.arch or "sm_120,sm_86"
        arches = args.arch.split(",")
        if len(arches) != len(set(arches)) or not all(re.fullmatch(r"sm_[0-9]{2,3}", a) for a in arches):
            parser.error("invalid or duplicate CUDA architecture")
    elif args.arch or args.ptxas or not args.portable:
        parser.error("--arch, --ptxas and --no-portable require --embed-cubin")
    source = args.source.resolve(strict=True)
    output = args.output.resolve()
    if not source.is_file() or source == output:
        parser.error("source must be a file distinct from output")
    if os.name == "nt" and output.suffix.lower() != ".exe":
        parser.error("Windows output must end in .exe")
    if not 1 <= args.budget_mib <= 4096:
        parser.error("budget must be 1..4096 MiB")
    if output.exists() and not args.force:
        parser.error("output already exists; use --force to replace it")
    cmake = shutil.which("cmake")
    if not cmake:
        parser.error("CMake is required to build the executable")
    here = Path(__file__).resolve().parent
    if args.emit_plan and args.emit_plan.resolve() in (source, output):
        parser.error("--emit-plan must differ from source and executable output")
    with tempfile.TemporaryDirectory(prefix="roots-rfc-") as tmp:
        build = Path(tmp)
        bin_dir = build / "bin"
        configure = [
            cmake, "-S", str(here), "-B", str(build),
            "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=OFF",
            "-DROOTS_PROGRAM=" + str(source),
            "-DROOTS_BACKEND=" + args.gpu,
            "-DROOTS_OPT=" + str(args.O),
            "-DROOTS_CUBIN_ARCH=" + (args.arch or ""),
            "-DROOTS_CUBIN_PORTABLE=" + ("ON" if args.portable else "OFF"),
            "-DROOTS_BUDGET_MIB=" + str(args.budget_mib),
            "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY=" + str(bin_dir),
            "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE=" + str(bin_dir),
        ]
        if args.ptxas:
            configure.append("-DROOTS_PTXAS=" + str(args.ptxas.resolve(strict=True)))
        if os.name == "nt" and not os.environ.get("CMAKE_GENERATOR"):
            configure += ["-G", "Visual Studio 17 2022", "-A", "x64"]
        subprocess.run(configure, check=True)
        subprocess.run([cmake, "--build", str(build), "--config", "Release",
                        "--target", "rfc-program"], check=True)
        exe = bin_dir / ("rfc-program.exe" if os.name == "nt" else "rfc-program")
        subprocess.run([str(exe), "--info"], check=True)
        if args.emit_plan:
            args.emit_plan.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(build / "rfc-embedded-plan.h", args.emit_plan)
        if args.emit_ptx:
            extract = [sys.executable, str(here / "embed-cubin.py"),
                       "--provider-dir", str(here.parent / "linux-fabric-pager"),
                       "--emit-ptx", str(args.emit_ptx.resolve()), "--opt", str(args.O)]
            if args.embed_cubin:
                extract += ["--manifest", str(build / "rfc-specializations.txt")]
            subprocess.run(extract, check=True)
        output.parent.mkdir(parents=True, exist_ok=True)
        # Stage on the destination filesystem; never replace output with a
        # failed or partially copied build.
        fd, temporary = tempfile.mkstemp(prefix=".rfc-", dir=output.parent)
        os.close(fd)
        try:
            shutil.copy2(exe, temporary)
            if args.force:
                os.replace(temporary, output)
            else:
                os.link(temporary, output)  # atomic no-clobber publication
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    print("Executable:", output)


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit("rfc: " + str(exc))
