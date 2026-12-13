#!/usr/bin/env python3
"""Compile a bounded Roots RFA program to a native host executable."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--gpu", choices=("cuda", "ram"), default="cuda")
    parser.add_argument("--budget-mib", type=int, default=1024)
    parser.add_argument("--force", action="store_true", help="replace an existing output after a successful build")
    args = parser.parse_args()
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
    with tempfile.TemporaryDirectory(prefix="roots-rfc-") as tmp:
        build = Path(tmp)
        bin_dir = build / "bin"
        configure = [
            cmake, "-S", str(here), "-B", str(build),
            "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=OFF",
            "-DROOTS_PROGRAM=" + str(source),
            "-DROOTS_BACKEND=" + args.gpu,
            "-DROOTS_BUDGET_MIB=" + str(args.budget_mib),
            "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY=" + str(bin_dir),
            "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE=" + str(bin_dir),
        ]
        if os.name == "nt" and not os.environ.get("CMAKE_GENERATOR"):
            configure += ["-G", "Visual Studio 17 2022", "-A", "x64"]
        subprocess.run(configure, check=True)
        subprocess.run([cmake, "--build", str(build), "--config", "Release",
                        "--target", "rfc-program"], check=True)
        exe = bin_dir / ("rfc-program.exe" if os.name == "nt" else "rfc-program")
        subprocess.run([str(exe), "--info"], check=True)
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
