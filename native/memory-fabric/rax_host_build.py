"""Resolve and incrementally build the local resident RAX host.

Both CLI and HTTP use this module. Installed/external binaries are not built.
CMake owns dependency tracking; do not infer freshness from one source mtime.
"""
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def _host_name():
    return "roots-rax-host.exe" if os.name == "nt" else "roots-rax-host"


def _build_dirs(root):
    return (root / "build" / "rax-live", root / "build" / "rct")


def _candidates(build):
    return (build / "Release" / _host_name(), build / _host_name())


def resolve_rax_host(explicit=None, root=ROOT):
    if explicit:
        return Path(explicit).resolve()
    builds = _build_dirs(root)
    for build in builds:
        candidates = _candidates(build)
        for path in candidates:
            if path.is_file():
                return path.resolve()
        cache = build / "CMakeCache.txt"
        if cache.is_file():
            # With a configured build, permit a first build of the host.
            text = cache.read_text(encoding="utf-8", errors="replace")
            multi = any(line.startswith("CMAKE_CONFIGURATION_TYPES:") and
                        line.partition("=")[2] for line in text.splitlines())
            return candidates[0 if multi else 1].resolve()
    installed = shutil.which(_host_name())
    if installed:
        return Path(installed).resolve()
    raise ValueError("roots-rax-host not installed; configure build/rax-live or specify --host")


def prepare_rax_host(executable, root=ROOT):
    path = resolve_rax_host(executable, root)
    for build in _build_dirs(root):
        if path not in tuple(p.resolve() for p in _candidates(build)):
            continue
        if not (build / "CMakeCache.txt").is_file():
            raise RuntimeError(f"RAX local build is not configured: {build}; configure it before running")
        cmake = shutil.which("cmake")
        if not cmake:
            raise RuntimeError("cmake is required to refresh the local RAX host")
        print(f"roots_rax_host_build=incremental build_dir={build} target=roots-rax-host", flush=True)
        subprocess.run([cmake, "--build", str(build), "--config", "Release",
                        "--target", "roots-rax-host", "--parallel"], check=True)
        break
    else:
        print(f"roots_rax_host_build=external executable={path}", flush=True)
    if not path.is_file():
        raise RuntimeError(f"RAX executable missing after preparation: {path}")
    print(f"roots_rax_host_executable={path}", flush=True)
    return path
