"""Locate the prebuilt resident RAX host; never compile from a runner.

The native host still owns runtime RAX executable generation and caching.
"""
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]


def _host_name():
    return "roots-rax-host.exe" if os.name == "nt" else "roots-rax-host"


def _build_dirs(root):
    return (root / "build" / "rax-live", root / "build" / "rct")


def _candidates(build):
    return (build / "Release" / _host_name(), build / _host_name())


def _missing(path, build=None):
    message = f"RAX host executable not found: {path}"
    if build is not None:
        message += f'. Build separately: cmake --build "{build}" --config Release --target roots-rax-host --parallel'
    return FileNotFoundError(message)


def resolve_rax_host(explicit=None, root=ROOT):
    builds = _build_dirs(root)
    if explicit:
        path = Path(explicit).resolve()
        if not path.is_file():
            build = next((b for b in builds if path in tuple(p.resolve() for p in _candidates(b))), None)
            raise _missing(path, build)
        return path
    for build in builds:
        candidates = _candidates(build)
        for path in candidates:
            if path.is_file():
                return path.resolve()
        if (build / "CMakeCache.txt").is_file():
            # A configured primary build without a host must not silently
            # select a potentially obsolete executable from another build.
            raise _missing(candidates[0], build)
    installed = shutil.which(_host_name())
    if installed:
        return Path(installed).resolve(strict=True)
    raise _missing(_candidates(builds[0])[0], builds[0])


def prepare_rax_host(executable, root=ROOT):
    path = resolve_rax_host(executable, root)
    print(f"roots_rax_host_executable={path}", flush=True)
    return path
