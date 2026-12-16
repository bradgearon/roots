"""Owner-local RAX v1 packaging. No embedded native code is executed."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile

HEADER = struct.Struct("<23Q")
DIRECTORY = struct.Struct("<8Q32s32sQ")
MAGIC = int.from_bytes(b"RAXARCH1", "little")
PACKAGE = int.from_bytes(b"RAXPKG01", "little")
PAGE = 4096
DIR_OFFSET = 256
RECIPE_OFFSET = 512
CHUNK = 8 * 1024 * 1024
MAX_OFFSET = (1 << 63) - 1


def checksum(data):
    h = 14695981039346656037
    for b in data:
        h = ((h ^ b) * 1099511628211) & ((1 << 64) - 1)
    return h or 1


def align(n):
    return (n + PAGE - 1) & ~(PAGE - 1)


@contextlib.contextmanager
def closed_archive(path):
    # A package must be copied from a stopped writer. Share mode zero
    # on Windows also rejects the native archive's active writer handle.
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        import msvcrt
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        create = kernel.CreateFileW
        create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                           wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        create.restype = wintypes.HANDLE
        handle = create(str(path), 0x80000000, 0, None, 3, 0x80, None)
        if handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        except Exception:
            kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel.CloseHandle(handle)
            raise
        with os.fdopen(fd, "rb") as f:
            yield f
    else:
        import fcntl
        with open(path, "rb") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield f


def read_header(f):
    f.seek(0)
    raw = f.read(HEADER.size)
    if len(raw) != HEADER.size:
        raise ValueError("truncated RAX header")
    h = HEADER.unpack(raw)
    if h[0] != MAGIC or h[1] != 1 or h[-1] != checksum(raw[:-8]):
        raise ValueError("invalid RAX header")
    records, stride, kv, profile = h[2:6]
    if (records and not 4 <= stride <= 64 * 1024 * 1024) or profile > 64 * 1024 * 1024:
        raise ValueError("invalid RAX record geometry")
    offsets = [PAGE]
    offsets.append(align(offsets[-1] + records * 8))
    offsets.append(align(offsets[-1] + records * stride))
    offsets.append(align(offsets[-1] + 48 + profile))
    offsets.append(align(offsets[-1] + 48 + profile))
    offsets.append(align(offsets[-1] + 24 + kv))
    offsets.append(offsets[-1] + 24 + kv)
    if list(h[6:13]) != offsets or not 0 < h[13] <= MAX_OFFSET or align(h[12]) + h[13] > MAX_OFFSET:
        raise ValueError("invalid RAX section addresses")
    identity = raw[14 * 8:22 * 8].decode("ascii")
    if not re.fullmatch("[0-9a-f]{64}", identity):
        raise ValueError("package requires a model compatibility identity")
    return h, identity


def validate_recipe(r):
    numeric = {"gpu_layers": (1, 256), "context": (128, 131072),
               "threads": (1, 128), "threads_batch": (1, 128),
               "operation_memo_mib": (0, 1 << 31), "prompt_memo_mib": (0, 1 << 31)}
    switches = {"prediction", "native_cache", "native_fusion"}
    if not isinstance(r, dict) or set(r) != set(numeric) | switches | {"selection"}:
        raise ValueError("invalid package launch recipe")
    if not isinstance(r["selection"], str) or not re.fullmatch(
            r"(?:gpu|[0-9]+(?:-[0-9]+)?(?:,[0-9]+(?:-[0-9]+)?)*)@(?:auto|[0-9]+)\+(?:elastic\+workers|workers\+elastic|elastic|workers|compact)",
            r["selection"]):
        raise ValueError("invalid selection")
    for k, (lo, hi) in numeric.items():
        if type(r[k]) is not int or not lo <= r[k] <= hi:
            raise ValueError("invalid recipe field: " + k)
    for k in switches:
        if type(r[k]) is not bool:
            raise ValueError("invalid recipe switch: " + k)
    return r


def inspect(f):
    h, identity = read_header(f)
    f.seek(0, os.SEEK_END)
    size = f.tell()
    if size <= h[12]:
        return h, identity, None, None
    f.seek(DIR_OFFSET)
    raw = f.read(DIRECTORY.size)
    if len(raw) != DIRECTORY.size:
        raise ValueError("truncated package directory")
    p = DIRECTORY.unpack(raw)
    if (p[:3] != (PACKAGE, 1, 2) or p[3] != align(h[12]) or p[4] != h[13]
            or p[5] != RECIPE_OFFSET or not 0 < p[6] <= PAGE - RECIPE_OFFSET
            or p[7] or p[-1] != checksum(raw[:-8]) or p[3] + p[4] != size):
        raise ValueError("invalid package directory")
    f.seek(p[5])
    recipe = f.read(p[6])
    if hashlib.sha256(recipe).digest() != p[9]:
        raise ValueError("recipe digest mismatch")
    r = validate_recipe(json.loads(recipe))
    f.seek(p[3])
    if f.read(4) != b"GGUF":
        raise ValueError("embedded source is not GGUF")
    return h, identity, p, r


def transfer(src, dst, count, digest=None, sparse=False):
    while count:
        data = src.read(min(CHUNK, count))
        if not data:
            raise ValueError("unexpected end of source")
        if digest is not None:
            digest.update(data)
        if sparse and data.count(0) == len(data):
            dst.seek(len(data), os.SEEK_CUR)
        else:
            dst.write(data)
        count -= len(data)


def mark_sparse(f):
    if os.name != "nt":
        return
    import ctypes
    import msvcrt
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    ioctl = kernel.DeviceIoControl
    ioctl.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                      wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
    ioctl.restype = wintypes.BOOL
    done = wintypes.DWORD()
    # Unsupported file systems may allocate the full logical extent.
    ioctl(msvcrt.get_osfhandle(f.fileno()), 0x900c4, None, 0, None, 0, ctypes.byref(done), None)


def pack(cache, gguf, output, recipe):
    validate_recipe(recipe)
    if output.exists() or output.resolve() in (cache.resolve(), gguf.resolve()):
        raise ValueError("output must be a new file")
    recipe_bytes = json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if len(recipe_bytes) > PAGE - RECIPE_OFFSET:
        raise ValueError("launch recipe exceeds header page")
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with closed_archive(cache) as src, open(gguf, "rb") as weights:
            h, identity, p, _ = inspect(src)
            if p is not None:
                raise ValueError("source archive is already packaged")
            if os.fstat(weights.fileno()).st_size != h[13] or weights.read(4) != b"GGUF":
                raise ValueError("source GGUF does not match package size/signature")
            if recipe["prompt_memo_mib"] * 1024 * 1024 != h[4]:
                raise ValueError("prompt memo budget does not match archive")
            # Exact model/recipe compatibility is checked by the native
            # host on open; size alone is not a model identity check.
            with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".rax-pack-", delete=False) as dst:
                tmp = Path(dst.name)
                mark_sparse(dst)
                src.seek(0)
                transfer(src, dst, os.fstat(src.fileno()).st_size, sparse=True)
                at = align(h[12])
                dst.seek(at)
                weights.seek(0)
                digest = hashlib.sha256()
                transfer(weights, dst, h[13], digest)
                raw = DIRECTORY.pack(PACKAGE, 1, 2, at, h[13], RECIPE_OFFSET,
                                     len(recipe_bytes), 0, digest.digest(),
                                     hashlib.sha256(recipe_bytes).digest(), 0)
                raw = raw[:-8] + struct.pack("<Q", checksum(raw[:-8]))
                dst.seek(DIR_OFFSET)
                dst.write(raw)
                dst.seek(RECIPE_OFFSET)
                dst.write(recipe_bytes)
                dst.flush()
                os.fsync(dst.fileno())
        # Publish without replacing an existing owner archive.
        if os.name == "nt":
            os.rename(tmp, output)
        else:
            os.link(tmp, output)
            tmp.unlink()
        tmp = None
        print(json.dumps({"archive": str(output), "compatibility": identity,
                          "source_offset": at, "source_bytes": h[13]}))
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def stage(package, destination):
    with closed_archive(package) as f:
        h, identity, p, recipe = inspect(f)
        if p is None:
            raise ValueError("archive has no embedded GGUF")
        digest = hashlib.sha256()
        f.seek(p[3])
        with open(destination, "xb") as dst:
            transfer(f, dst, p[4], digest)
        if digest.digest() != p[8]:
            destination.unlink()
            raise ValueError("embedded GGUF digest mismatch")
    return recipe


def run(package, exe, port, staging_dir):
    if os.name != "nt":
        raise ValueError("the retained model host currently requires Windows")
    repo = Path(__file__).resolve().parents[2]
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if not shell:
        raise ValueError("PowerShell is required for the trusted local API launcher")
    with tempfile.TemporaryDirectory(prefix="rax-source-", dir=staging_dir) as work:
        staged = Path(work) / "model.gguf"
        recipe = stage(package, staged)
        env = os.environ.copy()
        env["ROOTS_RAX_PERSIST_ARCHIVE"] = str(package.resolve())
        env["ROOTS_RAX_OPERATION_MEMO_MIB"] = str(recipe["operation_memo_mib"])
        env["ROOTS_RAX_PROMPT_MEMO_MIB"] = str(recipe["prompt_memo_mib"])
        env["ROOTS_RAX_CROSS_LAYER_PREDICT"] = str(int(recipe["prediction"]))
        env["ROOTS_RAX_NATIVE_CACHE"] = str(int(recipe["native_cache"]))
        env["ROOTS_RAX_NATIVE_FUSION"] = str(int(recipe["native_fusion"]))
        cmd = [shell, "-NoProfile", "-File", str(repo / "scripts/Start-RaxModelApi.ps1"),
               "-Model", str(staged), "-HostExe", str(exe.resolve(strict=True)),
               "-Selection", recipe["selection"], "-GpuLayers", str(recipe["gpu_layers"]),
               "-ContextSize", str(recipe["context"]), "-Threads", str(recipe["threads"]),
               "-ThreadsBatch", str(recipe["threads_batch"]), "-Port", str(port),
               "-Python", sys.executable]
        # Ctrl+C goes to the existing launcher; wait for native drain before
        # releasing the staging directory.
        with subprocess.Popen(cmd, env=env) as child:
            while True:
                try:
                    return child.wait()
                except KeyboardInterrupt:
                    if child.poll() is not None:
                        return child.returncode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    info = sub.add_parser("inspect")
    info.add_argument("archive", type=Path)
    build = sub.add_parser("pack")
    build.add_argument("--cache", required=True, type=Path)
    build.add_argument("--gguf", required=True, type=Path)
    build.add_argument("--output", required=True, type=Path)
    build.add_argument("--recipe", required=True, type=Path)
    launch = sub.add_parser("run")
    launch.add_argument("archive", type=Path)
    launch.add_argument("--exe", type=Path, required=True)
    launch.add_argument("--port", type=int, default=18083)
    launch.add_argument("--staging-dir", type=Path)
    args = p.parse_args()
    if args.action == "inspect":
        with closed_archive(args.archive) as f:
            h, identity, package, recipe = inspect(f)
        print(json.dumps({"compatibility": identity, "operation_slots": h[2],
                          "record_bytes": h[3], "kv_budget_bytes": h[4],
                          "mutable_bound": h[12], "source_bytes": h[13],
                          "embedded_gguf_offset": package[3] if package else None,
                          "recipe": recipe}, indent=2))
    elif args.action == "pack":
        pack(args.cache, args.gguf, args.output, json.loads(args.recipe.read_text(encoding="utf-8-sig")))
    else:
        if not 1024 <= args.port <= 65535:
            raise ValueError("invalid API port")
        return run(args.archive, args.exe, args.port, args.staging_dir)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, struct.error) as e:
        sys.exit("RAX package: " + str(e))
