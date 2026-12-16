"""Round-trip synthetic archive packaging; no GPU or real GGUF required."""
import importlib.util
from pathlib import Path
import struct
import tempfile

spec = importlib.util.spec_from_file_location("rax_package", Path(__file__).with_name("rax-package.py"))
pkg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pkg)


def require(ok):
    if not ok:
        raise AssertionError("RAX package regression")


def rejected(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("invalid package accepted")


def main():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        cache, gguf, archive, staged = [root / n for n in ("cache.rax", "model.gguf", "packed.rax", "staged.gguf")]
        weights = b"GGUF" + bytes(range(256)) * 17
        gguf.write_bytes(weights)
        # Header matching IndexedArchive with eight 64-byte slots,
        # no KV budget and a 32-byte profile capacity.
        h = [pkg.MAGIC, 1, 8, 64, 0, 32, 4096]
        h.append(pkg.align(h[-1] + 8 * 8))
        h.append(pkg.align(h[-1] + 8 * 64))
        h.append(pkg.align(h[-1] + 48 + 32))
        h.append(pkg.align(h[-1] + 48 + 32))
        h.append(pkg.align(h[-1] + 24))
        h.append(h[-1] + 24)
        h.append(len(weights))
        raw = struct.pack("<14Q", *h) + b"a" * 64
        raw += struct.pack("<Q", pkg.checksum(raw))
        record = b"\x17" * 64
        with cache.open("wb") as f:
            f.write(raw)
            f.seek(h[6])
            f.write(struct.pack("<Q", pkg.checksum(record)))
            f.seek(h[7])
            f.write(record)
        recipe = dict(selection="gpu@auto+elastic+workers", gpu_layers=30, context=512,
                      threads=20, threads_batch=24, operation_memo_mib=1, prompt_memo_mib=0,
                      prediction=True, native_cache=True, native_fusion=True)
        original = cache.read_bytes()
        pkg.pack(cache, gguf, archive, recipe)
        require(cache.read_bytes() == original)
        with archive.open("rb") as f:
            actual, identity, directory, loaded = pkg.inspect(f)
            require(identity == "a" * 64 and loaded == recipe and directory[3] == pkg.align(h[12]))
            f.seek(h[7])
            require(f.read(64) == record)
        require(pkg.stage(archive, staged) == recipe and staged.read_bytes() == weights)
        rejected(lambda: pkg.pack(cache, gguf, archive, recipe))
        rejected(lambda: pkg.validate_recipe(dict(recipe, selection="arbitrary command")))
        with archive.open("r+b") as f:
            f.seek(directory[3] + 4)
            f.write(b"\xff")
        rejected(lambda: pkg.stage(archive, root / "bad.gguf"))
        require(not (root / "bad.gguf").exists())
        print("rax_package_validated=yes section_offsets=yes original_cache_preserved=yes payload_digest=yes")


if __name__ == "__main__":
    main()
