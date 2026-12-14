"""RAC1 bounded Q8_0 fixtures using the shared RCT GGUF catalog and tile importer."""
import argparse
import os
import pathlib
import runpy
import struct

shared = runpy.run_path(str(pathlib.Path(__file__).with_name("spark-fixture.py")))
catalog, tile = shared["catalog"], shared["tile"]

def extract(path, out, raw_out=None, exclude=None, rows_limit=2048, cols_limit=4096, tensor=None):
    if not 256 <= rows_limit <= 2048 or not 256 <= cols_limit <= 4096 or cols_limit % 256:
        raise ValueError("fixture limits")
    destinations = [out.resolve()] + ([raw_out.resolve()] if raw_out is not None else [])
    if path.resolve() in destinations or len(set(destinations)) != len(destinations):
        raise ValueError("fixture destinations must be distinct from model")
    size, base, directory, _ = catalog(path)
    candidates = [(0 if "ffn" in name.lower() else 1, name)
        for name, (dims, typ, offset) in directory.items()
        if name != exclude and (tensor is None or name == tensor) and typ == 8 and len(dims) == 2
        and dims[0] % 256 == 0 and dims[0] >= 256 and dims[1] >= 256]
    if not candidates:
        raise ValueError("no suitable Q8_0 matrix")
    _, name = min(candidates)
    dims, _, offset = directory[name]
    rows, cols = min(dims[1], rows_limit), min(dims[0], cols_limit)
    stride, count = dims[0] // 32 * 34, cols // 32 * 34
    if base + offset + stride * dims[1] > size:
        raise ValueError("truncated tensor")
    with path.open("rb") as f:
        tile(f, size, base, directory[name], out, 0, 0, rows, cols)
        if raw_out is not None:
            with raw_out.open("wb") as raw:
                raw.write(struct.pack("<II", rows, cols))
                for r in range(rows):
                    f.seek(base + offset + r * stride)
                    block = f.read(count)
                    if len(block) != count:
                        raise ValueError("short Q8_0 read")
                    raw.write(block)
    print(f"spark_fixture=yes tensor={name} rows={rows} cols={cols} source=Q8_0 source_slice_bytes={rows*count}", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("float_output", type=pathlib.Path)
    parser.add_argument("q8_output", type=pathlib.Path, nargs="?")
    parser.add_argument("--exclude")
    parser.add_argument("--tensor",help="explicit checkpoint matrix name")
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--cols", type=int, default=4096)
    args = parser.parse_args()
    path = pathlib.Path(os.environ.get("ROOTS_LLAMA_SPARK") or r"R:\models\llm\Spark-X2.6-4B-Q8_0.gguf")
    if not path.is_file():
        raise SystemExit("local Spark GGUF not visible to worker")
    extract(path, args.float_output, args.q8_output, args.exclude, args.rows, args.cols, args.tensor)
