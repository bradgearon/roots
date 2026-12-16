#!/usr/bin/env python3
"""Audio checkpoint byte-range inventory for future mesh ingress.

Reads metadata only. Does not convert, allocate GPU memory, or load inference engines.
"""
import argparse
import json
import math
import struct
import tempfile
from pathlib import Path

MAX_HEADER = 100 * 1024 * 1024
ST_SIZE = {"F32": 4, "F16": 2, "BF16": 2, "F64": 8, "I64": 8,
           "I32": 4, "I16": 2, "I8": 1, "U64": 8, "U32": 4,
           "U16": 2, "U8": 1, "BOOL": 1}
WHISPER_FIELDS = ("n_vocab", "n_audio_ctx", "n_audio_state", "n_audio_head",
                  "n_audio_layer", "n_text_ctx", "n_text_state", "n_text_head",
                  "n_text_layer", "n_mels", "ftype")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(f, count):
    need(0 <= count <= MAX_HEADER, "invalid metadata read")
    data = f.read(count)
    need(len(data) == count, "truncated metadata")
    return data


def ints(f, count):
    return struct.unpack("<" + "i" * count, read(f, 4 * count))


def skip(f, count, size):
    need(0 <= count <= size - f.tell(), "range outside source")
    f.seek(count, 1)


def item(name, path, offset, length, dtype, shape):
    return {"name": name, "file": str(path.resolve()), "offset": offset,
            "bytes": length, "dtype": dtype, "shape": list(shape),
            "layout": "row-major"}


def whisper(path):
    size = path.stat().st_size
    tensors = []
    with path.open("rb") as f:
        need(ints(f, 1)[0] == 0x67676D6C, "not legacy whisper GGML")
        hp = dict(zip(WHISPER_FIELDS, ints(f, len(WHISPER_FIELDS))))
        need(all(hp[k] > 0 for k in WHISPER_FIELDS[:-1]), "invalid Whisper dimensions")
        nmel, bins = ints(f, 2)
        need(nmel == hp["n_mels"] and bins == 201, "unexpected Whisper mel shape")
        mel_bytes = nmel * bins * 4
        tensors.append(item("@mel_filters", path, f.tell(), mel_bytes, "F32", (nmel, bins)))
        skip(f, mel_bytes, size)
        vocab, = ints(f, 1)
        need(0 < vocab <= 1_000_000, "invalid vocabulary")
        vocab_start = f.tell()
        for _ in range(vocab):
            n, = ints(f, 1)
            need(0 <= n <= MAX_HEADER, "invalid token size")
            skip(f, n, size)
        vocab_range = {"offset": vocab_start, "bytes": f.tell() - vocab_start, "count": vocab}
        seen = {"@mel_filters"}
        while f.tell() < size:
            nd, nl, typ = ints(f, 3)
            need(1 <= nd <= 4 and 0 < nl <= 65536, "invalid GGML tensor header")
            dims = ints(f, nd)
            need(all(d > 0 for d in dims), "invalid GGML tensor dimensions")
            name = read(f, nl).decode("utf-8")
            need(name not in seen, "duplicate tensor")
            seen.add(name)
            need(typ in (0, 1), f"unsupported legacy GGML tensor dtype {typ}; use F16/F32")
            dtype = "F32" if typ == 0 else "F16"
            length = math.prod(dims) * ST_SIZE[dtype]
            tensors.append(item(name, path, f.tell(), length, dtype, reversed(dims)))
            skip(f, length, size)
    need(len(tensors) > 1, "no model weights")
    return {"format": "whisper-ggml", "hparams": hp, "vocabulary": vocab_range, "tensors": tensors}


def unique_pairs(pairs):
    result = {}
    for k, v in pairs:
        need(k not in result, "duplicate JSON field")
        result[k] = v
    return result


def safetensors(path):
    size = path.stat().st_size
    with path.open("rb") as f:
        h, = struct.unpack("<Q", read(f, 8))
        need(0 < h <= MAX_HEADER and h <= size - 8, "invalid safetensors header")
        header = json.loads(read(f, h), object_pairs_hook=unique_pairs)
    need(isinstance(header, dict), "invalid safetensors metadata")
    start = 8 + h
    result = []
    ranges = []
    for name, t in header.items():
        if name == "__metadata__":
            continue
        need(isinstance(t, dict), "invalid tensor descriptor")
        dtype, shape, offsets = t["dtype"], t["shape"], t["data_offsets"]
        need(dtype in ST_SIZE, f"unsupported safetensors dtype {dtype}")
        need(isinstance(shape, list) and len(shape) <= 32 and
             all(type(d) is int and d >= 0 for d in shape), "invalid safetensors shape")
        need(isinstance(offsets, list) and len(offsets) == 2 and
             all(type(i) is int for i in offsets), "invalid safetensors offsets")
        lo, hi = offsets
        need(0 <= lo <= hi <= size - start and hi - lo == math.prod(shape) * ST_SIZE[dtype],
             "invalid safetensors byte extent")
        ranges.append((lo, hi))
        result.append(item(name, path, start + lo, hi - lo, dtype, shape))
    cursor = 0
    for lo, hi in sorted(ranges):
        need(lo == cursor, "safetensors overlap or gap")
        cursor = hi
    need(cursor == size - start, "unindexed safetensors payload")
    return result



def gguf(path, reader=None):
    # GGUFReader maps the file read-only; only tensor descriptors are visited.
    # Never access tensor.data or dequantize the weights here.
    try:
        from gguf import GGUFReader
    except ImportError as exc:
        raise RuntimeError("GGUF inventory requires the gguf Python package (python -m pip install gguf)") from exc
    if reader is None:
        reader = GGUFReader(str(path), mode="r")
    size = path.stat().st_size
    resolved = str(path.resolve())
    tensors = []
    seen = set()
    ranges = []
    for tensor in reader.tensors:
        name = tensor.name
        need(name not in seen, "duplicate GGUF tensor name")
        seen.add(name)
        offset, length = int(tensor.data_offset), int(tensor.n_bytes)
        shape = [int(d) for d in reversed(tensor.shape)]
        need(1 <= len(shape) <= 4 and all(d > 0 for d in shape), "invalid GGUF dimensions")
        need(0 <= offset <= size and 0 < length <= size-offset, "GGUF tensor outside source")
        dtype = tensor.tensor_type.name
        entry = {"name":name,"file":resolved,"offset":offset,"bytes":length,"dtype":dtype,"shape":shape,"layout":"row-major"}
        if dtype.startswith(("Q", "IQ", "TQ", "MXFP", "NVFP")):
            entry["layout"] = "ggml-block-packed-row-major"
        ranges.append((offset, offset+length))
        tensors.append(entry)
    previous = 0
    for lo, hi in sorted(ranges):
        need(lo >= previous, "overlapping GGUF tensor ranges")
        previous = hi
    need(bool(tensors), "no GGUF model weights")
    return {"format": "qwen-gguf", "tensors": tensors}

def qwen(path):
    if path.is_file() and path.suffix.lower() == ".gguf":
        return gguf(path)
    files = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
    need(bool(files), "no safetensors checkpoint files")
    tensors = []
    names = set()
    for file in files:
        for t in safetensors(file):
            need(t["name"] not in names, "duplicate tensor across checkpoint shards")
            names.add(t["name"])
            tensors.append(t)
    need(bool(tensors), "no checkpoint tensors")
    return {"format": "qwen-safetensors", "tensors": tensors}


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        st = root / "model.safetensors"
        h = json.dumps({"test": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}}).encode()
        st.write_bytes(struct.pack("<Q", len(h)) + h + bytes(8))
        r = qwen(st)["tensors"][0]
        need(r["offset"] == len(h) + 8 and r["bytes"] == 8 and r["dtype"] == "BF16", "safetensors fixture")
        gg = root / "whisper.bin"
        hp = (10, 4, 2, 1, 1, 4, 2, 1, 1, 80, 1)
        name = b"encoder.test.weight"
        prefix = struct.pack("<14i", 0x67676D6C, *hp, 80, 201) + bytes(80 * 201 * 4)
        prefix += struct.pack("<2i", 1, 1) + b"a"
        prefix += struct.pack("<5i", 2, len(name), 1, 3, 2) + name
        gg.write_bytes(prefix + bytes(12))
        r = whisper(gg)["tensors"][-1]
        need(r["offset"] == len(prefix) and r["shape"] == [2, 3] and r["bytes"] == 12, "Whisper fixture")
        st.write_bytes(st.read_bytes()[:-1])
        try:
            qwen(st)
        except ValueError:
            pass
        else:
            raise AssertionError("truncated model accepted")
    print("audio_model_ranges_validated=yes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--format", choices=("whisper", "qwen"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not (args.format and args.model and args.output):
        parser.error("--format, --model and --output required")
    result = (whisper if args.format == "whisper" else qwen)(args.model)
    result["schema"] = "roots-audio-source-ranges-v1"
    result["tensor_count"] = len(result["tensors"])
    result["payload_bytes"] = sum(t["bytes"] for t in result["tensors"])
    sources = {Path(t["file"]).resolve() for t in result["tensors"]}
    need(args.output.resolve() not in sources, "output would overwrite checkpoint")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"tensors={result['tensor_count']} payload_bytes={result['payload_bytes']} output={args.output}")


if __name__ == "__main__":
    main()
