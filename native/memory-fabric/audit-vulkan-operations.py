#!/usr/bin/env python3
"""Audit pinned source coverage and optional actual SPIR-V opcode census.
No source filename or opcode count is proof of semantic execution parity.
"""
import argparse
import collections
import json
import pathlib
import re
import struct
import sys

def spirv_ops(path):
    raw = path.read_bytes()
    if len(raw) < 20 or len(raw) % 4:
        raise ValueError(f"{path}: invalid SPIR-V size")
    if raw[:4] == b"\x03\x02\x23\x07":
        endian = "<"
    elif raw[:4] == b"\x07\x23\x02\x03":
        endian = ">"
    else:
        raise ValueError(f"{path}: invalid SPIR-V magic")
    words = struct.unpack(f"{endian}{len(raw)//4}I", raw)
    counts = collections.Counter()
    at = 5
    while at < len(words):
        count, opcode = words[at] >> 16, words[at] & 0xffff
        if count == 0 or at + count > len(words):
            raise ValueError(f"{path}: invalid instruction at word {at}")
        counts[opcode] += 1
        at += count
    return counts

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("llama_source", type=pathlib.Path)
    p.add_argument("--spirv-dir", type=pathlib.Path)
    p.add_argument("--grammar", type=pathlib.Path, help="optional Khronos spirv.core.grammar.json for opcode names")
    args = p.parse_args()
    source = args.llama_source / "ggml/src/ggml-vulkan/vulkan-shaders"
    if not (source / "vulkan-shaders-gen.cpp").is_file():
        p.error("expected llama.cpp source checkout")
    header = pathlib.Path(__file__).with_name("vulkan-operation-catalog.h")
    entries = re.findall(r'\{"([^"]+\.comp)", family::(\w+)\}', header.read_text())
    actual = {f.name for f in source.glob("*.comp")}
    known = dict(entries)
    missing, stale = sorted(actual - known.keys()), sorted(known.keys() - actual)
    report = {"sources": len(actual), "includes": len(list(source.glob("*.glsl"))),
              "families": dict(collections.Counter(known.values())),
              "missing": missing, "stale": stale, "duplicate_entries": len(entries)-len(known)}
    if args.spirv_dir:
        modules = sorted(args.spirv_dir.rglob("*.spv"))
        if not modules:
            p.error("no compiled .spv modules found")
        total = collections.Counter()
        for path in modules:
            total.update(spirv_ops(path))
        labels = {}
        if args.grammar:
            labels = {i["opcode"]: i["opname"] for i in json.loads(args.grammar.read_text())["instructions"]}
        report["spirv_modules"] = len(modules)
        report["spirv_instructions"] = sum(total.values())
        report["spirv_opcode_counts"] = {labels.get(k, str(k)): v for k, v in sorted(total.items())}
    print(json.dumps(report, indent=2))
    return int(bool(missing or stale or len(entries)!=len(known)))

if __name__ == "__main__":
    sys.exit(main())
