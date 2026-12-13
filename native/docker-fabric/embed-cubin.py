#!/usr/bin/env python3
"""Assemble the existing, ABI-compatible PTX modules and emit a C++ image catalog."""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile

MODULES = {
    "runtime-cuda-provider.h": ("increment_words", "affine_words"),
    "runtime-matrix-ptx.h": ("matrix_tensor", "matrix_scalar"),
    "runtime-address-ptx.h": ("affine_table",),
    "runtime-mixed-ptx.h": ("mixed_table",),
    "runtime-register-graph-ptx.h": ("graph_stage",),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--provider-dir", type=Path, required=True)
    p.add_argument("--ptxas")
    p.add_argument("--arch")
    p.add_argument("--output", type=Path)
    p.add_argument("--opt", type=int, choices=range(4), default=3)
    p.add_argument("--emit-ptx", type=Path)
    p.add_argument("--manifest", type=Path, help="trusted compiler-generated affine coefficients")
    args = p.parse_args()
    if args.output and not (args.ptxas and args.arch):
        p.error("CUBIN output requires --ptxas and --arch")
    if not (args.output or args.emit_ptx):
        p.error("specify --output or --emit-ptx")
    arches = args.arch.split(",") if args.arch else []
    if len(arches) != len(set(arches)) or not all(re.fullmatch(r"sm_[0-9]{2,3}", a) for a in arches):
        p.error("architecture list must be unique comma-separated sm_NN values")
    modules = {}
    for file, expected in MODULES.items():
        source = (args.provider_dir / file).read_text(encoding="utf-8")
        found = {}
        for body in re.findall(r'R"PTX\((.*?)\)PTX"', source, re.S):
            entry = re.search(r"\.visible\s+\.entry\s+(\w+)", body)
            if entry:
                name = entry.group(1)
                if name in found:
                    raise RuntimeError("duplicate PTX module " + name)
                found[name] = body
        if set(found) != set(expected):
            raise RuntimeError(f"PTX inventory changed: {file}: {list(found)} != {expected}")
        modules.update(found)
    pairs = []
    if args.manifest and args.opt == 3:
        for line in args.manifest.read_text(encoding="ascii").splitlines():
            fields = line.split()
            if len(fields) != 2 or not all(re.fullmatch(r"[0-9]+", f) for f in fields):
                raise RuntimeError("invalid affine specialization manifest")
            pair = tuple(map(int, fields))
            if any(v > 0xffffffff for v in pair) or pair in pairs or len(pairs) >= 8:
                raise RuntimeError("affine specialization limit or duplicate")
            pairs.append(pair)
    if pairs:
        base = modules["affine_words"]
        start = base.index(".visible .entry affine_words(")
        end = base.index(".visible .entry sum_words(")
        template = base[start:end]
        for mul, add in pairs:
            name = f"affine_const_{mul}_{add}"
            body = template.replace("affine_words(", name + "(", 1)
            body = body.replace("ld.param.u32 %r6,[mul];", f"mov.u32 %r6,{mul};")
            body = body.replace("ld.param.u32 %r7,[add];", f"mov.u32 %r7,{add};")
            if "ld.param.u32 %r6,[mul];" in body or "ld.param.u32 %r7,[add];" in body or body == template:
                raise RuntimeError("affine specialization template changed")
            base += "\n" + body
        modules["affine_words"] = base
    if args.emit_ptx:
        args.emit_ptx.mkdir(parents=True, exist_ok=True)
        for name, body in modules.items():
            (args.emit_ptx / (name + ".ptx")).write_text(body, encoding="utf-8")
    if not args.output:
        return
    lines = ["#pragma once", "#include <cstddef>", "#include <string_view>",
             "namespace roots::rfc_images {",
             "struct image { const char* module; int sm; const unsigned char* data; std::size_t size; };"]
    lines.append('inline constexpr char affine_ptx[]=R"RFCPTX(' + modules["affine_words"] + ')RFCPTX";')
    lines.append("inline constexpr std::size_t specialization_count=" + str(len(pairs)) + ";")
    lines.append("inline const char* specialization(unsigned mul,unsigned add){")
    for mul, add in pairs:
        lines.append(f'if(mul=={mul}u&&add=={add}u)return "affine_const_{mul}_{add}";')
    lines += ["(void)mul;(void)add;return nullptr;", "}"]
    entries = []
    with tempfile.TemporaryDirectory(prefix="rfc-cubin-") as tmp:
        temp = Path(tmp)
        for name, body in modules.items():
            ptx = temp / (name + ".ptx")
            ptx.write_text(body, encoding="utf-8")
            for arch in arches:
                cubin = temp / (name + "_" + arch + ".cubin")
                subprocess.run([args.ptxas, "-arch=" + arch, "-O" + str(args.opt),
                                str(ptx), "-o", str(cubin)], check=True)
                blob = cubin.read_bytes()
                if not blob.startswith(b"\x7fELF"):
                    raise RuntimeError("ptxas output is not ELF: " + str(cubin))
                symbol = name + "_" + arch
                lines.append("alignas(16) inline constexpr unsigned char " + symbol + "[]={")
                for start in range(0, len(blob), 24):
                    lines.append(",".join(str(b) for b in blob[start:start+24]) + ",")
                lines.append("};")
                entries.append(f'{{"{name}",{int(arch[3:])},{symbol},sizeof({symbol})}}')
                print(f"embedded module={name} arch={arch} bytes={len(blob)}")
    lines += ["inline constexpr image catalog[]={", ",\n".join(entries), "};",
              'inline constexpr const char* architectures="' + ",".join(arches) + '";',
              "inline constexpr std::size_t count=sizeof(catalog)/sizeof(catalog[0]);",
              "inline constexpr std::size_t total_bytes(){ std::size_t n=0; for(const auto& i:catalog)n+=i.size; return n; }",
              "inline const image* find(std::string_view module,int sm){",
              "  for(const auto& i:catalog)if(module==i.module&&sm==i.sm)return &i;",
              "  return nullptr;", "}", "}"]
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
