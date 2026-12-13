#!/usr/bin/env python3
"""Compile exact trusted tensor PTX sources into architecture-specific CUBINs."""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", required=True, type=Path)
    p.add_argument("--ptxas", required=True)
    p.add_argument("--arch", required=True)
    p.add_argument('--incremental',action='store_true',help='skip existing trusted same-architecture images')
    a = p.parse_args()
    if not re.fullmatch(r"sm_[0-9]{2,3}", a.arch):
        p.error("expected one exact sm_NN target")
    ids = (a.directory / "modules.txt").read_text(encoding="ascii").splitlines()
    if len(ids) > 512 or len(set(ids)) != len(ids) or not all(re.fullmatch(r"[0-9a-f]{16}", i) for i in ids):
        raise ValueError("invalid tensor module inventory")
    with tempfile.TemporaryDirectory(dir=a.directory) as temp:
        temp = Path(temp)
        for ident in ids:
            src = a.directory / (ident + ".ptx")
            dest = a.directory / (ident + "-" + a.arch + ".cubin")
            if a.incremental and dest.is_file():
                with dest.open('rb') as f:
                    if f.read(4)==b'\x7fELF': continue
            target = temp / dest.name
            subprocess.run([a.ptxas, "-arch=" + a.arch, "-O3", str(src), "-o", str(target)], check=True)
            with target.open("rb") as f:
                if f.read(4) != b"\x7fELF":
                    raise RuntimeError("ptxas did not emit ELF")
            target.replace(dest)
    print(f"tensor_aot_modules={len(ids)} arch={a.arch} directory={a.directory}")

if __name__ == "__main__":
    main()
