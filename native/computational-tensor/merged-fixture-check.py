"""Synthetic GGUF regression: merged catalog, both CLI paths, raw Q8 sidecar."""
import os
import pathlib
import struct
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent

def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)

def main():
    with tempfile.TemporaryDirectory(prefix="roots-merged-gguf-") as tmp:
        d = pathlib.Path(tmp)
        model = d / "fixture.gguf"
        n = 256
        names = ["blk.0.ffn_down.weight", "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"]
        q8 = struct.pack("<e32b", 0.125, *range(-16, 16)) * (n*n//32)
        f16 = struct.pack("<e", 0.5) * (n*n)
        other = struct.pack("<e32b", 0.25, *range(-16, 16)) * (n*n//32)
        payloads = [q8, f16, other]
        header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(names), 0))
        offset = 0
        for name, typ, payload in zip(names, (8, 1, 8), payloads):
            encoded = name.encode("ascii")
            header += struct.pack("<Q", len(encoded)) + encoded
            header += struct.pack("<IQQIQ", 2, n, n, typ, offset)
            offset += (len(payload)+31)//32*32
        with model.open("wb") as f:
            f.write(header)
            f.write(b"\0" * (-len(header)%32))
            for payload in payloads:
                f.write(payload)
                f.write(b"\0" * (-len(payload)%32))
        env = dict(os.environ, ROOTS_LLAMA_SPARK=str(model))
        def run(script, *args):
            subprocess.run([sys.executable, str(ROOT/script), *map(str,args)],env=env,check=True)
        run("spark-fixture.py", d/"old.bin")
        run("spark-affine-fixture.py", d/"new.bin", d/"raw.bin")
        shape = struct.pack("<II", n, n)
        require((d/"old.bin").read_bytes() == (d/"new.bin").read_bytes(), "shared decoded matrix parity")
        require((d/"raw.bin").read_bytes() == shape+q8, "original Q8 bytes")
        run("spark-affine-fixture.py", d/"second.bin", d/"second-q8.bin","--exclude",names[0],"--rows",256,"--cols",256)
        require((d/"second-q8.bin").read_bytes() == shape+other,"distinct matrix selection")
        run("spark-fixture.py","--layer",model,d/"layer")
        manifest = (d/"layer"/"manifest.txt").read_text().splitlines()
        require(manifest[0]=="RCTL1 3" and all(any(line.startswith(name+" ") for line in manifest[1:]) for name in names),"full FFN manifest")
        require((d/"layer"/"w-0-0-0.bin").read_bytes()==shape+struct.pack("<f",0.5)*(n*n),"F16 full-layer import")
        print("merged_spark_importer=yes q8_raw_parity=yes f16_layer=yes old_cli=yes new_cli=yes")

if __name__ == "__main__":
    main()
