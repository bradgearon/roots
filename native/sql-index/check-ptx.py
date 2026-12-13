"""Assemble the exact embedded SQL predicate kernel (no physical GPU needed)."""
import pathlib
import re
import subprocess
import tempfile

source = pathlib.Path(__file__).with_name("sql-index.cpp").read_text()
match = re.search(r'R"PTX\((.*?)\)PTX"', source, re.S)
if match is None:
    raise SystemExit("SQL PTX not found")
with tempfile.TemporaryDirectory() as folder:
    path = pathlib.Path(folder) / "scan.ptx"
    path.write_text(match.group(1))
    for target in ("sm_70", "sm_120"):
        subprocess.run(["ptxas", f"--gpu-name={target}", str(path),
                        "-o", str(path.with_suffix(f".{target}.cubin"))], check=True)
        print(f"SQL predicate PTX assembled for {target}")
