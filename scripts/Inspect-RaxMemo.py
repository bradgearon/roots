"""Read-only RAXARCH1 inventory; never load, alter or delete cache records."""
import argparse
import os
from pathlib import Path
import struct

MAGIC = 0x3148435241584152
MASK = (1 << 64) - 1

def checksum(data):
    h = 14695981039346656037
    for b in data:
        h = ((h ^ b) * 1099511628211) & MASK
    return h or 1

def inspect(path, verify=False):
    with path.open("rb") as f:
        raw = f.read(184)
        if len(raw) != 184:
            raise ValueError("short header")
        h = struct.unpack("<23Q", raw)
        if h[0] != MAGIC or h[1] != 1 or checksum(raw[:-8]) != h[-1]:
            raise ValueError("unrecognized or corrupt header")
        records, stride, index, payload = h[2], h[3], h[6], h[7]
        if index != 4096 or index + records * 8 > payload or payload + records * stride > h[8]:
            raise ValueError("invalid record geometry")
        indexed = valid = rejected = 0
        size = path.stat().st_size
        # A header-only sparse archive has an empty, unallocated index.
        present = max(0, size - index)
        available = min(records, present // 8)
        unreadable = int(available < records and present % 8 != 0)
        # Read only complete index words that physically exist.
        for start in range(0, available, 4096):
            count = min(4096, available - start)
            f.seek(index + start * 8)
            block = f.read(count * 8)
            if len(block) < count * 8:
                unreadable += available - start
                break
            for i, expected in enumerate(struct.unpack(f"<{count}Q", block)):
                if not expected:
                    continue
                indexed += 1
                if verify:
                    f.seek(payload + (start + i) * stride)
                    data = f.read(stride)
                    if len(data) == stride and stride >= 4 and any(data[:4]) and checksum(data) == expected:
                        valid += 1
                    else:
                        rejected += 1
        print(f"{path.parent.name}  source={h[13]:,} bytes  budget={records*stride/2**20:.1f} MiB")
        print(f"  indexed={indexed:,}  capacity={records:,}  unreadable_index={unreadable:,}  file={size:,} bytes")
        if verify:
            print(f"  checksum_valid={valid:,}  rejected={rejected:,}")
        print(f"  identity={raw[112:176].decode('ascii', errors='replace')}  path={path}")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    default = Path(os.environ.get("LOCALAPPDATA", ".")) / "Roots" / "RaxModelCache" / "v1"
    p.add_argument("--root", type=Path, default=default)
    p.add_argument("--verify", action="store_true", help="Read and checksum every indexed payload (slow)")
    a = p.parse_args()
    paths = [a.root] if a.root.is_file() else sorted(a.root.rglob("model.rax"), key=lambda x: x.stat().st_mtime, reverse=True)
    if not paths:
        print(f"No archives found under {a.root}")
    for path in paths:
        try:
            inspect(path, a.verify)
        except (OSError, ValueError, struct.error) as exc:
            print(f"{path}: {exc}")
if __name__ == "__main__":
    main()
