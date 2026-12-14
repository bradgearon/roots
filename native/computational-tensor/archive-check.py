"""Independent archive-page comparison. Outputs metrics, never weights."""
import hashlib
import lzma
import pathlib
import sys
import time
import zlib

def audit(path):
    src=path.read_bytes()
    chunks=[src[i:i+262144] for i in range(0,len(src),262144)]
    for name,enc,dec in (
        ("lzma2",lambda b:lzma.compress(b,preset=6),lzma.decompress),
        ("deflate",lambda b:zlib.compress(b,9),zlib.decompress),
    ):
        t=time.perf_counter()
        packed=[enc(b) for b in chunks]
        enc_ms=(time.perf_counter()-t)*1000
        digests=[hashlib.sha256(b).digest() for b in chunks]
        t=time.perf_counter()
        for original,compressed,digest in zip(chunks,packed,digests):
            restored=dec(compressed)
            if restored!=original or hashlib.sha256(restored).digest()!=digest:
                raise RuntimeError("archive page verification failed")
        dec_ms=(time.perf_counter()-t)*1000
        # Raw fallback for pages where compression expands data. 1 byte codec tag.
        stored=sum(min(len(a),len(b))+37 for a,b in zip(chunks,packed))
        print(f"archive={name} verified=yes raw_bytes={len(src)} stored_bytes={stored} "
              f"ratio={len(src)/stored:.6f} encode_ms={enc_ms:.3f} decode_verify_ms={dec_ms:.3f} pages={len(chunks)}")
if __name__=="__main__": audit(pathlib.Path(sys.argv[1]))
