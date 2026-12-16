#!/usr/bin/env python3
"""Path-independent immutable model range index for authorized Roots transfers.

No networking, credential handling or peer grants are introduced here.
The transport supplies bytes for a digest; this module verifies content
before local publication. A manifest must arrive through a trusted channel.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

RANGE_BYTES = 64 * 1024 * 1024
MAX_RANGES = 1000000
DIGEST = re.compile(r"[0-9a-f]{64}\Z")

def sha(data):
    return hashlib.sha256(data).hexdigest()

def check_index(index):
    if index.get("version") != 1 or index.get("kind") != "roots-model-ranges":
        raise ValueError("Unknown range index schema")
    size=index["logical_bytes"]; chunk=index["range_bytes"]
    if type(size) is not int or not 0<size<=2**63-1 or chunk!=RANGE_BYTES:
        raise ValueError("Invalid model extent")
    ranges=index["ranges"]
    if not isinstance(ranges,list) or len(ranges)!=(size+chunk-1)//chunk or len(ranges)>MAX_RANGES:
        raise ValueError("Invalid range count")
    at=0
    for r in ranges:
        n=min(chunk,size-at)
        if (type(r["offset"]) is not int or type(r["bytes"]) is not int
            or r["offset"]!=at or r["bytes"]!=n or not DIGEST.fullmatch(r["sha256"])):
            raise ValueError("Invalid range geometry or digest")
        at+=n
    if not DIGEST.fullmatch(index["model_sha256"]):
        raise ValueError("Invalid model digest")
    return index

def read_index(path):
    path=Path(path)
    if path.stat().st_size>256*1024*1024:
        raise ValueError("Range index too large")
    return check_index(json.loads(path.read_text(encoding="utf-8")))

def publish_new(path, data):
    """Write on the destination volume, then publish without overwriting."""
    path=Path(path)
    fd,temp=tempfile.mkstemp(prefix=".roots-range-",dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as f:
            f.write(data);f.flush();os.fsync(f.fileno())
        # Hard-link gives exclusive publication, even on POSIX where
        # rename would replace an existing name.
        os.link(temp,path)
    finally:
        Path(temp).unlink(missing_ok=True)

def index_model(model, output, store=None):
    model=Path(model).resolve(strict=True);output=Path(output).resolve()
    if not model.is_file() or output.exists():
        raise ValueError("Model must be a file and output must be new")
    before=model.stat()
    if not 0<before.st_size<=RANGE_BYTES*MAX_RANGES:
        raise ValueError("Unsupported model size")
    root=None
    if store is not None:
        root=Path(store).resolve()
        root.mkdir(parents=True,exist_ok=True)
    full=hashlib.sha256(); ranges=[]
    with model.open("rb") as f:
        for off in range(0,before.st_size,RANGE_BYTES):
            n=min(RANGE_BYTES,before.st_size-off)
            data=f.read(n)
            if len(data)!=n:
                raise ValueError("Short model read")
            digest=sha(data);full.update(data)
            ranges.append(dict(offset=off,bytes=n,sha256=digest))
            if root is not None:
                dest=root/digest
                if dest.exists():
                    if not dest.is_file() or dest.stat().st_size!=n or sha(dest.read_bytes())!=digest:
                        raise ValueError("Existing range content invalid")
                else:
                    publish_new(dest,data)
        if f.read(1):
            raise ValueError("Source grew during indexing")
    after=model.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise ValueError("Source changed during indexing")
    idx=check_index(dict(version=1,kind="roots-model-ranges",logical_bytes=before.st_size,
        range_bytes=RANGE_BYTES,model_sha256=full.hexdigest(),ranges=ranges))
    publish_new(output,(json.dumps(idx,separators=(",",":"))+"\n").encode("utf-8"))
    print(f"mesh_model_index validated=yes ranges={len(ranges)} logical_bytes={before.st_size} model_sha256={idx['model_sha256']}",flush=True)
    return idx

def verify_range(store,r):
    # The trusted manifest contains no paths. Derive every filename from
    # the validated digest, rejecting symlinks/reparse points on import.
    path=Path(store)/r["sha256"]
    if path.is_symlink() or getattr(path,"is_junction",lambda:False)() or not path.is_file():
        raise ValueError("Missing or unsafe range "+r["sha256"])
    if path.stat().st_size!=r["bytes"]:
        raise ValueError("Wrong range extent")
    with path.open("rb") as f:
        data=f.read(r["bytes"]+1)
    if len(data)!=r["bytes"] or sha(data)!=r["sha256"]:
        raise ValueError("Range digest mismatch")
    return data

def materialize(index,store,output):
    """Assemble verified received ranges into an original GGUF, atomically.
    No automatic file fetch or arbitrary path supplied by a peer.
    """
    idx=read_index(index);root=Path(store).resolve(strict=True);out=Path(output).resolve()
    if out.exists() or not out.parent.is_dir():
        raise ValueError("Output must be a new local file")
    fd,temp=tempfile.mkstemp(prefix=".roots-model-",dir=out.parent)
    full=hashlib.sha256()
    try:
        with os.fdopen(fd,"wb") as f:
            for r in idx["ranges"]:
                data=verify_range(root,r)
                full.update(data);f.write(data)
            f.flush();os.fsync(f.fileno())
        if full.hexdigest()!=idx["model_sha256"]:
            raise ValueError("Full model digest mismatch")
        os.link(temp,out)
    finally:
        Path(temp).unlink(missing_ok=True)
    print(f"mesh_model_materialized validated=yes logical_bytes={idx['logical_bytes']} model_sha256={idx['model_sha256']}",flush=True)

def self_test():
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder);model=root/"model.gguf";raw=b"GGUF"+bytes(range(256))*17
        model.write_bytes(raw);idx=root/"model.json";store=root/"ranges"
        result=index_model(model,idx,store)
        out=root/"received.gguf";materialize(idx,store,out)
        assert out.read_bytes()==raw
        (store/result["ranges"][0]["sha256"]).write_bytes(b"x"*len(raw))
        failed=root/"bad.gguf"
        try:materialize(idx,store,failed)
        except ValueError:pass
        else:raise AssertionError("Corrupt range accepted")
        assert not failed.exists()
    print("mesh_model_range_self_test validated=yes",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    sub.add_parser("self-test")
    i=sub.add_parser("index")
    i.add_argument("--model",required=True,type=Path)
    i.add_argument("--output",required=True,type=Path)
    i.add_argument("--store",type=Path,help="Optional explicit local content-addressed export")
    m=sub.add_parser("materialize")
    m.add_argument("--index",required=True,type=Path)
    m.add_argument("--store",required=True,type=Path)
    m.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    if a.action=="self-test":self_test()
    elif a.action=="index":index_model(a.model,a.output,a.store)
    else:materialize(a.index,a.store,a.output)
if __name__=="__main__":
    main()
