"""Bounded Q8_0 FFN import; no model download, no remote upload."""
import array
import argparse
import contextlib
import os
import pathlib
import struct
import sys

def extract(path, out, raw_out=None, exclude=None, rows_limit=2048, cols_limit=4096):
    if rows_limit<256 or rows_limit>2048 or cols_limit<256 or cols_limit>4096 or cols_limit%256:
        raise ValueError("fixture limits")
    destinations = [out.resolve()] + ([raw_out.resolve()] if raw_out is not None else [])
    if path.resolve() in destinations or len(set(destinations)) != len(destinations):
        raise ValueError("fixture destinations must be distinct from model")
    size = path.stat().st_size
    with path.open("rb") as f:
        def read(n):
            if n < 0 or n > size-f.tell():
                raise ValueError("truncated GGUF")
            b=f.read(n)
            if len(b)!=n: raise ValueError("short read")
            return b
        def skip(n):
            if n<0 or n>size-f.tell(): raise ValueError("truncated metadata")
            f.seek(n,1)
        def u32(): return struct.unpack("<I",read(4))[0]
        def u64(): return struct.unpack("<Q",read(8))[0]
        def string(keep=False):
            n=u64()
            if keep:
                if n>1048576: raise ValueError("oversized name")
                return read(n).decode("utf-8")
            skip(n)
        widths={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
        def value(t,depth=0):
            if t in widths: skip(widths[t])
            elif t==8: string()
            elif t==9 and depth<2:
                typ,n=u32(),u64()
                if typ in widths: skip(n*widths[typ])
                else:
                    if n>10000000: raise ValueError("oversized array")
                    for _ in range(n): value(typ,depth+1)
            else: raise ValueError("unsupported GGUF metadata")
        if read(4)!=b"GGUF" or u32() not in (2,3):
            raise ValueError("unsupported GGUF")
        tensors,kv=u64(),u64()
        if tensors>1000000 or kv>1000000: raise ValueError("oversized directory")
        align=32
        for _ in range(kv):
            name,t=string(True),u32()
            if name=="general.alignment" and t==4: align=u32()
            else: value(t)
        if align<1 or align>1048576 or align&(align-1):
            raise ValueError("invalid alignment")
        candidates=[]
        for _ in range(tensors):
            name=string(True)
            n=u32()
            if not 1<=n<=4: raise ValueError("bad shape")
            dims=[u64() for _ in range(n)]
            typ,offset=u32(),u64()
            if name!=exclude and typ==8 and n==2 and dims[0]%256==0 and dims[0]>=256 and dims[1]>=256:
                rank=0 if "ffn" in name.lower() else 1
                candidates.append((rank,name,dims,offset))
        if not candidates: raise ValueError("no suitable Q8_0 matrix")
        _,name,dims,offset=min(candidates)
        base=(f.tell()+align-1)//align*align
        cols=min(dims[0],cols_limit)
        rows=min(dims[1],rows_limit)
        stride=dims[0]//32*34
        if base+offset+stride*dims[1]>size: raise ValueError("truncated tensor")
        with out.open("wb") as dst, (raw_out.open("wb") if raw_out is not None else contextlib.nullcontext()) as raw_dst:
            dst.write(struct.pack("<II",rows,cols))
            if raw_dst is not None: raw_dst.write(struct.pack("<II",rows,cols))
            for r in range(rows):
                f.seek(base+offset+r*stride)
                raw=read(cols//32*34)
                if raw_dst is not None: raw_dst.write(raw)
                vals=array.array("f")
                for k in range(0,len(raw),34):
                    scale=struct.unpack_from("<e",raw,k)[0]
                    qs=struct.unpack_from("<32b",raw,k+2)
                    vals.extend(scale*q for q in qs)
                if sys.byteorder!="little": vals.byteswap()
                dst.write(vals.tobytes())
    print(f"spark_fixture=yes tensor={name} rows={rows} cols={cols} source=Q8_0 source_slice_bytes={rows*cols//32*34}",flush=True)

if __name__=="__main__":
    path=pathlib.Path(os.environ.get("ROOTS_LLAMA_SPARK") or r"R:\models\llm\Spark-X2.6-4B-Q8_0.gguf")
    if not path.is_file(): raise SystemExit("local Spark GGUF not visible to worker")
    parser=argparse.ArgumentParser()
    parser.add_argument("float_output",type=pathlib.Path)
    parser.add_argument("q8_output",type=pathlib.Path,nargs="?")
    parser.add_argument("--exclude")
    parser.add_argument("--rows",type=int,default=2048)
    parser.add_argument("--cols",type=int,default=4096)
    args=parser.parse_args()
    extract(path,args.float_output,args.q8_output,args.exclude,args.rows,args.cols)
