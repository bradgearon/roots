"""Local bounded GGUF directory, Q8_0 / F16 / F32 matrix extraction."""
import array
import os
import pathlib
import struct
import sys

def catalog(path):
    size=path.stat().st_size
    with path.open("rb") as f:
        def read(n):
            if n<0 or n>size-f.tell(): raise ValueError("truncated GGUF")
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
        if read(4)!=b"GGUF" or u32() not in (2,3): raise ValueError("unsupported GGUF")
        tensors,kv=u64(),u64()
        if tensors>1000000 or kv>1000000: raise ValueError("oversized directory")
        align=32
        meta={}
        for _ in range(kv):
            name,t=string(True),u32()
            if name=="general.alignment" and t==4: align=u32()
            elif name=="general.architecture" and t==8: meta[name]=string(True)
            elif (name.endswith(".expert_count") or name.endswith(".expert_used_count") or name=="split.count") and t in (2,4,10):
                meta[name]=int.from_bytes(read(widths[t]),"little")
            else: value(t)
        if align<1 or align>1048576 or align&(align-1): raise ValueError("invalid alignment")
        directory={}
        for _ in range(tensors):
            name=string(True);n=u32()
            if not 1<=n<=4: raise ValueError("bad shape")
            dims=[u64() for _ in range(n)];typ,offset=u32(),u64()
            if name in directory: raise ValueError("duplicate tensor")
            directory[name]=(dims,typ,offset)
        base=(f.tell()+align-1)//align*align
        return size,base,directory,meta

def tile(f,size,base,entry,out,row0,col0,rows,cols):
    dims,typ,offset=entry
    if len(dims)!=2 or min(rows,cols)<=0 or row0+rows>dims[1] or col0+cols>dims[0]:
        raise ValueError("invalid tile extent")
    if typ==8:
        if dims[0]%32 or col0%32 or cols%32: raise ValueError("Q8_0 alignment")
        stride=dims[0]//32*34;start=col0//32*34;count=cols//32*34
    elif typ in (0,1):
        width=4 if typ==0 else 2
        stride=dims[0]*width;start=col0*width;count=cols*width
    else: raise ValueError("unsupported FFN weight type")
    if base+offset+stride*dims[1]>size: raise ValueError("truncated tensor")
    with out.open("wb") as dst:
        dst.write(struct.pack("<II",rows,cols))
        for r in range(row0,row0+rows):
            f.seek(base+offset+r*stride+start);raw=f.read(count)
            if len(raw)!=count: raise ValueError("short tensor read")
            if typ==0:
                dst.write(raw);continue
            vals=array.array("f")
            if typ==8:
                for k in range(0,len(raw),34):
                    scale=struct.unpack_from("<e",raw,k)[0]
                    qs=struct.unpack_from("<32b",raw,k+2)
                    vals.extend(scale*q for q in qs)
            else: vals.extend(x[0] for x in struct.iter_unpack("<e",raw))
            if sys.byteorder!="little": vals.byteswap()
            dst.write(vals.tobytes())

def extract(path,out):
    size,base,directory,_=catalog(path)
    candidates=[]
    for name,(dims,typ,offset) in directory.items():
        if typ==8 and len(dims)==2 and dims[0]%256==0 and dims[0]>=256 and dims[1]>=256:
            candidates.append((0 if "ffn" in name.lower() else 1,name))
    if not candidates: raise ValueError("no suitable Q8_0 matrix")
    _,name=min(candidates);dims,typ,offset=directory[name]
    rows,cols=min(dims[1],2048),min(dims[0],4096)
    with path.open("rb") as f: tile(f,size,base,directory[name],out,0,0,rows,cols)
    print(f"spark_fixture=yes tensor={name} rows={rows} cols={cols} source=Q8_0 source_slice_bytes={rows*cols//32*34}",flush=True)

def extract_layer(path,out):
    size,base,directory,_=catalog(path)
    names=[f"blk.0.ffn_{k}.weight" for k in ("gate","up","gate_up","down") if f"blk.0.ffn_{k}.weight" in directory]
    if not any(n.endswith("ffn_down.weight") for n in names) or not any(n.endswith(("ffn_up.weight","ffn_gate_up.weight")) for n in names):
        raise ValueError("unsupported first FFN projection layout")
    total=0;ntiles=0
    for name in names:
        dims,typ,_=directory[name]
        if len(dims)!=2 or not 256<=dims[0]<=65536 or dims[0]%256 or not 1<=dims[1]<=65536 or typ not in (0,1,8):
            raise ValueError("unsupported full FFN matrix geometry/type: "+name)
        total+=dims[0]*dims[1]
        ntiles+=((dims[0]+4095)//4096)*((dims[1]+2047)//2048)
    if total>128_000_000 or ntiles>64: raise ValueError("bounded full FFN experiment exceeds local budget")
    out.mkdir(exist_ok=False)
    with path.open("rb") as f, (out/"manifest.txt").open("w",encoding="ascii",newline="\n") as manifest:
        manifest.write(f"RCTL1 {len(names)}\n")
        for i,name in enumerate(names):
            dims,typ,_=directory[name];rows,cols=dims[1],dims[0]
            manifest.write(f"{name} {rows} {cols}\n")
            for r in range(0,rows,2048):
                for c in range(0,cols,4096):
                    tile(f,size,base,directory[name],out/f"w-{i}-{r}-{c}.bin",r,c,min(2048,rows-r),min(4096,cols-c))
            print(f"spark_full_projection=yes tensor={name} rows={rows} cols={cols} ggml_type={typ}",flush=True)
    print(f"spark_full_ffn_fixture=yes projections={len(names)} tiles={ntiles} weights={total}",flush=True)

if __name__=="__main__":
    if len(sys.argv)==4 and sys.argv[1]=="--layer":
        extract_layer(pathlib.Path(sys.argv[2]),pathlib.Path(sys.argv[3]))
    else:
        path=pathlib.Path(os.environ.get("ROOTS_LLAMA_SPARK") or r"R:\models\llm\Spark-X2.6-4B-Q8_0.gguf")
        if not path.is_file(): raise SystemExit("local Spark GGUF not visible to worker")
        extract(path,pathlib.Path(sys.argv[1]))
