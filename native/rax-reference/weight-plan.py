"""RSP1 bounded, exact weight-format planner. No model conversion/upload.
Run once on a local GGUF to select field-specific executable storage.
Entropy/zlib are archive-only comparisons; execution selection is independent.
"""
import argparse
import collections
import hashlib
import math
import pathlib
import random
import runpy
import struct
import subprocess
import tempfile
import zlib

# ggml type: name, weights per block, bytes per block, execution family,
# (field name, byte offset, byte length, word width in bytes).
# GGML K-block layouts use QK_K=256. Unknown types are not guessed.
FORMATS = {
    0: ("F32",1,4,"native_f32",()),
    1: ("F16",1,2,"native_f16",()),
    2: ("Q4_0",32,18,"nibble_dp4a",(("d",0,2,2),("qs",2,16,1))),
    3: ("Q4_1",32,20,"affine_nibble_dp4a",(("d",0,2,2),("m",2,2,2),("qs",4,16,1))),
    6: ("Q5_0",32,22,"highbit_dp4a",(("d",0,2,2),("qh",2,4,1),("qs",6,16,1))),
    7: ("Q5_1",32,24,"affine_highbit_dp4a",(("d",0,2,2),("m",2,2,2),("qh",4,4,1),("qs",8,16,1))),
    8: ("Q8_0",32,34,"native_dp4a",(("d",0,2,2),("qs",2,32,1))),
    10: ("Q2_K",256,84,"affine_2bit",(("scales",0,16,1),("qs",16,64,1),("d",80,2,2),("dmin",82,2,2))),
    11: ("Q3_K",256,110,"signed_3bit",(("hmask",0,32,1),("qs",32,64,1),("scales",96,12,1),("d",108,2,2))),
    12: ("Q4_K",256,144,"affine_nibble_dp4a",(("d",0,2,2),("dmin",2,2,2),("scales",4,12,1),("qs",16,128,1))),
    13: ("Q5_K",256,176,"affine_highbit_dp4a",(("d",0,2,2),("dmin",2,2,2),("scales",4,12,1),("qh",16,32,1),("qs",48,128,1))),
    14: ("Q6_K",256,210,"signed_6bit_dp4a",(("ql",0,128,1),("qh",128,64,1),("scales",192,16,1),("d",208,2,2))),
    24: ("I8",1,1,"native_int",()),
    25: ("I16",1,2,"native_int",()),
    26: ("I32",1,4,"native_int",()),
    27: ("I64",1,8,"native_int64_or_method",()),
    28: ("F64",1,8,"native_f64_or_method",()),
    30: ("BF16",1,2,"native_bf16",()),
}
FLOAT = {0:(23,8),1:(10,5),28:(52,11),30:(7,8)}
# Fixed-width, random-addressable fields. A range base is an integer
# bit-pattern base, not a change to the represented floating-point value.
FH = struct.Struct("<BBBBIIQ") # mode, original bits, index bits, reserved, count, entries, base
PH = struct.Struct("<4sHBBII") # magic, type, layout, fields, blocks, original bytes
LIMIT = 1024*1024

def pack(v,bits):
    if not bits:
        if any(v): raise ValueError("nonzero zero-width code")
        return b""
    out=bytearray(); acc=used=0
    mask=(1<<bits)-1
    for x in v:
        if x<0 or x>mask: raise ValueError("wide code")
        acc|=x<<used;used+=bits
        while used>=8:
            out.append(acc&255);acc>>=8;used-=8
    if used: out.append(acc)
    return bytes(out)

def unpack(raw,n,bits):
    if n<0 or n>LIMIT*8 or not 0<=bits<=64 or len(raw)!=(n*bits+7)//8:
        raise ValueError("packed geometry")
    if not bits: return [0]*n
    if n*bits%8 and raw[-1]>>(n*bits%8):
        raise ValueError("noncanonical padding")
    out=[];acc=used=p=0;mask=(1<<bits)-1
    for _ in range(n):
        while used<bits:
            acc|=raw[p]<<used;used+=8;p+=1
        out.append(acc&mask);acc>>=bits;used-=bits
    return out

def words(raw,width):
    if len(raw)%width: raise ValueError("word alignment")
    return [int.from_bytes(raw[i:i+width],"little") for i in range(0,len(raw),width)]

def field(v,width):
    n=len(v)
    if not n or not 1<=width<=64: raise ValueError("field geometry")
    best=(FH.pack(0,width,width,0,n,0,0)+pack(v,width),"raw")
    lo,hi=min(v),max(v);bits=(hi-lo).bit_length()
    if bits<width:
        c=FH.pack(1,width,bits,0,n,0,lo)+pack((x-lo for x in v),bits)
        if len(c)<len(best[0]): best=(c,"base_delta")
    unique=list(dict.fromkeys(v))
    k=len(unique);bits=(k-1).bit_length()
    if k<=65536 and (k*width+7)//8+(n*bits+7)//8<(n*width+7)//8:
        ids={x:i for i,x in enumerate(unique)}
        c=FH.pack(2,width,bits,0,n,k,0)+pack(unique,width)+pack((ids[x] for x in v),bits)
        if len(c)<len(best[0]): best=(c,"dictionary")
    return best

def decode_field(raw,count,width):
    if len(raw)<FH.size: raise ValueError("field truncated")
    mode,w,bits,res,n,k,base=FH.unpack_from(raw)
    if res or w!=width or n!=count or not 0<=bits<=w or not n or n>LIMIT*8:
        raise ValueError("field header")
    payload=raw[FH.size:]
    if mode==0 and bits==w and not k and not base: return unpack(payload,n,w)
    if mode==1 and not k:
        v=[base+x for x in unpack(payload,n,bits)]
        if max(v)>=(1<<w): raise ValueError("delta overflow")
        return v
    if mode==2 and 1<=k<=65536 and bits==(k-1).bit_length() and not base:
        p=(k*w+7)//8
        d=unpack(payload[:p],k,w);ids=unpack(payload[p:],n,bits)
        if len(set(d))!=k or max(ids)>=k: raise ValueError("invalid dictionary")
        return [d[i] for i in ids]
    raise ValueError("field mode")

def layout_fields(typ,raw,layout):
    name,block,stride,route,parts=FORMATS[typ]
    if layout==1 and typ in FLOAT:
        m,e=FLOAT[typ];v=words(raw,stride)
        return [("mantissa",m,[x&((1<<m)-1) for x in v]),
                ("exponent",e,[(x>>m)&((1<<e)-1) for x in v]),
                ("sign",1,[x>>(m+e) for x in v])]
    if layout==1 and parts:
        fields=[]
        for label,off,size,w in parts:
            b=b"".join(raw[i+off:i+off+size] for i in range(0,len(raw),stride))
            # Half-precision scale fields: compress the full bit patterns
            # or their exponent separately in another candidate layout.
            fields.append((label,w*8,words(b,w)))
        return fields
    if layout==2 and parts:
        fields=[]
        for label,off,size,w in parts:
            b=b"".join(raw[i+off:i+off+size] for i in range(0,len(raw),stride))
            v=words(b,w)
            if w==2:
                fields.extend([(label+".mantissa",10,[x&1023 for x in v]),
                               (label+".exponent",5,[(x>>10)&31 for x in v]),
                               (label+".sign",1,[x>>15 for x in v])])
            else: fields.append((label,w*8,v))
        return fields
    raise ValueError("unsupported field layout")

def schema(typ,n,layout):
    _,_,stride,_,parts=FORMATS[typ]
    if layout==1 and typ in FLOAT:
        m,e=FLOAT[typ];return [(n,m),(n,e),(n,1)]
    if layout in (1,2) and parts:
        s=[]
        for _,off,size,w in parts:
            if layout==2 and w==2: s.extend([(n*size//w,10),(n*size//w,5),(n*size//w,1)])
            else:s.append((n*size//w,w*8))
        return s
    raise ValueError("unknown layout")

def combine(typ,n,layout,values):
    _,_,stride,_,parts=FORMATS[typ]
    if layout==1 and typ in FLOAT:
        m,e=FLOAT[typ];a,b,c=values
        return b"".join((x|(y<<m)|(z<<(m+e))).to_bytes(stride,"little") for x,y,z in zip(a,b,c))
    raw=bytearray(n*stride);p=0
    for _,off,size,w in parts:
        if layout==2 and w==2:
            a,b,c=values[p:p+3];p+=3
            v=[x|(y<<10)|(z<<15) for x,y,z in zip(a,b,c)]
        else:v=values[p];p+=1
        data=b"".join(x.to_bytes(w,"little") for x in v)
        for i in range(n):raw[i*stride+off:i*stride+off+size]=data[i*size:(i+1)*size]
    return bytes(raw)

def encode(typ,raw):
    _,_,stride,_,parts=FORMATS[typ]
    if not raw or len(raw)>LIMIT or len(raw)%stride: raise ValueError("page geometry")
    n=len(raw)//stride
    def wrap(layout,entries,payload):
        b=PH.pack(b"RSP1",typ,layout,entries,n,len(raw))+payload
        return b+hashlib.sha256(b).digest()
    best=(wrap(0,0,raw),["literal"])
    # Whole exact scalar words also deserve dictionary/range evaluation.
    if not parts:
        z,mode=field(words(raw,stride),stride*8)
        c=wrap(3,1,struct.pack("<I",len(z))+z)
        if len(c)<len(best[0]):best=(c,["value:"+mode])
    for layout in ([1,2] if parts else [1] if typ in FLOAT else []):
        fs=layout_fields(typ,raw,layout);payload=bytearray();modes=[]
        for label,width,v in fs:
            z,mode=field(v,width);payload.extend(struct.pack("<I",len(z)));payload.extend(z)
            modes.append(label+":"+mode)
        c=wrap(layout,len(fs),payload)
        if len(c)<len(best[0]):best=(c,modes)
    return best

def decode(page):
    if len(page)<PH.size+32 or len(page)>LIMIT+65536: raise ValueError("page size")
    if hashlib.sha256(page[:-32]).digest()!=page[-32:]:raise ValueError("page checksum")
    magic,typ,layout,nf,n,size=PH.unpack_from(page)
    if magic!=b"RSP1" or typ not in FORMATS or not 0<size<=LIMIT or n*FORMATS[typ][2]!=size:
        raise ValueError("page geometry")
    payload=page[PH.size:-32]
    if layout==0:
        if nf or len(payload)!=size:raise ValueError("literal extent")
        return payload
    stride=FORMATS[typ][2]
    if layout==3:
        if FORMATS[typ][4]:raise ValueError("scalar layout on quant block")
        spec=[(n,stride*8)]
    else:spec=schema(typ,n,layout)
    if nf!=len(spec):raise ValueError("field count")
    v=[];p=0
    for count,width in spec:
        if len(payload)-p<4:raise ValueError("field prefix")
        length=struct.unpack_from("<I",payload,p)[0];p+=4
        if length>len(payload)-p:raise ValueError("field extent")
        v.append(decode_field(payload[p:p+length],count,width));p+=length
    if p!=len(payload):raise ValueError("trailing data")
    if layout==3:return b"".join(x.to_bytes(stride,"little") for x in v[0])
    return combine(typ,n,layout,v)

def check():
    rng=random.Random(71)
    # Force each exact field mode, including a zero-width delta and a
    # dictionary whose sparse values cannot use narrow numeric deltas.
    for v,width,expected in [([5]*1024,64,"base_delta"),
                             ([2**50+(i%7) for i in range(1024)],64,"base_delta"),
                             ([0,2**63,2**64-1]*1024,64,"dictionary"),
                             (list(range(256)),8,"raw")]:
        raw,mode=field(v,width)
        if mode!=expected or decode_field(raw,len(v),width)!=v:raise ValueError("field mode test")
    for typ,(_,_,stride,_,parts) in FORMATS.items():
        if parts:
            cover=[0]*stride
            for _,off,size,w in parts:
                assert size%w==0
                for i in range(off,off+size):cover[i]+=1
            assert all(x==1 for x in cover)
        for raw in (rng.randbytes(stride*41),bytes(stride*313),rng.randbytes(stride)*313):
            p,_=encode(typ,raw)
            if decode(p)!=raw:raise ValueError("roundtrip")
            # Verify every structured candidate, even when it would lose
            # to literal fallback in the optimizer.
            for layout in ([1,2] if parts else [1] if typ in FLOAT else []):
                fs=layout_fields(typ,raw,layout)
                values=[]
                for label,width,v in fs:
                    z,_=field(v,width);values.append(decode_field(z,len(v),width))
                if combine(typ,len(raw)//stride,layout,values)!=raw:raise ValueError("layout roundtrip")
            try:decode(p[:-1]+bytes([p[-1]^1]))
            except ValueError:pass
            else:raise ValueError("corruption accepted")
    print(f"rsp1_exact_roundtrip=yes supported_formats={len(FORMATS)}",flush=True)

def survey(path,sample_kib,samples,gpu_exe=None,gpu_rows=1024,runtime_only=False):
    catalog=runpy.run_path(str(pathlib.Path(__file__).resolve().parents[1]/"computational-tensor"/"spark-fixture.py"))["catalog"]
    size,base,entries,_=catalog(path);seen=collections.Counter();unknown=collections.Counter()
    total=collections.defaultdict(lambda:[0,0,0,0]);gpu_samples={}
    inventory=collections.defaultdict(lambda:[0,0,0])
    gpu_types=(2,3,6,7,8,12,13,14)
    with path.open("rb") as f:
        for name,(dims,typ,offset) in entries.items():
            if typ not in FORMATS:unknown[typ]+=1;continue
            label,block,stride,route,_=FORMATS[typ]
            if not dims or min(dims)<=0 or dims[0]%block:raise ValueError("invalid tensor geometry "+name)
            n=math.prod(dims)//block
            if base+offset+n*stride>size:raise ValueError("truncated tensor "+name)
            stats=inventory[label];stats[0]+=1;stats[1]+=n*block;stats[2]+=n*stride
            # One dense and one expert/stacked matrix per type, where
            # present. A rank-three/four sample is from its first matrix.
            if typ in gpu_types and len(dims)>=2 and dims[1]>=16:
                key=(typ,2 if len(dims)==2 else 3)
                if key not in gpu_samples:gpu_samples[key]=(name,dims,offset)
            if seen[typ]>=samples:continue
            seen[typ]+=1
            count=min(n,max(1,sample_kib*1024//stride))
            # Alternate beginning and middle; do not estimate whole-model
            # savings from a single selected tensor.
            start=0 if seen[typ]%2 else (n-count)//2
            f.seek(base+offset+start*stride);raw=f.read(count*stride)
            if len(raw)!=count*stride:raise ValueError("short sample")
            p,modes=encode(typ,raw)
            if decode(p)!=raw:raise ValueError("actual GGUF parity")
            arch=len(zlib.compress(raw,1))
            a=total[label];a[0]+=len(raw);a[1]+=len(p);a[2]+=arch;a[3]+=count*block
            print(f"tensor={name} type={label} original_bytes={len(raw)} exact_page_bytes={len(p)} "
                  f"archive_only_zlib_bytes={arch} execution_family={route} "
                  f"layout={PH.unpack_from(p)[2]} fields={','.join(modes)} exact=yes",flush=True)
        if gpu_exe:
            with tempfile.TemporaryDirectory(prefix="rax-quant-") as td:
                for (typ,rank),(name,dims,offset) in gpu_samples.items():
                    label,block,stride,_,_=FORMATS[typ]
                    rows=min(gpu_rows,dims[1]);full_blocks=dims[0]//block;blocks=min(full_blocks,4096//block)
                    out=pathlib.Path(td)/f"{label}-{rank}.bin"
                    with out.open("wb") as q:
                        q.write(struct.pack("<4sIII",b"RQS1",typ,rows,blocks))
                        for r in range(rows):
                            f.seek(base+offset+r*full_blocks*stride)
                            raw=f.read(blocks*stride)
                            if len(raw)!=blocks*stride:raise ValueError("short quant sample")
                            q.write(raw)
                    print(f"gpu_sample={name} type={label} rank={len(dims)} rows={rows} cols={blocks*block}",flush=True)
                    subprocess.run([str(gpu_exe.resolve()),"--runtime-sample" if runtime_only else "--quant-sample",str(out)],check=True)
                for typ in gpu_types:
                    if typ in seen and not any(k[0]==typ for k in gpu_samples):print(f"gpu_sample={FORMATS[typ][0]} skipped=no_eligible_matrix",flush=True)
    if not total:raise ValueError("no eligible samples")
    known=sum(x[2] for x in inventory.values())
    for label,(tensors,weights,source_bytes) in sorted(inventory.items(),key=lambda x:-x[1][2]):
        print(f"inventory={label} tensors={tensors} weights={weights} source_bytes={source_bytes} "
              f"percent_of_known_tensor_bytes={100*source_bytes/known:.4f}",flush=True)
    for typ,(raw,packed,arch,weights) in total.items():
        print(f"strategy={typ} sampled_weights={weights} raw_bytes={raw} rsp1_bytes={packed} "
              f"sample_ratio={raw/packed:.4f} archive_only_ratio={raw/arch:.4f}",flush=True)
    print(f"weight_plan_validated=yes sampled_types={len(total)} unsupported_type_counts={dict(unknown)}",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",type=pathlib.Path,nargs="?")
    p.add_argument("--sample-kib",type=int,default=64)
    p.add_argument("--samples-per-type",type=int,default=2)
    p.add_argument("--gpu-exe",type=pathlib.Path)
    p.add_argument("--gpu-rows",type=int,default=1024,help="bounded rows per dense/expert matrix, 16..4096")
    p.add_argument("--runtime-only",action="store_true",help="test FP32 runtime routes instead of repeating int8 route tuning")
    a=p.parse_args()
    if not 1<=a.sample_kib<=1024 or not 1<=a.samples_per_type<=8 or not 16<=a.gpu_rows<=4096:raise SystemExit("sample bounds")
    check()
    if a.runtime_only and not a.gpu_exe:raise SystemExit("--runtime-only requires --gpu-exe")
    if a.model:survey(a.model,a.sample_kib,a.samples_per_type,a.gpu_exe,a.gpu_rows,a.runtime_only)
    elif a.gpu_exe:raise SystemExit('--gpu-exe requires model')
