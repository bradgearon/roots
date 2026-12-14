"""Bounded local GGUF numerical-vocabulary survey and exact Q4_K fixture.
No model download, requantization, or upload. Only aggregate counts are logged.
"""
import argparse
import collections
import math
import pathlib
import runpy
import struct
import subprocess
import tempfile

CATALOG = runpy.run_path(str(pathlib.Path(__file__).resolve().parents[1] /
                              "computational-tensor" / "spark-fixture.py"))["catalog"]
FORMATS = {0:(1,4,"F32"),1:(1,2,"F16"),8:(32,34,"Q8_0"),
           12:(256,144,"Q4_K"),14:(256,210,"Q6_K"),24:(1,1,"I8"),
           25:(1,2,"I16"),26:(1,4,"I32"),27:(1,8,"I64"),
           28:(1,8,"F64"),30:(1,2,"BF16")}

def report(label, words, width):
    freq = collections.Counter(words)
    n, unique = sum(freq.values()), len(freq)
    if not n:
        return
    bits = (unique-1).bit_length()
    entropy = -sum((v/n)*math.log2(v/n) for v in freq.values())
    raw = n*width
    packed = (n*bits+7)//8 + unique*width
    selected = min(raw, packed) if unique <= 65536 else raw
    print(f"field={label} count={n} unique={unique} entropy_bits={entropy:.3f} "
          f"index_bits={bits} raw_bytes={raw} rnr2_file_bytes={selected+36} "
          f"payload_ratio={raw/selected:.3f}", flush=True)

def inspect(raw, typ, label):
    block, stride, name = FORMATS[typ]
    if block == 1:
        vals = [int.from_bytes(raw[i:i+stride],"little") for i in range(0,len(raw),stride)]
        report(label+".value", vals, stride)
        if typ in (0,1,28,30):
            mant, exp = {0:(23,8),1:(10,5),28:(52,11),30:(7,8)}[typ]
            report(label+".exponent", ((x>>mant)&((1<<exp)-1) for x in vals), 2)
            report(label+".mantissa", (x&((1<<mant)-1) for x in vals), (mant+7)//8)
        return
    blocks = [raw[i:i+stride] for i in range(0,len(raw),stride)]
    if typ == 8:
        report(label+".scale", (int.from_bytes(b[:2],"little") for b in blocks), 2)
        report(label+".q8", (v for b in blocks for v in b[2:]), 1)
        report(label+".vec4", (int.from_bytes(b[i:i+4],"little") for b in blocks for i in range(2,34,4)), 4)
    elif typ == 12:
        report(label+".scale", (int.from_bytes(b[:2],"little") for b in blocks), 2)
        report(label+".minimum", (int.from_bytes(b[2:4],"little") for b in blocks), 2)
        report(label+".scale_min_bytes", (v for b in blocks for v in b[4:16]), 1)
        report(label+".packed_nibbles", (v for b in blocks for v in b[16:]), 1)
        report(label+".packed_vec8", (int.from_bytes(b[i:i+4],"little") for b in blocks for i in range(16,144,4)), 4)
    elif typ == 14:
        report(label+".scale", (int.from_bytes(b[208:210],"little") for b in blocks), 2)
        report(label+".group_scales", (v for b in blocks for v in b[192:208]), 1)
        report(label+".quant_bytes", (v for b in blocks for v in b[:192]), 1)

def exact_read(f, pos, count, size):
    if pos<0 or count<0 or pos+count>size:
        raise ValueError("GGUF range out of file")
    f.seek(pos)
    data=f.read(count)
    if len(data)!=count:
        raise ValueError("short GGUF read")
    return data

def main():
    p=argparse.ArgumentParser()
    p.add_argument("model",type=pathlib.Path)
    p.add_argument("--exe",type=pathlib.Path,required=True)
    args=p.parse_args()
    size,base,entries,meta=CATALOG(args.model)
    if base>size:
        raise ValueError("truncated tensor base")
    seen=collections.Counter()
    q4=None
    with args.model.open("rb") as f:
        for name,(dims,typ,offset) in entries.items():
            if typ not in FORMATS or not dims or min(dims)<=0:
                continue
            block,stride,fmt=FORMATS[typ]
            if dims[0]%block:
                continue
            total=math.prod(dims)//block*stride
            if base+offset+total>size:
                raise ValueError("truncated tensor "+name)
            if typ==12 and len(dims)>=2 and dims[0]>=256 and dims[1]>=16 and q4 is None:
                q4=(name,dims,offset)
            if seen[typ]>=2:
                continue
            seen[typ]+=1
            count=min(total,(256*1024//stride)*stride)
            raw=exact_read(f,base+offset,count,size)
            print(f"tensor={name} type={fmt} sampled_bytes={count}",flush=True)
            inspect(raw,typ,fmt+"."+str(seen[typ]))
        if not seen:
            raise ValueError("no supported GGUF tensors")
        if q4:
            name,dims,offset=q4
            rows=min(dims[1],256)
            full_blocks=dims[0]//256
            blocks=min(full_blocks,16)
            with tempfile.TemporaryDirectory(prefix="rax-q4k-") as td:
                sample=pathlib.Path(td)/"q4k.bin"
                with sample.open("wb") as out:
                    out.write(struct.pack("<III",0x314b3451,rows,blocks))
                    for r in range(rows):
                        out.write(exact_read(f,base+offset+r*full_blocks*144,blocks*144,size))
                print(f"actual_q4k_tensor={name} rows={rows} cols={blocks*256}",flush=True)
                subprocess.run([str(args.exe.resolve()),"--q4k-sample",str(sample)],check=True)
        else:
            print("actual_q4k_sample=skipped reason=no_eligible_q4k_tensor",flush=True)
    print(f"gguf_survey=yes types={len(seen)} sampled_tensors={sum(seen.values())} q4k_executed={'yes' if q4 else 'no'}",flush=True)

if __name__=="__main__":
    main()
