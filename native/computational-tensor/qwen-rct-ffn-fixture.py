"""Extract a complete original Qwen SwiGLU FFN using the shared GGUF importer."""
import argparse
import pathlib
import runpy

shared=runpy.run_path(str(pathlib.Path(__file__).with_name("spark-fixture.py")))
catalog,tile=shared["catalog"],shared["tile"]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=pathlib.Path)
    p.add_argument("output",type=pathlib.Path)
    p.add_argument("--stack",choices=("talker","code_pred"),default="code_pred")
    p.add_argument("--layer",type=int,default=0)
    a=p.parse_args()
    if not 0<=a.layer<48: p.error("layer range")
    size,base,directory,_=catalog(a.model)
    names=[f"{a.stack}.blk.{a.layer}.ffn_{role}.weight" for role in ("gate","up","down")]
    entries=[directory[name] for name in names]
    dims=[e[0] for e in entries]
    if any(len(d)!=2 or min(d)<256 or max(d)>16384 or d[0]%256 or d[1]%256 for d in dims):
        raise ValueError("unsupported Qwen RFF1 geometry")
    hidden,inner=dims[0]
    if dims!=[[hidden,inner],[hidden,inner],[inner,hidden]]:
        raise ValueError("invalid SwiGLU geometry")
    if any(e[1]!=8 for e in entries):
        raise ValueError("initial qualification requires original Q8_0")
    if sum(d[0]*d[1] for d in dims)>64_000_000:
        raise ValueError("FFN fixture budget")
    a.output.mkdir(exist_ok=False,parents=True)
    with a.model.open("rb") as f,(a.output/"geometry.txt").open("w",encoding="ascii") as meta:
        meta.write(f"QWFFN1 {hidden} {inner}\n")
        for role,entry in enumerate(entries):
            cols,rows=entry[0]
            raw_bytes=rows*(cols//32)*34
            if base+entry[2]+raw_bytes>size: raise ValueError("Q8 extent")
            f.seek(base+entry[2])
            with (a.output/f"q8-{role}.bin").open("wb") as raw:
                left=raw_bytes
                while left:
                    data=f.read(min(left,8*1024*1024))
                    if not data: raise ValueError("Q8 short read")
                    raw.write(data);left-=len(data)
            for r in range(0,rows,2048):
                for c in range(0,cols,4096):
                    tile(f,size,base,entry,a.output/f"w-{role}-{r}-{c}.bin",
                         r,c,min(2048,rows-r),min(4096,cols-c))
    print(f"qwen_rct_ffn_fixture=yes stack={a.stack} layer={a.layer} hidden={hidden} inner={inner} source=Q8_0",flush=True)
if __name__=="__main__":
    main()
