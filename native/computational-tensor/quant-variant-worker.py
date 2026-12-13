"""Inventory and test installed GGUF formats, including mixed and sharded models.

Only bounded source rows are dequantized by the pinned GGML ABI. No
downloads, no full-model allocation, no changes to user model files.
"""
import argparse
import os
import pathlib
import runpy
import subprocess
import sys
import tempfile

def checked_catalog(catalog, p, supported):
    size, base, directory, meta = catalog(p)
    if base>size: raise ValueError("GGUF data offset")
    # Verify all tensors whose type has a known row decoder. Reject
    # partially downloaded files rather than treating them as ready.
    for dims, typ, offset in directory.values():
        if not dims or not all(d>0 for d in dims):raise ValueError("tensor extent")
        if typ not in supported:continue
        _, block, width=supported[typ]
        if dims[0]%block:raise ValueError("tensor row alignment")
        total=dims[0]//block*width
        for d in dims[1:]:total*=d
        if base+offset+total>size:raise ValueError("incomplete GGUF tensor")
    return size,base,directory,meta

def files(root):
    found=set()
    for start in [root/"llm",root]:
        if not start.is_dir():continue
        visited=0
        for parent,dirs,names in os.walk(start,followlinks=False):
            visited+=1
            if visited>1024:return
            p=pathlib.Path(parent)
            dirs[:]=sorted(d for d in dirs if not d.startswith((".","$")) and not (p/d).is_symlink() and not getattr(p/d,"is_junction",lambda:False)())
            if len(p.relative_to(start).parts)>=4:dirs[:]=[]
            for n in sorted(names):
                f=p/n
                if f.suffix.lower()!=".gguf" or f.is_symlink() or f in found:continue
                found.add(f);yield f
                if len(found)>=256:return

def main():
    if sys.platform!="win32" or os.environ.get("RUNNER_NAME","").upper()!="GRASSHOPPAH":raise SystemExit("unauthorized worker")
    ap=argparse.ArgumentParser()
    ap.add_argument("importer",type=pathlib.Path)
    ap.add_argument("benchmark",type=pathlib.Path)
    args=ap.parse_args()
    catalog=runpy.run_path(str(pathlib.Path(__file__).with_name("spark-fixture.py")))["catalog"]
    result=subprocess.check_output([str(args.importer),"--types"],text=True)
    supported={}
    for line in result.splitlines():
        if not line.startswith("type "):continue
        _,id,name,block,width=line.split()
        supported[int(id)]=(name,int(block),int(width))
    if not supported:raise RuntimeError("no supported GGML type traits")
    print("quant_decoder_registry="+",".join(v[0] for v in supported.values()),flush=True)
    selected={};model_count=0;unknown=set()
    for p in files(pathlib.Path("R:/models")):
        try:size,base,directory,meta=checked_catalog(catalog,p,supported)
        except (OSError,ValueError,UnicodeError,OverflowError) as e:
            print(f"quant_file_skipped=yes filename={p.name} reason={type(e).__name__}",flush=True);continue
        model_count+=1
        arch=meta.get("general.architecture","")
        experts=meta.get(arch+".expert_count",0)
        types={typ for dims,typ,offset in directory.values()}
        unknown.update(types-supported.keys())
        print(f"quant_file=yes filename={p.name} bytes={size} architecture={arch} experts={experts} split_count={meta.get('split.count',1)} types="+",".join(supported[t][0] if t in supported else f"unsupported:{t}" for t in sorted(types)),flush=True)
        for name,(dims,typ,offset) in directory.items():
            if typ not in supported or len(dims) not in (2,3) or dims[0]<256 or dims[1]<32:continue
            t,block,width=supported[typ]
            import math
            alignment=math.lcm(block,256)
            cols=min(dims[0],1024)//alignment*alignment
            if not cols:continue
            # Prefer actual routed expert tensors, then ordinary FFN.
            priority=0 if len(dims)==3 and "_exps" in name else 1 if "ffn" in name else 2
            # Test one real slice per type and distinguish expert vs dense.
            key=(typ,priority==0)
            candidate=(priority,p.name,name,p,base+offset,dims,min(dims[1],128),cols)
            if key not in selected or candidate[:3]<selected[key][:3]:selected[key]=candidate
    print(f"quant_inventory=yes files={model_count} selected_formats={len(selected)} unsupported_ids={','.join(map(str,sorted(unknown))) or 'none'}",flush=True)
    if not selected:raise RuntimeError("no complete decodable local model tensors")
    with tempfile.TemporaryDirectory(prefix="roots-quant-",dir=os.environ["RUNNER_TEMP"]) as tmp:
        for (typ,is_expert),(_,filename,name,p,offset,dims,rows,cols) in sorted(selected.items()):
            t,block,width=supported[typ]
            expert_count=dims[2] if len(dims)==3 else 1
            expert=expert_count//2 if is_expert else 0
            out=pathlib.Path(tmp)/"tile.bin"
            print(f"quant_tile_source=yes type={t} file={filename} tensor={name} expert={expert} total_experts={expert_count}",flush=True)
            subprocess.run([str(args.importer),str(p),str(out),str(typ),str(offset),str(dims[0]),str(dims[1]),str(expert_count),str(expert),str(rows),str(cols)],check=True,timeout=60)
            subprocess.run([str(args.benchmark),str(out),t,str(rows*cols//block*width)],check=True,timeout=240)
            out.unlink()
    print("quant_variant_qualification=yes local_tiles_removed=yes",flush=True)

if __name__=="__main__":main()
