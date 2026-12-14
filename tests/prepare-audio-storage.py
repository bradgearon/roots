"""Prepare reusable trusted-local striped RootsMap generations with source identity."""
import argparse
import hashlib
import json
import pathlib
import shlex
import subprocess
import uuid

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def shard_inventory(map_path):
    with map_path.open("r",encoding="utf-8") as f:
        magic,size,stripe,lanes,regions=f.readline().split()
        if magic!="ROOTS_STRIPE_1" or not 1<=int(lanes)<=16:
            raise ValueError("RootsMap header")
        result=[]
        for _ in range(int(lanes)):
            paths=shlex.split(f.readline(),posix=True)
            if len(paths)!=1: raise ValueError("RootsMap shard path")
            p=pathlib.Path(paths[0]);st=p.stat()
            result.append({"path":str(p),"size":st.st_size,"mtime_ns":st.st_mtime_ns})
    return result

def prepare(exe,cache,models,dirs,fingerprints=None):
    dirs=[p.resolve(strict=True) for p in dirs]
    if not 2<=len(dirs)<=8 or len(set(dirs))!=len(dirs) or not all(p.is_dir() for p in dirs):
        raise ValueError("supply 2..8 existing distinct storage directories")
    if len(set(p.name for p in models))!=len(models):
        raise ValueError("model basenames must be distinct")
    hashes=fingerprints.many(models) if fingerprints is not None else [digest(p) for p in models]
    sources=[{"name":p.name,"size":p.stat().st_size,"sha256":h} for p,h in zip(models,hashes)]
    profile={"version":1,"sources":sources,"dirs":[str(p) for p in dirs]}
    key=hashlib.sha256(json.dumps(profile,sort_keys=True).encode()).hexdigest()
    cache.mkdir(parents=True,exist_ok=True)
    folder=cache/key
    current=cache/(key+".current")
    if current.is_file():
        name=current.read_text(encoding="ascii").strip()
        if name.startswith(key) and pathlib.Path(name).name==name: folder=cache/name
    folder.mkdir(parents=True,exist_ok=True)
    # Existing caches are reused only if both source identity and the owned
    # manifest/shard metadata match. The initial native build creates private
    # stripe generations; never overwrite an existing unrelated manifest.
    good=True
    for p in models:
        m=folder/(p.name+".rootsmap")
        try:
            saved=json.loads(m.with_suffix(".identity.json").read_text())
            good=good and saved=={"manifest_sha256":digest(m),"shards":shard_inventory(m)}
        except (OSError,ValueError,KeyError):
            good=False
    if good:
        print("audio_rootsmap_cache=hit",flush=True);return folder
    # A fresh generation avoids modifying a previous valid cache.
    if any(folder.iterdir()):
        folder=cache/(key+"-"+uuid.uuid4().hex);folder.mkdir()
    for p,identity in zip(models,sources):
        m=folder/(p.name+".rootsmap")
        command=[str(exe),"prepare",str(p),str(m)]
        for d in dirs: command.extend((str(d),"1"))
        subprocess.run(command,check=True,stdout=subprocess.DEVNULL)
        if digest(p)!=identity["sha256"]:
            raise RuntimeError("source changed during stripe preparation")
        m.with_suffix(".identity.json").write_text(json.dumps({"manifest_sha256":digest(m),"shards":shard_inventory(m)}))
    pending=current.with_name(current.name+"."+uuid.uuid4().hex+".tmp")
    pending.write_text(folder.name,encoding="ascii");pending.replace(current)
    print("audio_rootsmap_cache=prepared",flush=True)
    return folder

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe",required=True,type=pathlib.Path)
    p.add_argument("--cache",required=True,type=pathlib.Path)
    p.add_argument("--model",action="append",required=True,type=pathlib.Path)
    p.add_argument("--stripe-dir",action="append",required=True,type=pathlib.Path)
    a=p.parse_args()
    print(prepare(a.exe,a.cache,a.model,a.stripe_dir))

if __name__=="__main__":main()
