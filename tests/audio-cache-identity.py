"""Trusted-local immutable file fingerprints, with an explicit strict mode.

A cached SHA-256 is reused only when the resolved path, file ID, size,
modification time and change/creation time match. This is a local performance
cache, not authentication of attacker-controlled files. Strict mode rereads
every file. An identity changing while hashing is rejected.
"""
import hashlib
import json
import os
import pathlib
import tempfile
import threading
import concurrent.futures

def identity(path):
    p=pathlib.Path(path).resolve(strict=True)
    s=p.stat()
    return {"path":str(p),"dev":s.st_dev,"ino":s.st_ino,"size":s.st_size,
            "mtime_ns":s.st_mtime_ns,"ctime_ns":s.st_ctime_ns}

def atomic_json(path,value):
    path=pathlib.Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=path.name+".",dir=path.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as out: json.dump(value,out,sort_keys=True)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

class Fingerprints:
    def __init__(self,root,strict=False):
        self.root=pathlib.Path(root);self.strict=strict
        self.lock=threading.Lock();self.memory={}
    def digest(self,path):
        before=identity(path)
        key=hashlib.sha256(json.dumps(before,sort_keys=True).encode()).hexdigest()
        with self.lock:
            if key in self.memory: return self.memory[key]
        entry=self.root/(key+".json")
        value=None
        if not self.strict:
            try:
                saved=json.loads(entry.read_text(encoding="utf-8"))
                if saved["identity"]==before and len(saved["sha256"])==64:
                    int(saved["sha256"],16);value=saved["sha256"]
            except (OSError,ValueError,KeyError,TypeError): pass
        if value is None:
            h=hashlib.sha256()
            with pathlib.Path(before["path"]).open("rb") as stream:
                for block in iter(lambda:stream.read(8*1024*1024),b""): h.update(block)
            if identity(path)!=before: raise RuntimeError("file changed during fingerprinting")
            value=h.hexdigest()
            atomic_json(entry,{"identity":before,"sha256":value})
        elif identity(path)!=before: raise RuntimeError("file changed during fingerprint lookup")
        with self.lock: self.memory[key]=value
        return value
    def many(self,paths):
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4,max(1,len(paths)))) as pool:
            return list(pool.map(self.digest,paths))
