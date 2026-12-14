import hashlib
import os
import shutil

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def link_or_copy(src,dst):
    try:os.link(src,dst)
    except OSError:shutil.copyfile(src,dst)

def manifest(path,lines):
    path.write_text("RWC1 "+str(len(lines))+"\n"+"\n".join(lines)+"\n",encoding="ascii")

