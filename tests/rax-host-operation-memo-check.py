#!/usr/bin/env python3
"""Check the exact RAX host-operation wire protocol, growth and restart reuse."""
import argparse
import pathlib
import struct
import subprocess
import tempfile

def read_exact(pipe,n):
    data=bytearray()
    while len(data)<n:
        chunk=pipe.read(n-len(data))
        if not chunk: raise RuntimeError("cache worker closed its channel")
        data.extend(chunk)
    return bytes(data)

class Client:
    def __init__(self,exe,directory,identity):
        self.proc=subprocess.Popen([str(exe),str(directory),identity,"1"],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        if read_exact(self.proc.stdout,4)!=b"ROM1": raise RuntimeError("cache ready")
    def lookup(self,x,n):
        self.proc.stdin.write(b"L"+struct.pack("<II",len(x),n)+struct.pack("<"+"I"*len(x),*x))
        self.proc.stdin.flush()
        reply=read_exact(self.proc.stdout,1)
        if reply==b"M": return None
        if reply!=b"H": raise RuntimeError("cache lookup")
        return struct.unpack("<"+"I"*n,read_exact(self.proc.stdout,4*n))
    def save(self,y):
        self.proc.stdin.write(b"S"+struct.pack("<"+"I"*len(y),*y));self.proc.stdin.flush()
        if read_exact(self.proc.stdout,1)!=b"K": raise RuntimeError("cache save")
    def stats(self):
        self.proc.stdin.write(b"I");self.proc.stdin.flush()
        if read_exact(self.proc.stdout,1)!=b"K": raise RuntimeError("cache stats")
        return struct.unpack("<8Q",read_exact(self.proc.stdout,64))
    def close(self):
        self.proc.stdin.write(b"Q");self.proc.stdin.flush()
        self.proc.stdin.close()
        if self.proc.wait(timeout=60)!=0: raise RuntimeError("cache shutdown")
        self.proc.stdout.close()

def check(exe):
    with tempfile.TemporaryDirectory(prefix="roots-rax-operation-test-") as root:
        directory=pathlib.Path(root)/"memo";identity="a"*64
        worker=Client(exe,directory,identity)
        try:
            for i in range(128):
                x=(i,0x80000000,0x3f800000);y=(i^0x12345678,i)
                assert worker.lookup(x,2) is None
                worker.save(y)
                assert worker.lookup(x,2)==y
            assert worker.lookup((0,0,0x3f800000),2) is None
            worker.save((7,8))
            assert worker.lookup((0,0x80000000,0x3f800000),1) is None
            worker.save((9,))
            stats=worker.stats()
            assert stats[3]==130 and stats[1]==128 and stats[2]<stats[7],stats
        finally: worker.close()
        worker=Client(exe,directory,identity)
        try:
            for i in range(128):
                assert worker.lookup((i,0x80000000,0x3f800000),2)==(i^0x12345678,i)
            assert worker.lookup((0,0,0x3f800000),2)==(7,8)
            assert worker.lookup((0,0x80000000,0x3f800000),1)==(9,)
            stats=worker.stats()
            assert stats[0]==130 and stats[1]==130 and stats[4]==130,stats
            print("roots_host_operation_persistence=yes restored_records=130 hits=130/130",flush=True)
        finally: worker.close()

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--exe",type=pathlib.Path,required=True)
    check(parser.parse_args().exe.resolve())
