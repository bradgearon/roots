#!/usr/bin/env python3
"""Exercise RFW1 against a running RAM or CUDA owner (no GUI dependencies)."""
import importlib.util
import os
import sys
from pathlib import Path
spec=importlib.util.spec_from_file_location("fabric_video",Path(__file__).with_name("fabric-video.py"))
video=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=video
spec.loader.exec_module(video)

def check(ok):
    if not ok:
        raise AssertionError("video tuner contract")

def main(path):
    r=next(x for x in video.regions(path) if x.name=="video_test")
    check(r.length==1024*1024 and r.commits==0)
    data,gen=video.snapshot(path,r,65532,8,True)
    check(data==bytes([7,0,0,0])*2 and gen==r.generation)
    # Exercise multi-packet and unaligned cross-segment reads.
    data,_=video.snapshot(path,r,65535,100003)
    check(data==(bytes([7,0,0,0])*25002)[3:100006])
    try:
        video.snapshot(path,r,r.length-1,2)
    except ValueError:
        pass
    else:
        raise AssertionError("out of range accepted")
    try:
        with video.connect(path,"READ video_test 0 8 "+"0"*32) as s:
            check(video.response(s).startswith(b"ERR WATCH stale publication generation"))
    except OSError:
        raise AssertionError("server failed stale generation response")
    check(video.frame_size("bgra",1920,1080)==8294400)
    check(video.frame_size("nv12",1280,720)==1382400)
    check(video.frame_size("nv12",3,3)==0)
    check(any(f=="jpeg" for _,f,_ in video.signatures(b"x"*10+b"\xff\xd8\xff\xe0")))
    check(any(f=="png" for _,f,_ in video.signatures(b"\x89PNG\r\n\x1a\n")))
    check(any(f=="h264" for _,f,_ in video.signatures(b"\x00\x00\x01\x67\xab\x00\x00\x01\x68\xcd\x00\x00\x01\x65\xef")))
    check(any(f=="mpegts" for _,f,_ in video.signatures((b"\x47"+bytes(187))*5)))
    check(video.signatures(bytes(4096))==[])
    print("video_snapshot_validated=yes multi_packet=yes generation_pinned=yes signatures=yes")

if __name__=="__main__":
    main(sys.argv[1])
