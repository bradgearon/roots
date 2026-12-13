#!/usr/bin/env python3
"""Tune into recognizable video in explicitly exported Roots Fabric publications."""
import argparse
import dataclasses
import hashlib
import math
import os
import re
import shutil
import socket
import subprocess
import time

MAX_FRAME = 8 * 1024 * 1024
PROBE = 64 * 1024
PACKET = 128 * 1024
FORMATS = ("bgra", "rgba", "bgr24", "rgb24", "nv12", "yuv420p", "gray")
RESOLUTIONS = ((1920,1080),(1280,720),(2560,1440),(3840,2160),
               (1024,768),(800,600),(640,480),(720,480),(720,576),
               (854,480),(960,540),(1366,768),(256,256))
NAME = re.compile(r"[A-Za-z_][A-Za-z_0-9]{0,47}\Z")
GEN = re.compile(r"[0-9a-f]{32}\Z")


@dataclasses.dataclass(frozen=True)
class Region:
    name: str
    generation: str
    length: int
    segment: int
    instance: str
    hot: int
    hot_length: int
    commits: int


@dataclasses.dataclass(frozen=True)
class Candidate:
    region: Region
    offset: int
    size: int
    fmt: str
    width: int
    height: int
    score: float

    @property
    def key(self):
        return (self.region.name, self.region.instance, self.offset,
                self.fmt, self.width, self.height)


def connect(path, command):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    try:
        s.settimeout(5)
        s.connect(path)
        # Same-UID endpoint, as in fabric-submit. Never forward over TCP.
        import struct
        _, uid, _ = struct.unpack("3i", s.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        if uid != os.geteuid():
            raise ValueError("Fabric owner UID mismatch")
        p = ("RFW1 " + command).encode("ascii")
        if s.send(p) != len(p):
            raise OSError("short request")
        return s
    except BaseException:
        s.close()
        raise


def response(s):
    p, _, flags, _ = s.recvmsg(PACKET)
    if not p or flags & socket.MSG_TRUNC:
        raise ValueError("truncated Fabric response")
    return p


def regions(path):
    with connect(path, "LIST") as s:
        lines = response(s).decode("ascii").splitlines()
    if not lines or lines[0] != "OK WATCH LIST":
        raise ValueError(" ".join(lines) or "No owner response")
    out = []
    for line in lines[1:]:
        name, gen, length, segment, instance, hot, hot_length, commits = line.split()
        if not NAME.fullmatch(name) or not GEN.fullmatch(gen) or not GEN.fullmatch(instance):
            raise ValueError("invalid publication metadata")
        n, seg, at, count, k = map(int, (length, segment, hot, hot_length, commits))
        if n <= 0 or min(seg, at, count, k) < 0 or at > n or count > n-at:
            raise ValueError("invalid publication geometry")
        out.append(Region(name, gen, n, seg, instance, at, count, k))
    return out


def snapshot(path, region, offset, length, pinned=False):
    if not 0 <= offset < region.length or not 0 < length <= min(MAX_FRAME, region.length-offset):
        raise ValueError("invalid snapshot range")
    command = f"READ {region.name} {offset} {length}"
    if pinned:
        command += " " + region.generation
    with connect(path, command) as s:
        header = response(s).decode("ascii").split()
        if len(header) != 9 or header[:3] != ["OK","WATCH","DATA"]:
            raise ValueError(" ".join(header))
        _, _, _, name, gen, instance, total, at, n = header
        if (name != region.name or instance != region.instance or not GEN.fullmatch(gen)
                or (pinned and gen != region.generation)
                or (int(total), int(at), int(n)) != (region.length, offset, length)):
            raise ValueError("publication replaced or inconsistent snapshot")
        data = bytearray()
        deadline = time.monotonic() + 5
        while len(data) < length:
            if time.monotonic() > deadline:
                raise TimeoutError("snapshot deadline")
            p = response(s)
            if len(p) > length-len(data):
                raise ValueError("excess snapshot payload")
            data.extend(p)
    return bytes(data), gen


def frame_size(fmt, w, h):
    if fmt in ("bgra","rgba"):
        return w*h*4
    if fmt in ("bgr24","rgb24"):
        return w*h*3
    if fmt in ("nv12","yuv420p"):
        if w%2 or h%2:
            return 0
        return w*h*3//2
    return w*h


def signatures(data):
    """Candidate signatures, not proof of a complete decodable stream."""
    hits = []
    for fmt, magic in (("jpeg",b"\xff\xd8\xff"),("png",b"\x89PNG\r\n\x1a\n")):
        start = 0
        for _ in range(3):
            i = data.find(magic,start)
            if i < 0:
                break
            hits.append((i,fmt,100.0))
            start = i+len(magic)
    # Validate groups of Annex-B NAL unit types, not isolated start codes.
    nal = list(re.finditer(b"\x00\x00\x00?\x01",data))
    for fmt in ("h264","hevc"):
        found = {}
        for m in nal[:2048]:
            i = m.end()
            if i+1 >= len(data) or data[i]&128:
                continue
            t = data[i]&31 if fmt=="h264" else (data[i]>>1)&63
            if fmt=="hevc" and not data[i+1]&7:
                continue
            found.setdefault(t,m.start())
        need = (7,8,5) if fmt=="h264" else (32,33,34)
        if all(t in found for t in need) and (fmt=="h264" or any(t in found for t in (19,20,21))):
            hits.append((min(found[t] for t in need),fmt,95.0))
    for i in range(min(188,len(data))):
        if i+188*4 < len(data) and all(data[i+188*j]==0x47 for j in range(5)):
            hits.append((i,"mpegts",90.0))
            break
    i = data.find(b"ftyp")
    if i>=4 and 8<=int.from_bytes(data[i-4:i],"big")<=4096:
        hits.append((i-4,"mp4",90.0))
    return hits


def raw_score(data, fmt, w, h, np):
    """Score local image structure; never describe a guess as detected format."""
    channels = 4 if fmt in ("bgra","rgba") else 3 if fmt in ("bgr24","rgb24") else 1
    row = w*channels
    rows = min(h,len(data)//row)
    if rows<4:
        return None
    image=np.frombuffer(data,dtype=np.uint8,count=rows*row).reshape(rows,w,channels)
    color=image[:,:,:min(channels,3)].astype(np.float32)
    spread=float(color.std())
    if spread<3:
        return None
    horizontal=float(np.abs(color[:,1:]-color[:,:-1]).mean())
    vertical=float(np.abs(color[1:]-color[:-1]).mean())
    if max(horizontal,vertical)>max(12,spread*.75):
        return None
    if max(horizontal,vertical)<.1:
        return None
    score=35+25*(1-min(1,(horizontal+vertical)/(2*spread)))
    if channels==4:
        alpha=image[:,:,3]
        opaque=float(np.mean((alpha==255)|(alpha==0)))
        if opaque<.85:
            return None
        score+=10*opaque
    return score


def scan(path, np, preferred=None, manual=None, explicit_offset=None):
    current=regions(path)
    # Recently committed writable ranges are hints, not proof of changes.
    current.sort(key=lambda r:(r.name==preferred,r.commits,r.hot_length),reverse=True)
    candidates=[]
    probes={}
    remaining=64
    for r in current[:16]:
        offsets=list(dict.fromkeys([r.hot,0]+
            [min(r.length-1,r.length*i//4) for i in (1,2,3)]))
        if r.segment and r.hot:
            offsets.insert(1,r.hot//r.segment*r.segment)
        if explicit_offset is not None and r.name==preferred:
            offsets.insert(0,explicit_offset)
        for at in dict.fromkeys(offsets):
            if remaining<=0:
                break
            remaining-=1
            if not 0<=at<r.length:
                continue
            try:
                data,gen=snapshot(path,r,at,min(PROBE,r.length-at))
                probes[(r.name,at)]=(r,gen,data)
            except (ValueError,OSError):
                continue
            bonus=min(8,math.log2(1+r.commits)*2)
            for relative,fmt,score in signatures(data):
                start=at+relative
                candidates.append(Candidate(r,start,min(MAX_FRAME,r.length-start),fmt,0,0,score+bonus))
            layouts=[manual] if manual else [(w,h,f) for w,h in RESOLUTIONS for f in FORMATS]
            for w,h,fmt in layouts:
                n=frame_size(fmt,w,h)
                if not 0<n<=min(MAX_FRAME,r.length-at):
                    continue
                score=raw_score(data,fmt,w,h,np)
                exact=r.length-at==n or r.hot==at and r.hot_length==n
                if score is None and not manual:
                    continue
                if exact:
                    score=(score or 25)+12
                candidates.append(Candidate(r,at,n,fmt,w,h,(score or 15)+bonus))
    # Resample only the leading candidate chunks. Reward observed byte
    # changes, rather than trusting write hints as evidence of activity.
    activity={}
    keys=list(dict.fromkeys((c.region.name,c.offset) for c in sorted(candidates,key=lambda c:c.score,reverse=True)))
    for key in keys[:16]:
        if key not in probes:
            continue
        r,old_gen,old=probes[key]
        try:
            new,new_gen=snapshot(path,r,key[1],len(old))
            if new_gen!=old_gen and new!=old:
                fraction=float(np.mean(np.frombuffer(old,dtype=np.uint8)!=np.frombuffer(new,dtype=np.uint8)))
                activity[key]=10+20*min(1,fraction*4)
        except (ValueError,OSError):
            pass
    candidates=[dataclasses.replace(c,score=c.score+activity.get((c.region.name,c.offset),0)) for c in candidates]
    # Limit similar raw interpretations while retaining alternate formats.
    ordered=sorted(candidates,key=lambda c:c.score,reverse=True)
    out=[];counts={}
    for c in ordered:
        k=(c.region.name,c.offset)
        if c.key not in {x.key for x in out} and counts.get(k,0)<4:
            out.append(c);counts[k]=counts.get(k,0)+1
        if len(out)>=64:
            break
    return out


def decode(data,c,cv,np,ffmpeg):
    a=np.frombuffer(data,dtype=np.uint8)
    if c.fmt in ("jpeg","png"):
        # Bound encoded image dimensions before passing to the decoder.
        if c.fmt=="png":
            if len(data)<24 or data[12:16]!=b"IHDR":
                return None
            w,h=int.from_bytes(data[16:20],"big"),int.from_bytes(data[20:24],"big")
        else:
            # Parse JPEG SOF markers; avoid decoding arbitrary-sized images.
            pos=2;w=h=0
            while pos+4<=len(data) and data[pos]==255:
                while pos<len(data) and data[pos]==255:
                    pos+=1
                if pos+3>len(data):
                    break
                marker=data[pos];pos+=1
                if marker in (0xd8,0xd9,0xda):
                    break
                size=int.from_bytes(data[pos:pos+2],"big")
                if size<2 or pos+size>len(data):
                    break
                if marker in (0xc0,0xc1,0xc2,0xc3) and size>=7:
                    h=int.from_bytes(data[pos+3:pos+5],"big")
                    w=int.from_bytes(data[pos+5:pos+7],"big")
                    break
                pos+=size
        if not (0<w<=4096 and 0<h<=4096 and w*h<=9_000_000):
            return None
        return cv.imdecode(a,cv.IMREAD_COLOR)
    if c.fmt in ("h264","hevc","mpegts","mp4"):
        if not ffmpeg:
            return None
        # One bounded preview frame. Input is an immutable snapshot, not
        # an assumed continuous compressed stream or a full media player.
        try:
            p=subprocess.run([ffmpeg,"-hide_banner","-loglevel","error","-nostdin",
                "-max_alloc","67108864","-threads","1","-f",c.fmt,"-i","pipe:0",
                "-an","-sn","-frames:v","12","-vf","scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2",
                "-pix_fmt","bgr24","-f","rawvideo","pipe:1"],input=data,
                stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=2,check=False)
            frame_bytes=640*360*3
            if len(p.stdout)>=frame_bytes and len(p.stdout)%frame_bytes==0:
                return np.frombuffer(p.stdout[-frame_bytes:],dtype=np.uint8).reshape(360,640,3).copy()
        except (OSError,subprocess.TimeoutExpired):
            pass
        return None
    w,h=c.width,c.height
    if c.fmt in ("nv12","yuv420p"):
        return cv.cvtColor(a.reshape(h*3//2,w),cv.COLOR_YUV2BGR_NV12 if c.fmt=="nv12" else cv.COLOR_YUV2BGR_I420)
    if c.fmt=="gray":
        return cv.cvtColor(a.reshape(h,w),cv.COLOR_GRAY2BGR)
    if c.fmt in ("bgra","rgba"):
        return cv.cvtColor(a.reshape(h,w,4),cv.COLOR_BGRA2BGR if c.fmt=="bgra" else cv.COLOR_RGBA2BGR)
    image=a.reshape(h,w,3)
    return image.copy() if c.fmt=="bgr24" else cv.cvtColor(image,cv.COLOR_RGB2BGR)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("socket")
    ap.add_argument("--name",help="prioritize a named publication")
    ap.add_argument("--fps",type=float,default=5,help="snapshot rate (1..15)")
    ap.add_argument("--layout",help="optional WIDTHxHEIGHT:FORMAT override")
    ap.add_argument("--scan-only",action="store_true")
    ap.add_argument("--offset",type=lambda s:int(s,0),help="prioritize an explicit byte offset in --name")
    args=ap.parse_args()
    if not 1<=args.fps<=15:
        ap.error("fps must be 1..15")
    if args.offset is not None and (not args.name or args.offset<0):
        ap.error("--offset requires --name and a nonnegative value")
    manual=None
    if args.layout:
        m=re.fullmatch(r"([0-9]+)x([0-9]+):([a-z0-9]+)",args.layout)
        if not m or m[3] not in FORMATS:
            ap.error("layout must be WIDTHxHEIGHT:FORMAT")
        w,h=int(m[1]),int(m[2])
        if not 1<=w<=4096 or not 1<=h<=4096 or not 0<frame_size(m[3],w,h)<=MAX_FRAME:
            ap.error("layout exceeds snapshot budget")
        manual=(w,h,m[3])
    import numpy as np
    import cv2 as cv
    ffmpeg=shutil.which("ffmpeg")
    candidates=scan(args.socket,np,args.name,manual,args.offset)
    if args.scan_only:
        for c in candidates:
            print(f"{c.region.name} +0x{c.offset:x} {c.fmt} {c.width}x{c.height} score={c.score:.1f}")
        return
    window="Roots Video Tuner | Left/Right: channel | Up/Down: format | R: rescan | Q: quit"
    cv.namedWindow(window,cv.WINDOW_NORMAL)
    cv.resizeWindow(window,960,600)
    index=0;paused=False;previous=None;frame=None;next_read=0;next_scan=0
    changes=0;last_gen="";digest=None
    try:
        while True:
            now=time.monotonic()
            if not candidates and now>=next_scan:
                candidates=scan(args.socket,np,args.name,manual,args.offset)
                index=0;next_scan=now+2
            if candidates and not paused and now>=next_read:
                c=candidates[index]
                if previous!=c.key:
                    frame=None;last_gen="";digest=None;changes=0;previous=c.key
                try:
                    # Skip unchanged generations before downloading full frames.
                    live=next((r for r in regions(args.socket) if r.name==c.region.name and r.instance==c.region.instance),None)
                    if live is None:
                        raise ValueError("publication destroyed/replaced; press R")
                    if live.generation!=last_gen:
                        data,gen=snapshot(args.socket,live,c.offset,c.size)
                        new_digest=hashlib.blake2b(data,digest_size=8).digest()
                        if digest is not None and digest!=new_digest:
                            changes+=1
                        digest=new_digest
                        frame=decode(data,c,cv,np,ffmpeg)
                        last_gen=gen
                    note=f"{index+1}/{len(candidates)} {c.region.name} +0x{c.offset:x} {c.fmt} {c.width}x{c.height} | changed snapshots: {changes}"
                    if c.width: note+=" | inferred layout" if manual is None else " | manual layout"
                    if frame is None:
                        note+=" | no decodable frame; try next"
                except (ValueError,OSError,cv.error) as e:
                    frame=None;note=str(e)
                next_read=time.monotonic()+1/args.fps
            elif not candidates:
                note="No recognizable video yet. R to rescan. Only published Fabric buffers are visible."
            if frame is None:
                canvas=np.zeros((360,640,3),dtype=np.uint8)
            else:
                h,w=frame.shape[:2]
                scale=min(1,1280/w,720/h)
                canvas=cv.resize(frame,(max(1,int(w*scale)),max(1,int(h*scale)))) if scale<1 else frame.copy()
            cv.rectangle(canvas,(0,0),(canvas.shape[1],28),(0,0,0),-1)
            cv.putText(canvas,("PAUSED | " if paused else "")+note[:150],(5,19),cv.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv.LINE_AA)
            cv.imshow(window,canvas)
            key=cv.waitKeyEx(30)
            if key in (27,ord("q")) or cv.getWindowProperty(window,cv.WND_PROP_VISIBLE)<1:
                break
            if key in (81,2424832,65361,ord("a"),83,2555904,65363,ord("d")) and candidates:
                direction=-1 if key in (81,2424832,65361,ord("a")) else 1
                channels=list(dict.fromkeys((c.region.name,c.offset) for c in candidates))
                here=(candidates[index].region.name,candidates[index].offset)
                target=channels[(channels.index(here)+direction)%len(channels)]
                index=next(i for i,c in enumerate(candidates) if (c.region.name,c.offset)==target)
                previous=None;next_read=0;paused=False
            elif key in (82,2490368,65362,84,2621440,65364,ord("w"),ord("s")) and candidates:
                here=(candidates[index].region.name,candidates[index].offset)
                same=[i for i,c in enumerate(candidates) if (c.region.name,c.offset)==here]
                direction=-1 if key in (82,2490368,65362,ord("w")) else 1
                index=same[(same.index(index)+direction)%len(same)]
                previous=None;next_read=0;paused=False
            elif key in (ord("r"),ord("R")):
                candidates=scan(args.socket,np,args.name,manual,args.offset)
                index=0;previous=None;next_read=0;paused=False
            elif key==32:
                paused=not paused
    finally:
        cv.destroyAllWindows()


if __name__=="__main__":
    main()
