#!/usr/bin/env python3
"""Render raw token IDs from a completed native Whisper fixture run.
This is a diagnostic text renderer, not Whisper's production decoding policy.
"""
import argparse
import re
import struct
from pathlib import Path


def read_vocab(path):
    with path.open("rb") as f:
        def take(n):
            b = f.read(n)
            if len(b) != n:
                raise ValueError("truncated GGML vocabulary")
            return b
        def i32():
            return struct.unpack("<i", take(4))[0]
        if i32() != 0x67676D6C:
            raise ValueError("expected legacy Whisper GGML checkpoint")
        hp = struct.unpack("<11i",take(44))
        mels,bins = struct.unpack("<2i",take(8))
        if mels != hp[9] or bins != 201:
            raise ValueError("invalid mel header")
        f.seek(mels*bins*4,1)
        count = i32()
        if not 0 < count <= 1000000:
            raise ValueError("invalid vocabulary count")
        tokens = []
        for _ in range(count):
            length = i32()
            if not 0 <= length <= 1000000:
                raise ValueError("invalid vocabulary entry")
            tokens.append(take(length))
        return tokens


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--log",type=Path,required=True)
    p.add_argument("--eot",type=int,default=50257)
    p.add_argument("--generated", action="store_true", help="render the EOT-aware runtime generation sequence rather than fixture parity IDs")
    a = p.parse_args()
    if not a.log.is_file():
        p.error(f"native decode log not found: {a.log}; run the CUDA fixture successfully before rendering tokens")
    text = a.log.read_bytes()
    # Windows PowerShell 5 Tee/Out-File may emit UTF-16; PowerShell 7 emits UTF-8.
    if text.startswith((b"\xff\xfe",b"\xfe\xff")):
        text = text.decode("utf-16")
    else:
        text = text.decode("utf-8-sig",errors="strict")
    if a.generated:
        tokens = re.findall(r"^whisper_generated_token index=(\d+) id=(\d+)\s*$",text,re.M)
        completed = re.findall(r"^whisper_generation_complete=yes tokens=(\d+) stop=(eot|limit) scalar_d2h_bytes=\d+ payload_h2d=0 elapsed_ms=[\d.eE+-]+\s*$",text,re.M)
        if len(completed)!=1 or len(tokens)!=int(completed[0][0]) or [int(i) for i,_ in tokens]!=list(range(1,len(tokens)+1)):
            p.error("expected one completed native generation sequence")
        ids = [int(t) for _,t in tokens]
        print("generation_stop="+completed[0][1])
    else:
        first = re.findall(r"^whisper_resident_argmax_validated=yes token=(\d+)\s*$",text,re.M)
        steps = re.findall(r"^whisper_incremental_step_validated=yes step=(\d+) raw_argmax=(\d+)\s*$",text,re.M)
        end = re.findall(r"^whisper_resident_decode_validated=yes steps=(\d+) encoder_runs=1 cross_kv_reused=yes self_kv_appended=yes\s*$",text,re.M)
        if len(first)!=1 or len(end)!=1 or len(steps)!=int(end[0]) or [int(s) for s,_ in steps]!=list(range(1,len(steps)+1)):
            p.error("expected one completed native incremental decode run")
        ids = [int(first[0])]+[int(token) for _,token in steps]
    vocab = read_vocab(a.model)
    pieces = []
    special = []
    stopped = False
    for token in ids:
        if token == a.eot:
            stopped = True
            break
        if not 0 <= token < min(a.eot,len(vocab)):
            special.append(token)
            continue
        pieces.append(vocab[token])
    print("raw_generated_ids="+",".join(map(str,ids)))
    print("non_text_token_ids="+",".join(map(str,special)))
    print("eot_seen="+("yes" if stopped else "no"))
    print("diagnostic_text="+b"".join(pieces).decode("utf-8",errors="replace"))


if __name__=="__main__":
    main()
