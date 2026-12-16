"""Benchmark the native Qwen/OpenAI speech endpoint using only stdlib.

Read PCM as it arrives, retain the HTTP connection for subsequent requests,
and compare each streaming response with the native buffered WAV route.
"""
import argparse
import http.client
import io
import json
import pathlib
import struct
import time
import wave

def response(conn,method,path,body=None):
    data=None if body is None else json.dumps(body).encode("utf-8")
    conn.request(method,path,body=data,headers={"Content-Type":"application/json"} if data is not None else {})
    r=conn.getresponse()
    if r.status!=200:
        raise RuntimeError(f"{method} {path}: HTTP {r.status}: {r.read().decode(errors='replace')}")
    return r

def write_wav(path,raw):
    path.parent.mkdir(parents=True,exist_ok=True)
    with wave.open(str(path),"wb") as wav:
        wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(24000)
        wav.writeframes(raw)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port",type=int,default=8086)
    p.add_argument("--model",default="roots-qwen")
    p.add_argument("--voice",default="elusiaa")
    p.add_argument("--text",default="Welcome to the light.")
    p.add_argument("--repeat",type=int,default=3)
    p.add_argument("--output",type=pathlib.Path,required=True)
    p.add_argument("--compare-wav",action="store_true")
    p.add_argument("--baseline-wav",type=pathlib.Path,help="report cross-build PCM comparison, separate from stream/WAV parity")
    a=p.parse_args()
    if not 1<=a.repeat<=20: p.error("repeat 1..20")
    baseline=None
    if a.baseline_wav:
        with wave.open(str(a.baseline_wav),"rb") as wav:
            if (wav.getframerate(),wav.getnchannels(),wav.getsampwidth())!=(24000,1,2):
                raise ValueError("baseline WAV format")
            baseline=wav.readframes(wav.getnframes())
    conn=http.client.HTTPConnection("127.0.0.1",a.port,timeout=120)
    try:
        models=json.loads(response(conn,"GET","/v1/models").read())
        if a.model not in [m["id"] for m in models["data"]]:
            raise RuntimeError("model alias not advertised")
        payload={"model":a.model,"voice":a.voice,"input":a.text,"response_format":"pcm"}
        for i in range(a.repeat):
            start=time.perf_counter()
            r=response(conn,"POST","/v1/audio/speech",payload)
            if r.getheader("Transfer-Encoding","").lower()!="chunked":
                raise RuntimeError("PCM response not chunked")
            first=None;parts=[]
            while True:
                block=r.read1(8192)
                if not block: break
                if first is None: first=(time.perf_counter()-start)*1000
                parts.append(block)
            elapsed=(time.perf_counter()-start)*1000
            raw=b"".join(parts)
            if first is None or len(raw)%3840 or not raw: raise RuntimeError("invalid PCM frame coverage")
            path=a.output if i==0 else a.output.with_name(a.output.stem+f"-{i+1}"+a.output.suffix)
            write_wav(path,raw)
            print(f"roots_rct_audio_http_complete=yes index={i+1} reads={len(parts)} samples={len(raw)//2} first_pcm_ms={first:.3f} elapsed_ms={elapsed:.3f} rtf={elapsed/1000/(len(raw)/48000):.4f}",flush=True)
            if baseline is not None:
                if len(baseline)!=len(raw):
                    print(f"roots_rct_audio_cross_build=yes index={i+1} same_length=no baseline_samples={len(baseline)//2} samples={len(raw)//2}",flush=True)
                else:
                    diffs=[abs(x[0]-y[0]) for x,y in zip(struct.iter_unpack("<h",raw),struct.iter_unpack("<h",baseline))]
                    print(f"roots_rct_audio_cross_build=yes index={i+1} same_length=yes max_lsb={max(diffs)} changed_samples={sum(d!=0 for d in diffs)}",flush=True)
            if a.compare_wav:
                wav_start=time.perf_counter()
                wav_bytes=response(conn,"POST","/v1/audio/speech",{**payload,"response_format":"wav"}).read()
                wav_elapsed=(time.perf_counter()-wav_start)*1000
                print(f"roots_rct_audio_buffered=yes index={i+1} elapsed_ms={wav_elapsed:.3f}",flush=True)
                with wave.open(io.BytesIO(wav_bytes),"rb") as wav:
                    if (wav.getframerate(),wav.getnchannels(),wav.getsampwidth())!=(24000,1,2):
                        raise RuntimeError("unexpected WAV format")
                    reference=wav.readframes(wav.getnframes())
                if len(reference)!=len(raw): raise RuntimeError("stream/WAV length mismatch")
                # The shared Qwen PCM and WAV encoders differ by rounding:
                # PCM uses nearest, WAV truncates. Allow one int16 LSB.
                maximum=max(abs(x[0]-y[0]) for x,y in zip(struct.iter_unpack("<h",raw),struct.iter_unpack("<h",reference)))
                if maximum>1: raise RuntimeError(f"PCM/WAV mismatch max_lsb={maximum}")
                print(f"roots_rct_audio_http_parity=yes index={i+1} max_lsb={maximum}",flush=True)
    finally: conn.close()

if __name__=="__main__": main()
