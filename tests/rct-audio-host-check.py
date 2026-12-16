"""Exercise the actual native Qwen HTTP core with a deterministic private channel.

No CUDA/model/voice required. The fixture mode is launched by the C++ host,
not exposed as an HTTP endpoint. Real model synthesis is a separate check.
"""
import argparse
import contextlib
import http.client
import io
import json
import pathlib
import socket
import struct
import subprocess
import sys
import tempfile
import time
import wave

def exact(stream,n):
    data=bytearray()
    while len(data)<n:
        part=stream.read(n-len(data))
        if not part: raise EOFError()
        data.extend(part)
    return bytes(data)

def fixture():
    from roots_pcm_channel import SharedPCM
    p=argparse.ArgumentParser()
    p.add_argument("--native-channel",action="store_true")
    p.add_argument("--pcm-map-handle",type=int)
    a=p.parse_args()
    with (SharedPCM(a.pcm_map_handle) if a.pcm_map_handle is not None else contextlib.nullcontext()) as shared:
        fixture_channel(shared)

def fixture_channel(shared):
    source=sys.stdin.buffer;output=sys.stdout.buffer
    output.write(b"RQA2" if shared else b"RQA1");output.flush()
    while True:
        cmd=source.read(1)
        if cmd in (b"",b"Q"): return
        assert cmd==b"S"
        n,l,seed,stream=struct.unpack("<IIIB",exact(source,13))
        text=exact(source,n);language=exact(source,l)
        assert text and seed==42
        if shared: shared.begin()
        def publish(amplitude):
            samples=struct.pack("<1920f",*([amplitude,-amplitude]*960))
            if shared: shared.publish(output,samples)
            else:
                output.write(b"P"+struct.pack("<I",1920)+samples);output.flush()
        publish(.25)
        time.sleep(.03)
        publish(.5)
        output.write(b"D");output.flush()

def call(port,method,path,payload=None,headers=None):
    conn=http.client.HTTPConnection("127.0.0.1",port,timeout=10)
    try:
        h=dict(headers or {})
        if payload is not None:
            h["Content-Type"]="application/json";payload=json.dumps(payload)
        conn.request(method,path,body=payload,headers=h)
        response=conn.getresponse()
        return response.status,dict(response.getheaders()),response.read()
    finally: conn.close()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe",type=pathlib.Path,required=True)
    p.add_argument("--upstream",action="store_true",help="test qwentts.cpp tts-server --backend roots instead of the legacy Roots harness")
    p.add_argument("--shared-pcm",action="store_true",help="exercise RQA2 shared PCM descriptors")
    a=p.parse_args()
    if a.shared_pcm and not a.upstream: p.error("shared PCM requires upstream host")
    with socket.socket() as s:
        s.bind(("127.0.0.1",0));port=s.getsockname()[1]
    with tempfile.TemporaryDirectory(prefix="roots-http-core-") as folder:
        with (pathlib.Path(folder)/"host.log").open("w+b") as log:
            command=[str(a.exe.resolve())]
            if a.upstream:
                command+=["--backend","roots","--roots-python",sys.executable,
                    "--roots-controller",str(pathlib.Path(__file__).resolve()),"--alias","roots-qwen","--port",str(port)]
            else:
                command+=["--python",sys.executable,"--controller",str(pathlib.Path(__file__).resolve()),
                    "--alias","roots-qwen","--port",str(port)]
            if a.shared_pcm: command+=["--roots-shared-pcm"]
            proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
            try:
                until=time.monotonic()+20
                while time.monotonic()<until:
                    if proc.poll() is not None: raise RuntimeError("native host exited")
                    try:
                        status,_,_=call(port,"GET","/health")
                        if status==200: break
                    except OSError: pass
                    time.sleep(.1)
                else: raise RuntimeError("native host readiness timeout")
                status,_,raw=call(port,"GET","/v1/models")
                assert status==200 and json.loads(raw)["data"][0]["id"]=="roots-qwen"
                status,_,raw=call(port,"GET","/v1/audio/voices")
                assert status==200 and json.loads(raw)["voices"][0]["name"]=="elusiaa"
                expected=struct.pack("<3840h",*([8192,-8192]*960+[16384,-16384]*960))
                base={"model":"roots-qwen","voice":"elusiaa","input":"fixture"}
                for _ in range(2):
                    status,headers,raw=call(port,"POST","/v1/audio/speech",{**base,"response_format":"pcm"})
                    assert status==200 and raw==expected and {k.lower():v for k,v in headers.items()}.get("transfer-encoding","").lower()=="chunked"
                status,_,raw=call(port,"POST","/v1/audio/speech",{**base,"response_format":"wav"})
                assert status==200
                with wave.open(io.BytesIO(raw),"rb") as wav:
                    assert (wav.getframerate(),wav.getnchannels(),wav.getsampwidth())==(24000,1,2)
                    # Qwen uses truncation for WAV and nearest for streamed PCM.
                    assert wav.readframes(3840)==struct.pack("<3840h",*([8191,-8191]*960+[16383,-16383]*960))
                status,_,raw=call(port,"POST","/v1/audio/speech",{**base,"model":"unknown","response_format":"pcm"})
                assert status==400 and "error" in json.loads(raw)
                status,_,raw=call(port,"POST","/v1/audio/speech",{**base,"voice":"unknown","response_format":"pcm"})
                assert status==400 and "error" in json.loads(raw)
                status,_,_=call(port,"GET","/health",headers={"Origin":"https://example.invalid"})
                assert status==403
                if a.upstream:
                    for payload in ({**base,"input":"bad"+chr(0)+"text"},{**base,"language":123}):
                        status,_,raw=call(port,"POST","/v1/audio/speech",payload)
                        assert status==400 and "error" in json.loads(raw)
                print("roots_rct_audio_http_contract=yes qwen_core=yes pcm=yes wav=yes model_list=yes voice_validation=yes persistent=yes upstream="+("yes" if a.upstream else "no"))
            except Exception:
                log.seek(0);print(log.read().decode(errors="replace"),file=sys.stderr);raise
            finally:
                if proc.poll() is None: proc.terminate()
                proc.wait(timeout=10)

if __name__=="__main__":
    if "--native-channel" in sys.argv: fixture()
    else: main()
