#!/usr/bin/env python3
"""Local reference ASR/TTS benchmark. Existing servers remain running.
No audio is sent outside loopback. Voice latents register once before warmup.
"""
import argparse
import array
import math
import sys
import base64
import hashlib
import io
import json
import re
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave
from pathlib import Path

REFERENCE = ("Little one, stay close to the light. Mercy is how we remember we are not gods. "
             "If the cave grows loud, I will keep my voice beside your work like a lantern, "
             "soft when you need peace and radiant when you need courage.")
FIXTURE_SHA256 = "0ab04a71049172c1b9f8e42408ba2ff9088761d430a7735b0b2b81783ee89b3c"
PROMPTS = ("Little one, stay close to the light.",
           "The lantern shines softly beside the quiet water.",
           "We will remember the courage that carried us here.")
RATE = 24000


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def local_url(url):
    u = urllib.parse.urlsplit(url)
    require(u.scheme == "http" and u.hostname in ("127.0.0.1", "::1", "localhost")
            and not u.username and not u.password and not u.fragment,
            "use a local loopback HTTP endpoint")
    return url.rstrip("/")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


def request(url, timeout, payload=None, content_type="application/json"):
    req = urllib.request.Request(local_url(url), data=payload,
                                 headers={"Content-Type": content_type} if payload is not None else {})
    try:
        return OPENER.open(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code} at {url}: {e.read(4096).decode(errors='replace')}") from e


def json_request(url, timeout, body=None):
    payload = json.dumps(body).encode() if body is not None else None
    with request(url, timeout, payload) as response:
        return json.load(response)


def await_health(base, timeout):
    deadline = time.monotonic() + timeout
    start = time.perf_counter()
    while True:
        try:
            json_request(base + "/health", min(3, timeout))
            return round((time.perf_counter() - start) * 1000, 2)
        except (OSError, ValueError, RuntimeError):
            if time.monotonic() >= deadline:
                raise RuntimeError("TTS server health did not become ready")
            time.sleep(.5)


def wav_info(data):
    with wave.open(io.BytesIO(data), "rb") as f:
        require(f.getnframes() > 0, "empty WAV")
        return {"rate": f.getframerate(), "channels": f.getnchannels(),
                "sample_width": f.getsampwidth(), "frames": f.getnframes(),
                "seconds": f.getnframes()/f.getframerate()}


def word_error(expected, actual):
    tokens = lambda s: re.findall(r"\w+(?:'\w+)?", s.casefold())
    a, b = tokens(expected), tokens(actual)
    prev = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1]+1, prev[j]+1, prev[j-1]+(x != y)))
        prev = row
    return prev[-1]/len(a) if a else None


# whisper.cpp normally requires 16 kHz mono PCM WAV. Qwen stays 24 kHz.
# 2:3 band-limited resampling, deterministic polyphase windowed sinc.
# This is benchmark host preparation, not a native Roots resampling claim.
def asr_wav(wav_bytes):
    with wave.open(io.BytesIO(wav_bytes), "rb") as f:
        require(f.getnchannels()==1 and f.getsampwidth()==2,"ASR expects mono PCM16")
        if f.getframerate()==16000:
            return wav_bytes
        require(f.getframerate()==24000,"ASR fixture rate must be 16 or 24 kHz")
        pcm = array.array("h", f.readframes(f.getnframes()))
    if sys.byteorder != "little":
        pcm.byteswap()
    radius=24
    kernels=[]
    for phase in (0.0, 0.5):
        taps=[]
        for k in range(-radius+1,radius+1):
            x=k-phase
            sinc=2/3 if x==0 else math.sin(2*math.pi*x/3)/(math.pi*x)
            window=0.5+0.5*math.cos(math.pi*x/radius) if abs(x)<radius else 0
            taps.append(sinc*window)
        total=sum(taps)
        kernels.append([v/total for v in taps])
    out=array.array("h")
    for i in range((len(pcm)*2)//3):
        base=(3*i)//2
        taps=kernels[i%2]
        value=sum(pcm[min(max(base+k-radius+1,0),len(pcm)-1)]*w for k,w in enumerate(taps))
        out.append(max(-32768,min(32767,round(value))))
    if sys.byteorder != "little":
        out.byteswap()
    target=io.BytesIO()
    with wave.open(target,"wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(16000); f.writeframes(out.tobytes())
    return target.getvalue()


def asr(url, wav_bytes, expected, timeout, language):
    wav_bytes = asr_wav(wav_bytes)
    boundary = uuid.uuid4().hex
    fields = {"language": language, "response_format": "json", "temperature": "0"}
    body = bytearray()
    for key, value in fields.items():
        body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode())
    body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="fixture.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode())
    body.extend(wav_bytes)
    body.extend(f"\r\n--{boundary}--\r\n".encode())
    start = time.perf_counter()
    with request(url, timeout, bytes(body), "multipart/form-data; boundary=" + boundary) as r:
        result = json.load(r)
    elapsed = time.perf_counter() - start
    text = result.get("text")
    require(isinstance(text, str) and bool(text.strip()), "ASR returned no text")
    return {"text": text, "expected": expected, "wer": word_error(expected, text),
            "elapsed_ms": round(elapsed*1000, 2),
            "rtf": round(elapsed/wav_info(wav_bytes)["seconds"], 5)}


def registered(base, name, timeout):
    voices = json_request(base + "/v1/audio/voices", timeout)
    return any(v.get("name") == name and v.get("kind") == "registered" for v in voices["voices"])


def voice_prepare(base, name, audio, reference, timeout):
    # Content-addressed name avoids accidentally reusing a different reference.
    hit = registered(base, name, timeout)
    start = time.perf_counter()
    if not hit:
        json_request(base + "/v1/audio/voices", timeout,
                     {"name": name, "wav_b64": base64.b64encode(audio).decode("ascii"), "ref_text": reference})
    require(registered(base, name, timeout), "voice registration is not visible")
    return {"registry_hit": hit, "registration_requests": int(not hit),
            "elapsed_ms": round((time.perf_counter()-start)*1000, 2)}


def speech(base, name, text, timeout, seed, max_tokens):
    payload = json.dumps({"input": text, "voice": name, "language": "English",
                          "response_format": "pcm", "seed": seed,
                          "max_new_tokens": max_tokens}).encode()
    # No WAV, reference transcript or latents in measured requests.
    started = time.perf_counter()
    first = None
    pcm = bytearray()
    with request(base + "/v1/audio/speech", timeout, payload) as response:
        content_type = response.headers.get("Content-Type", "").lower()
        require("json" not in content_type and "text/" not in content_type, "expected binary PCM response")
        while True:
            chunk = response.read1(4096)
            if not chunk:
                break
            if first is None:
                first = time.perf_counter()
            pcm.extend(chunk)
    elapsed = time.perf_counter()-started
    require(first is not None and len(pcm)%2 == 0 and len(pcm)>0, "empty or invalid PCM stream")
    require(not pcm.startswith(b"RIFF"), "expected raw PCM, received WAV")
    seconds = len(pcm)/(RATE*2)
    out = io.BytesIO()
    with wave.open(out, "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(RATE); f.writeframes(pcm)
    return out.getvalue(), {"text": text, "first_audio_ms": round((first-started)*1000, 2),
                            "elapsed_ms": round(elapsed*1000, 2), "audio_seconds": seconds,
                            "rtf": round(elapsed/seconds, 5), "pcm_bytes": len(pcm)}


def save_report(path, report):
    path.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--reference-text", type=Path, help="explicit transcript file for a different fixture")
    p.add_argument("--asr-url", default="http://127.0.0.1:8081/inference")
    p.add_argument("--tts-url", default="http://127.0.0.1:8080")
    p.add_argument("--mode", choices=("both", "stt", "tts", "warmup"), default="both")
    p.add_argument("--output", type=Path, default=Path("build/audio-qualification"))
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--warmups", type=int, default=1)
    p.add_argument("--timeout", type=float, default=180)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-new-tokens", type=int, default=512)
    args = p.parse_args()
    require(1<=args.repeat<=100 and 1<=args.warmups<=10 and args.timeout>0, "invalid run counts or timeout")
    audio = args.reference.read_bytes()
    digest = hashlib.sha256(audio).hexdigest()
    if args.reference_text:
        reference = args.reference_text.read_text(encoding="utf-8-sig").strip()
    else:
        require(digest == FIXTURE_SHA256, "reference WAV differs from Elusiaa fixture; supply --reference-text")
        reference = REFERENCE
    require(bool(reference), "empty reference transcript")
    info = wav_info(audio)
    require((info["rate"],info["channels"],info["sample_width"])==(24000,1,2),
            "reference must be 24 kHz mono PCM16")
    args.output.mkdir(parents=True, exist_ok=True)
    run_dir = args.output / time.strftime("%Y%m%d-%H%M%S")
    run_dir = run_dir.with_name(run_dir.name + "-" + uuid.uuid4().hex[:6])
    run_dir.mkdir()
    report = {"schema": "roots-audio-reference-benchmark-v1", "backend": "external-reference",
              "reference": {**info,"sha256":digest,"transcript":reference}, "stt": [], "tts": []}
    report_path = run_dir / "report.json"
    try:
        asr_url = local_url(args.asr_url)
        if args.mode in ("both","stt"):
            for i in range(args.repeat):
                result = asr(asr_url, audio, reference, args.timeout, "en")
                report["stt"].append(result)
                print("STT", i+1, json.dumps(result), flush=True)
        if args.mode in ("both","tts","warmup"):
            base = local_url(args.tts_url)
            name = "elusiaa-" + hashlib.sha256(audio+b"\0"+reference.encode()).hexdigest()[:20]
            report["tts_health_wait_ms"] = await_health(base,args.timeout)
            report["voice"] = name
            report["voice_prepare"] = voice_prepare(base,name,audio,reference,args.timeout)
            print("VOICE", json.dumps(report["voice_prepare"]), flush=True)
            report["warmups"] = []
            for i in range(args.warmups):
                _, result = speech(base,name,PROMPTS[0],args.timeout,args.seed,args.max_new_tokens)
                report["warmups"].append(result)
                print("WARMUP", i+1, json.dumps(result), flush=True)
            if args.mode != "warmup":
                for i in range(args.repeat):
                    # Same text/seed for warm latency comparison, with distinct prompts
                    # exercised separately by the optional roundtrip below.
                    wav, result = speech(base,name,PROMPTS[0],args.timeout,args.seed,args.max_new_tokens)
                    file = run_dir / f"tts-{i+1:02}.wav"
                    file.write_bytes(wav)
                    result["file"] = str(file.resolve())
                    require(registered(base,name,args.timeout), "registered voice disappeared")
                    if args.mode == "both":
                        result["roundtrip"] = asr(asr_url,wav,PROMPTS[0],args.timeout,"en")
                    report["tts"].append(result)
                    print("TTS",i+1,json.dumps(result),flush=True)
                wav, result = speech(base,name,PROMPTS[1],args.timeout,args.seed,args.max_new_tokens)
                file = run_dir / "tts-different-text.wav"; file.write_bytes(wav)
                result["file"] = str(file.resolve())
                require(registered(base,name,args.timeout), "registered voice disappeared")
                if args.mode == "both":
                    result["roundtrip"] = asr(asr_url,wav,PROMPTS[1],args.timeout,"en")
                report["different_text"] = result
                report["steady_state"] = {k:statistics.median(r[k] for r in report["tts"])
                                          for k in ("first_audio_ms","elapsed_ms","rtf")}
                print("STEADY",json.dumps(report["steady_state"]),flush=True)
            print("voice_ready=yes voice="+name+" (server remains running)",flush=True)
        report["completed"] = True
    except Exception as e:
        report["completed"] = False
        report["error"] = str(e)
        raise
    finally:
        save_report(report_path,report)
        print("report="+str(report_path.resolve()),flush=True)


if __name__ == "__main__":
    main()
