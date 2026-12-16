"""Sequential local comparison of installed GGML and Roots transport-only TTS.
No reference audio, generated audio or raw engine logs are uploaded.
"""
import argparse
import array
import base64
import http.client
import io
import json
import os
import pathlib
import re
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import wave

P=pathlib.Path
def executable(path):
    path=P(path)
    if path.is_dir(): path=path/"tts-server.exe"
    elif not path.is_file() and path.suffix.lower()!=".exe": path=path.with_suffix(".exe")
    if not path.is_file(): raise FileNotFoundError(path)
    return path.resolve()

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1",0)); return s.getsockname()[1]

def request(port,method,path,payload=None,arrivals=None):
    conn=http.client.HTTPConnection("127.0.0.1",port,timeout=180)
    try:
        start=time.perf_counter()
        conn.request(method,path,body=None if payload is None else json.dumps(payload).encode(),
                     headers={"Content-Type":"application/json"} if payload is not None else {})
        response=conn.getresponse()
        if response.status!=200: raise RuntimeError(f"{path}: HTTP {response.status}")
        parts=[]; first=None
        while True:
            chunk=response.read1(8192)
            if not chunk: break
            now=(time.perf_counter()-start)*1000
            if first is None: first=now
            if arrivals is not None: arrivals.append((now,len(chunk)))
            parts.append(chunk)
        return b"".join(parts),first,(time.perf_counter()-start)*1000
    finally: conn.close()

def pcm_bytes(raw,fmt):
    if fmt=="wav":
        with wave.open(io.BytesIO(raw),"rb") as f:
            if (f.getframerate(),f.getnchannels(),f.getsampwidth())!=(24000,1,2):
                raise RuntimeError("expected 24kHz mono PCM16")
            raw=f.readframes(f.getnframes())
    if not raw or len(raw)%2 or raw.startswith(b"RIFF"): raise RuntimeError("invalid PCM")
    return raw

def exact_reference(result,baseline):
    checks=result["reference_parity"]
    return (all(baseline["repeat_pcm_exact"].values()) and all(result["repeat_pcm_exact"].values())
            and bool(checks) and all(x["same_length"] and x["max_lsb"]==0 for x in checks))

def playback_metrics(arrivals):
    # Estimate continuous 24 kHz mono PCM16 playback, starting at the
    # first complete sample. HTTP read boundaries need not be audio chunks.
    first=None; end=None; gaps=[]; carry=0; received=0
    for at,size in arrivals:
        carry+=size; samples=carry//2;carry%=2
        if not samples: continue
        duration=samples/24
        if first is None: first=at;end=at
        if at>end: gaps.append(at-end)
        end=max(at,end)+duration
        received+=samples
    if first is None or carry: raise RuntimeError("invalid PCM arrival trace")
    return {"http_reads":len(arrivals),"playback_underrun_ms":sum(gaps),
            "playback_max_gap_ms":max(gaps,default=0.),
            "playback_min_initial_buffer_ms":max(0.,max(
                (at-first-sum(size for _,size in arrivals[:i])/48
                 for i,(at,_) in enumerate(arrivals) if at>=first),default=0.)),
            "playback_samples":received}

def pcm_difference(left,right):
    if len(left)!=len(right): return {"same_length":False,"max_lsb":None,"changed_samples":None}
    x=array.array('h');x.frombytes(left)
    y=array.array('h');y.frombytes(right)
    if sys.byteorder!='little': x.byteswap();y.byteswap()
    diff=[abs(a-b) for a,b in zip(x,y)]
    return {"same_length":True,"max_lsb":max(diff,default=0),"changed_samples":sum(v!=0 for v in diff)}

def compare_one(a,kind,exe,work):
    port=free_port(); work.mkdir(parents=True,exist_ok=True)
    native=kind.startswith("roots")
    cache=a.native_cache or work/"native-cache"
    env=dict(os.environ,ROOTS_AUDIO_GROUP_Q8="1",ROOTS_AUDIO_FUSE_SWIGLU="1",ROOTS_AUDIO_FRAME_GRAPH="1",
             ROOTS_AUDIO_WARP_REDUCTION="1" if kind=="roots-warp" else "0",
             ROOTS_AUDIO_COMBINED_TALKER="1" if kind=="roots-shared-combined" else "0",
             ROOTS_AUDIO_PROFILE_FRAMES="1" if a.profile_predictor else "0",
             ROOTS_AUDIO_RAX=kind.removeprefix("roots-shared-rax-") if kind.startswith("roots-shared-rax-") and not kind.endswith("-mixed") else "off",
             ROOTS_AUDIO_RAX_RULES=a.rax_rules if kind=="roots-shared-rax-mixed" else "",
             ROOTS_AUDIO_RAX_GROUP_LIMIT=str(a.rax_group_limit),ROOTS_AUDIO_RAX_WORKER=a.rax_worker,
             ROOTS_AUDIO_RAX_COALESCE="1" if a.rax_coalesce and kind.startswith("roots-shared-rax-") else "0")
    talker=a.models/"tts"/"qwen-talker-0.6b-base-Q8_0.gguf"
    codec=a.models/"tts"/"qwen-tokenizer-12hz-Q8_0.gguf"
    if native:
        cmd=[str(exe),"--backend","roots","--roots-python",sys.executable,
             "--roots-controller",str(P(__file__).with_name("qwen-native-session.py").resolve()),
             "--alias","compare-tts","--port",str(port),"--",
             "--build",str(a.native_build),"--model",str(talker),"--codec",str(codec),
             "--reference",str(a.reference),"--work",str(cache),
             "--storage-threads","8","--map-read-mib","128","--map-queue-depth","8",
             "--map-io-chunk-kib","8192","--frames","32","--native-predictor",
             "--stream-first-frames",str(a.stream_first_frames),"--stream-chunk-frames",str(a.stream_chunk_frames)]
        if a.shared_pcm: cmd.insert(cmd.index("--"),"--roots-shared-pcm")
        if kind=="roots-overlap": cmd+=["--stream-overlap"]
        if kind.startswith("roots-shared"): cmd+=["--shared-stream"]
        for stripe in a.stripe_dir: cmd+=["--stripe-dir",str(stripe)]
    else:
        cmd=[str(exe),"--model",str(talker),"--codec",str(codec),"--alias","compare-tts",
             "--host","127.0.0.1","--port",str(port),"--lang","english"]
    log_path=work/"server.log"
    rows=[]; first_pcm={}; parity=[]; repeat_exact={'pcm':True,'wav':True}
    with log_path.open("wb") as log:
        start=time.perf_counter()
        proc=subprocess.Popen(cmd,env=env,cwd=str(exe.parent),stdout=log,stderr=subprocess.STDOUT)
        try:
            while True:
                if proc.poll() is not None: raise RuntimeError(f"{kind} server exited {proc.returncode}; inspect private log")
                if time.perf_counter()-start>600: raise RuntimeError(f"{kind} startup timeout")
                try:
                    request(port,"GET","/health"); break
                except (OSError,RuntimeError): time.sleep(.05)
            startup=(time.perf_counter()-start)*1000
            voice_ms=None
            if not native:
                _,_,voice_ms=request(port,"POST","/v1/audio/voices",
                    {"name":"elusiaa","wav_b64":base64.b64encode(a.reference.read_bytes()).decode()})
            payload={"model":"compare-tts","voice":"elusiaa","input":a.text,"language":"english","seed":42}
            warm,_,warm_ms=request(port,"POST","/v1/audio/speech",{**payload,"response_format":"wav"})
            pcm_bytes(warm,"wav")
            print(json.dumps({"backend":kind,"startup_ms":startup,"voice_registration_ms":voice_ms,
                              "warmup_ms":warm_ms}),flush=True)
            for i in range(a.repeat):
                for fmt in ("pcm","wav"):
                    arrivals=[] if fmt=="pcm" else None
                    raw,first,elapsed=request(port,"POST","/v1/audio/speech",{**payload,"response_format":fmt},arrivals)
                    samples=pcm_bytes(raw,fmt)
                    seconds=len(samples)/48000
                    first_pcm.setdefault(fmt,samples)
                    same_samples=samples==first_pcm[fmt]
                    repeat_exact[fmt]=repeat_exact[fmt] and same_samples
                    if native and kind!='roots' and fmt in a.reference_pcm:
                        check=pcm_difference(a.reference_pcm[fmt],samples)
                        parity.append({"format":fmt,"index":i+1,**check})
                        print(json.dumps({"backend":kind,"reference_parity":check,"format":fmt,"index":i+1}),flush=True)
                    row={"backend":kind,"index":i+1,"format":fmt,"first_byte_ms":first,
                         "elapsed_ms":elapsed,"audio_seconds":seconds,"rtf":elapsed/1000/seconds,
                         "repeat_pcm_exact":same_samples}
                    if arrivals is not None: row.update(playback_metrics(arrivals))
                    rows.append(row);print(json.dumps(row),flush=True)
        finally:
            if proc.poll() is None: proc.terminate()
            try: proc.wait(timeout=15)
            except subprocess.TimeoutExpired: proc.kill();proc.wait()
    if kind=='roots' or ((a.compare_combined or a.compare_rax) and kind=='roots-shared'): a.reference_pcm.update(first_pcm)
    format_parity=pcm_difference(first_pcm['pcm'],first_pcm['wav'])
    # Print numeric-only per-stage timing records, never raw text or audio.
    stage_rows=[]
    for line in log_path.read_text(errors="replace").splitlines():
        m=re.search(r"\[Perf\] (PromptBuild|CodecDecode|Total) ([0-9.]+) ms",line)
        if m:
            record={"backend":kind,"stage":m[1],"ms":float(m[2])}
            stage_rows.append(record);print(json.dumps(record),flush=True)
        if line.startswith(("qwen_startup_","qwen_native_tts_request=","roots_native_channel_complete=","roots_audio_host_request=")):
            fields={k:float(v) for k,v in re.findall(r"(\w+_ms)=([0-9.]+)",line)}
            if fields:
                label=line.split()[0]
                record={"backend":kind,"stage":label.split("=")[0],**fields}
                if label.startswith(("qwen_startup_loaded=","qwen_startup_warmed=")):
                    record["worker"]=label.split("=",1)[1]
                fmt=re.search(r"\bformat=(pcm|wav)\b",line)
                if fmt: record["format"]=fmt[1]
                calls=re.search(r"\bcodec_calls=(\d+)\b",line)
                if calls: record["codec_calls"]=int(calls[1])
                dac_rows_match=re.search(r"\bdac_rows=(\d+)\b",line)
                if dac_rows_match: record["dac_rows"]=int(dac_rows_match[1])
                for key in ("prompt_cache_hit","pcm_transport","shared_pcm_bytes"):
                    match=re.search(r"\b"+key+r"=(\w+)",line)
                    if match: record[key]=int(match[1]) if key=="shared_pcm_bytes" else match[1]
                stage_rows.append(record);print(json.dumps(record),flush=True)
    pred=cache/"code_pred.log"
    graph_active=bool(native and pred.exists() and "qwen_frame_graph_complete=yes" in pred.read_text(errors="replace"))
    predictor_profile=[]
    if native and a.profile_predictor and pred.exists():
        for line in pred.read_text(errors="replace").splitlines():
            if line.startswith("qwen_predictor_profile=yes"):
                predictor_profile.append({k:float(v) for k,v in re.findall(r"(\w+_ms)=([0-9.eE+-]+)",line)})
        # First two C calls are the native predictor startup oracle.
        predictor_profile=predictor_profile[2:]
        if predictor_profile:
            print(json.dumps({"backend":kind,"predictor_frames":len(predictor_profile),
                              "predictor_frame_mean_ms":{k:statistics.mean(x[k] for x in predictor_profile) for k in predictor_profile[0]}}),flush=True)
    combined_verified=bool(native and (cache/"talker.log").exists() and "qwen_combined_talker_ready=yes" in (cache/"talker.log").read_text(errors="replace"))
    if kind=="roots-shared-combined" and not combined_verified: raise RuntimeError("combined talker graph not verified")
    rax_execution={}
    if native:
        for name in ("talker","code_pred"):
            path=cache/(name+".log")
            source=path.read_text(errors="replace") if path.exists() else ""
            replay=[line for line in source.splitlines() if line.startswith("qwen_rax_replay=yes")]
            frames=[line for line in source.splitlines() if line.startswith("qwen_frame_graph_complete=yes")]
            fields=lambda line:{key:int(value) for key,value in re.findall(r"(\w+)=(\d+)",line)}
            rax_execution[name]={"replay_markers":len(replay),"max_projections":max((fields(line).get("projections",0) for line in replay),default=0),
                "max_prepared_reuses":max((fields(line).get("reused",0) for line in replay),default=0),
                "max_group":max((fields(line).get("max_group",0) for line in replay),default=0),
                "max_groups":max((fields(line).get("groups",0) for line in replay),default=0),
                "shapes":[line for line in source.splitlines() if line.startswith("qwen_rax_shape=yes")],
                "coalesced":[line for line in source.splitlines() if line.startswith("qwen_rax_coalesced=yes")],
                "frame_projections":max((fields(line).get("rax_projections",0) for line in frames),default=0),
                "frame_prepared_reuses":max((fields(line).get("rax_prepared_reuses",0) for line in frames),default=0)}
    if kind.startswith("roots-shared-rax-"):
        if kind.endswith("-mixed"):
            # A shape may occur in only one worker. Do not demand packed
            # execution in the other worker when no rule selected it.
            selected={name:any(not line.endswith("policy=off") for line in info["shapes"])
                      for name,info in rax_execution.items()}
            if not any(selected.values()): raise RuntimeError("mixed RAX rules matched no compiled shapes")
            for name,active in selected.items():
                if active and not rax_execution[name]["max_projections"]:
                    raise RuntimeError(f"mixed RAX selected but not executed in {name}")
        else:
            if a.rax_worker in ("all","predictor") and not rax_execution["code_pred"]["frame_projections"]:
                raise RuntimeError("RAX not verified inside the actual predictor frame graph")
            if a.rax_worker in ("all","talker") and not rax_execution["talker"]["max_projections"]:
                raise RuntimeError("RAX not verified inside the talker graphs")
        print(json.dumps({"backend":kind,"rax_execution_verified":True,"rax_execution":rax_execution}),flush=True)
    warp_counts=[]
    if native:
        for name in ("talker.log","code_pred.log"):
            log=cache/name
            if log.exists():
                warp_counts.extend(int(x) for x in re.findall(r"grouped_warp_reductions=(\d+)",log.read_text(errors="replace")))
    warp_verified=bool(warp_counts and max(warp_counts)>0)
    shared_verified=False
    if kind.startswith("roots-shared"):
        shared_log=cache/"codec-dac-shared.log"
        shared_text=shared_log.read_text(errors="replace")
        shared_verified="qwen_shared_dac_storage=yes" in shared_text and "latent_alias=yes" in shared_text
        for line in shared_text.splitlines():
            if line.startswith(("qwen_shared_dac_storage=", "qwen_shared_dac_shape_ready=", "qwen_shared_dac_profile=")):
                print(line,flush=True)
        if not shared_verified: raise RuntimeError("shared codec/DAC storage was not verified")
    if native: print(json.dumps({"backend":kind,"frame_graph_verified":graph_active,
                                "warp_reduction_verified":warp_verified,"grouped_warp_reductions":warp_counts}),flush=True)
    pcm_transport_verified=bool(native and any(x.get("pcm_transport")=="shared" and x.get("shared_pcm_bytes",0)>0 for x in stage_rows))
    if native and a.shared_pcm and not pcm_transport_verified: raise RuntimeError("shared PCM transport not verified")
    summaries={}
    for fmt in ("pcm","wav"):
        selected=[r for r in rows if r["format"]==fmt]
        summaries[fmt]={k:statistics.mean(r[k] for r in selected) for k in
                        ("first_byte_ms","elapsed_ms","audio_seconds","rtf")}
        summaries[fmt]["median_elapsed_ms"]=statistics.median(r["elapsed_ms"] for r in selected)
        summaries[fmt]["median_first_byte_ms"]=statistics.median(r["first_byte_ms"] for r in selected)
        if fmt=="pcm":
            summaries[fmt].update({k:statistics.mean(r[k] for r in selected) for k in
                ("playback_underrun_ms","playback_max_gap_ms","playback_min_initial_buffer_ms","http_reads")})
    return {"startup_ms":startup,"voice_registration_ms":voice_ms,"warmup_ms":warm_ms,
            "frame_graph_verified":graph_active if native else None,"warp_reduction_verified":warp_verified if native else None,"shared_storage_verified":shared_verified if native else None,"shared_pcm_transport_verified":pcm_transport_verified if native else None,"formats":summaries,
            "stages":stage_rows,"format_parity":format_parity,"reference_parity":parity,
            "combined_talker_verified":combined_verified if native else None,
            "rax_execution":rax_execution if native else None,
            "predictor_frame_mean_ms":({k:statistics.mean(x[k] for x in predictor_profile) for k in predictor_profile[0]} if predictor_profile else None),
            "repeat_pcm_exact":repeat_exact}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",type=P,default=P(r"U:\six-stars-solution-2\engines\tts\qwenttscpp-nvidia-win-x64\tts-server.exe"))
    p.add_argument("--roots-server",type=P,default=P(r"U:\qwentts-roots-server\build-transport\Release\tts-server.exe"))
    p.add_argument("--native-build",type=P,default=P(r"U:\roots-vulkan\build\memory-fabric-native\Release"))
    p.add_argument("--models",type=P,default=P(os.environ.get("ROOTS_AUDIO_MODEL_DIR") or r"U:\six-stars-solution-2\models"))
    p.add_argument("--reference",type=P,default=P(r"U:\roots-vulkan\elusiaa_clone.wav"))
    p.add_argument("--work",type=P,default=P(r"U:\roots-vulkan\build\tts-server-comparison"))
    p.add_argument("--stripe-dir",type=P,action="append",default=[])
    p.add_argument("--native-cache",type=P,help="reuse an existing controller work directory; stop other sessions first")
    p.add_argument("--compare-overlap",action="store_true",help="run an additional Roots session with bounded codec/acoustic overlap")
    p.add_argument("--compare-warp",action="store_true",help="test grouped warp-reduction kernel route in a separate serial Roots session")
    p.add_argument("--compare-shared",action="store_true",help="compare the combined codec/DAC shared-storage route")
    p.add_argument("--only-shared",action="store_true",help="run only the shared route; no live baseline comparison")
    p.add_argument("--shared-pcm",action="store_true",help="use RQA2 shared PCM publication with updated standard server")
    p.add_argument("--compare-combined",action="store_true",help="with --only-shared, A/B test one talker graph instead of separate trunk and head")
    p.add_argument("--compare-rax",nargs="+",choices=("fp32","digit8","digit8_residual","q8_1_compat","q8_1_ordered","mixed"),help="with --only-shared, compare actual RAX projection routes")
    p.add_argument("--rax-rules",default="",help="mixed route only: comma-separated NxK=route overrides; other shapes stay native")
    p.add_argument("--rax-group-limit",type=int,default=8,help="maximum compatible projections sharing one activation preparation (1..16)")
    p.add_argument("--rax-coalesce",action="store_true",help="merge contiguous packed RAX projections into one projection when numerical policies agree")
    p.add_argument("--rax-worker",choices=("all","predictor","talker"),default="all",help="isolate RAX to the named recurrent worker")
    p.add_argument("--require-idle-gpu",action="store_true",help=argparse.SUPPRESS) # legacy flag, intentionally ignored
    p.add_argument("--profile-predictor",action="store_true",help="measure native frame upload, graph, GPU and readback timing")
    p.add_argument("--stream-first-frames",type=int,default=1)
    p.add_argument("--stream-chunk-frames",type=int,default=8)
    p.add_argument("--repeat",type=int,default=10)
    p.add_argument("--text",default="Welcome to the light.")
    a=p.parse_args()
    if not 1<=a.repeat<=50: p.error("repeat 1..50")
    if not 1<=a.stream_first_frames<=32 or not 1<=a.stream_chunk_frames<=32: p.error("stream frames 1..32")
    if (a.compare_combined or a.compare_rax) and not a.only_shared: p.error("combined and RAX comparisons require --only-shared")
    if a.compare_rax and a.compare_combined: p.error("isolate RAX from the combined talker experiment")
    if a.compare_rax: a.compare_rax=list(dict.fromkeys(a.compare_rax))
    if not 1<=a.rax_group_limit<=16: p.error("RAX group limit 1..16")
    if a.rax_coalesce and not a.compare_rax: p.error("--rax-coalesce requires --compare-rax")
    if bool(a.rax_rules)!=bool(a.compare_rax and "mixed" in a.compare_rax): p.error("--rax-rules and mixed comparison must be used together")
    if a.only_shared and (a.compare_shared or a.compare_warp or a.compare_overlap): p.error("--only-shared is exclusive with comparison flags")
    a.models=a.models.resolve();a.reference=a.reference.resolve();a.native_build=a.native_build.resolve();a.work=a.work.resolve()
    a.stripe_dir=[x.resolve() for x in a.stripe_dir]
    if a.native_cache: a.native_cache=a.native_cache.resolve()
    elif a.compare_overlap or a.compare_warp or a.compare_shared or a.compare_combined or a.compare_rax: a.native_cache=a.work/"roots"/"native-cache"
    baseline=None if a.only_shared else executable(a.baseline);roots=executable(a.roots_server)
    for path in (a.reference,a.models/"tts"/"qwen-talker-0.6b-base-Q8_0.gguf",a.models/"tts"/"qwen-tokenizer-12hz-Q8_0.gguf",a.native_build/"roots-qwen-native-recurrent.exe"):
        if not path.is_file(): raise FileNotFoundError(path)
    a.work.mkdir(parents=True,exist_ok=True)
    result={};a.reference_pcm={}
    cases=[("roots-shared",roots)] if a.only_shared else [("ggml",baseline),("roots",roots)]
    if a.compare_overlap: cases.append(("roots-overlap",roots))
    if a.compare_warp: cases.append(("roots-warp",roots))
    if a.compare_shared: cases.append(("roots-shared",roots))
    if a.compare_combined: cases.append(("roots-shared-combined",roots))
    if a.compare_rax:
        cases.extend(("roots-shared-rax-"+route,roots) for route in a.compare_rax)
    for kind,exe in cases:
        try: result[kind]=compare_one(a,kind,exe,a.work/kind)
        except Exception as exc:
            if not kind.startswith("roots-shared-rax-"): raise
            result[kind]={"qualified":False,"error":str(exc)}
        # Preserve each completed benchmark even if a later route fails.
        (a.work/kind/"summary.json").write_text(json.dumps(result[kind],indent=2),encoding="utf-8")
        print("BACKEND_SUMMARY "+json.dumps({"backend":kind,**result[kind]}),flush=True)
    if a.compare_overlap:
        result["overlap_pcm_parity"]=exact_reference(result["roots-overlap"],result["roots"])
    if a.compare_warp:
        result["warp_pcm_parity"]=exact_reference(result["roots-warp"],result["roots"])
    if a.compare_shared:
        result["shared_pcm_parity"]=exact_reference(result["roots-shared"],result["roots"])
        checks=result["roots-shared"]["reference_parity"]
        result["shared_within_one_lsb"]=bool(checks) and all(x["same_length"] and x["max_lsb"]<=1 for x in checks)
    if a.compare_combined:
        result["combined_pcm_parity"]=exact_reference(result["roots-shared-combined"],result["roots-shared"])
        checks=result["roots-shared-combined"]["reference_parity"]
        result["combined_within_one_lsb"]=bool(checks) and all(x["same_length"] and x["max_lsb"]<=1 for x in checks)
    if a.compare_rax:
        baseline_pcm=result["roots-shared"]["formats"]["pcm"]
        qualification=[]
        for route in a.compare_rax:
            item=result["roots-shared-rax-"+route]
            if "error" in item:
                qualification.append({"route":route,"qualified":False,"error":item["error"]});continue
            checks=item["reference_parity"]
            exact=exact_reference(item,result["roots-shared"])
            fmt=item["formats"]["pcm"];ratio=baseline_pcm["median_elapsed_ms"]/fmt["median_elapsed_ms"]
            qualification.append({"route":route,"exact_waveform":exact,"median_stream_speedup":ratio,
                "audio_seconds":fmt["audio_seconds"],"mean_rtf_speedup":baseline_pcm["rtf"]/fmt["rtf"],
                "first_pcm_ms":fmt["median_first_byte_ms"],"underrun_ms":fmt["playback_underrun_ms"],
                "qualified":exact and ratio>=1.05 and fmt["playback_underrun_ms"]==0 and fmt["median_first_byte_ms"]<=baseline_pcm["median_first_byte_ms"]*1.05})
        winners=[x for x in qualification if x["qualified"]]
        result["rax_qualification"]={"routes":qualification,"recommended_exact_route":max(winners,key=lambda x:x["median_stream_speedup"])["route"] if winners else "off",
            "scope":a.rax_worker,"automatic_promotion":False}
        print("RAX_QUALIFICATION "+json.dumps(result["rax_qualification"]),flush=True)
    print("COMPARISON "+json.dumps(result),flush=True)
    report="shared-only.json" if a.only_shared else "comparison.json"
    (a.work/report).write_text(json.dumps(result,indent=2),encoding="utf-8")

if __name__=="__main__": main()
