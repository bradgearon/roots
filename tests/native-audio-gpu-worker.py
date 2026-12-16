"""Owner-controlled Windows runner for native Whisper GPU qualification.

Never upload fixture data, token text or raw fixture logs. The fixture is
read in place, and the raw diagnostic log is retained on the worker only.
"""
import os
import importlib.util
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(os.environ.get("GITHUB_WORKSPACE", pathlib.Path(__file__).resolve().parents[1]))
BUILD = ROOT / "build" / "audio-worker"
FIXTURE = pathlib.Path(os.environ.get("ROOTS_AUDIO_FIXTURE") or r"U:\roots-vulkan\build\elusiaa-full-context.bin")
PATTERNS = tuple(map(re.compile, (
    r"registers=\d+ objects=\d+",
    r"whisper_weight_ingress workers=\d+ lanes=\d+ bytes=\d+ ms=[\d.eE+-]+",
    r"resident_execution_phases=\d+",
    r"dynamic_decode_programs=1 replay_steps=\d+",
    r"whisper_checkpoint_ranges_loaded=yes tensors=\d+ fp16_bytes=\d+ staged_dma_bytes=\d+ physical_read=\d+ unbuffered=\d+ setup_ms=[\d.eE+-]+",
    r"whisper_token_suppression_validated=yes eot=\d+",
    r"cpu_reference_skipped=yes independent_fixture_reference=yes",
    r"instructions=\d+ passes=\d+ work=\d+",
    r"resident_fixture_bytes=\d+ fabric_budget_bytes=\d+",
    r"resident_phase=\d+ route=(interpreter|compiled) iteration=\d+ execute_ms=[\d.eE+-]+ kernel_ms=[\d.eE+-]+ prepared_hit=\d+",
    r"cuda_route=(interpreter|compiled) iteration=\d+ execute_ms=[\d.eE+-]+ kernel_ms=[\d.eE+-]+ graph=[01] prepared_hit=\d+",
    r"cuda_route=(interpreter|compiled) first_ms=[\d.eE+-]+ warm_median_ms=[\d.eE+-]+ warm_min_ms=[\d.eE+-]+ warm_max_ms=[\d.eE+-]+ warm_runs=\d+ between_run_uploads=0",
    r"resident_decode_route=(interpreter|compiled) warm_ms_per_token=[\d.eE+-]+ raw_tokens_per_second=[\d.eE+-]+ decode_steps=\d+",
    r"cuda_independent_fixture_outputs_validated=yes outputs=\d+",
    r"cuda_validated=yes payload_h2d=0 payload_d2h=0",
    r"whisper_encoder_chain_validated=yes blocks=\d+ final_norm=[01]",
    r"whisper_causal_prefill_validated=yes prompt_rows=\d+",
    r"whisper_resident_decode_validated=yes steps=\d+ encoder_runs=1 cross_kv_reused=yes self_kv_appended=yes",
    r"real_audio_fixture_validated=yes frames=\d+ mels=\d+ normalization=window_global",
    r"tensor work budget|tensor program budget|tensor extent limit|audio numeric mismatch|audio CUDA parity|cannot open real audio fixture",
)))

def executable(name, *fallbacks):
    found = shutil.which(name)
    if found:
        return found
    for candidate in fallbacks:
        if pathlib.Path(candidate).is_file():
            return candidate
    raise SystemExit(f"Required runner executable not found: {name}")

def run(args):
    subprocess.run([str(a) for a in args], cwd=ROOT, check=True)

def main():
    if os.environ.get("RUNNER_NAME", "").upper() != "GRASSHOPPAH":
        raise SystemExit("This job is authorized only on GRASSHOPPAH")
    if sys.platform != "win32":
        raise SystemExit("Windows runner required")
    print("worker_identity_validated=yes", flush=True)
    run([sys.executable, ROOT/"tests/audio-cache-identity-check.py"])
    smi = executable("nvidia-smi", r"C:\Windows\System32\nvidia-smi.exe",
                     r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe")
    run([smi, "--query-gpu=name,memory.total,memory.free", "--format=csv"])
    import numpy
    print("NumPy", numpy.__version__, flush=True)
    cmake = executable("cmake", r"C:\Program Files\CMake\bin\cmake.exe")
    ctest = executable("ctest", str(pathlib.Path(cmake).with_name("ctest.exe")))
    run([cmake, "-S", ROOT / "native/memory-fabric", "-B", BUILD,
         "-G", "Visual Studio 17 2022", "-A", "x64",
         f"-DPython3_EXECUTABLE={sys.executable}", "-DROOTS_MEMORY_FABRIC_CUDA_DRIVER=ON"])
    run([cmake, "--build", BUILD, "--config", "Release", "--target",
         "roots-tensor-audio-check", "roots-tensor-audio-cuda-check", "roots-audio-range-projection-check", "roots-qwen-native-stack-check", "roots-qwen-native-recurrent", "roots-audio-stripe-ingress-check", "roots-striped-hello", "--parallel", "12"])
    result = subprocess.run([ctest, "--test-dir", str(BUILD), "-C", "Release",
                             "-R", "memory-fabric-(tensor-audio|audio-model-ranges)",
                             "--no-tests=error", "--output-on-failure"],
                            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors="replace")
    print(result.stdout, flush=True)
    if (result.returncode or re.search(r"\b(skipped|not run)\b", result.stdout, re.I)
            or not re.search(r"100% tests passed.*out of 5", result.stdout)):
        raise SystemExit("Audio regression qualification incomplete")
    if not FIXTURE.is_file():
        raise SystemExit("Full-context fixture not visible; configure ROOTS_AUDIO_FIXTURE for runner account")
    local = pathlib.Path(os.environ["RUNNER_WORKSPACE"]) / "roots-audio-worker-logs"
    local.mkdir(parents=True, exist_ok=True)
    log = local / (os.environ["GITHUB_RUN_ID"] + "-" + os.environ["GITHUB_RUN_ATTEMPT"] + ".log")
    exe = BUILD / "Release" / "roots-tensor-audio-cuda-check.exe"
    print("full_context_qualification_started=yes", flush=True)
    qualify_fixture(exe,FIXTURE,log)
    print("grasshoppah_full_context_validated=yes", flush=True)
    models = pathlib.Path(os.environ.get("ROOTS_AUDIO_MODEL_DIR") or r"U:\six-stars-solution-2\models")
    whisper = models / "asr" / "ggml-large-v3-turbo.bin"
    talker = models / "tts" / "qwen-talker-0.6b-base-Q8_0.gguf"
    codec = models / "tts" / "qwen-tokenizer-12hz-Q8_0.gguf"
    if not all(p.is_file() for p in (whisper,talker,codec)):
        raise SystemExit("Native checkpoint files not visible to worker; configure ROOTS_AUDIO_MODEL_DIR")
    stripe_dirs=[pathlib.Path(p.strip()) for p in os.environ.get("ROOTS_AUDIO_STRIPE_DIRS","").split(";") if p.strip()]
    if stripe_dirs:
        spec=importlib.util.spec_from_file_location("audio_storage",ROOT/"tests/prepare-audio-storage.py")
        storage=importlib.util.module_from_spec(spec);spec.loader.exec_module(storage)
        prepared=storage.prepare(BUILD/"Release/roots-striped-hello.exe",local.parent/"roots-audio-storage-cache",
                                 [whisper,talker,codec],stripe_dirs)
        os.environ["ROOTS_AUDIO_ROOTSMAP_DIR"]=str(prepared)
    else:
        print("audio_rootsmap_preparation=not_configured threaded_source=yes",flush=True)
    run([sys.executable, ROOT / "tests/native-audio-range-projections.py",
         "--exe",BUILD / "Release/roots-audio-range-projection-check.exe",
         "--whisper",whisper,"--talker",talker,"--codec",codec])
    run([BUILD/"Release/roots-audio-stripe-ingress-check.exe",local])
    run([sys.executable,ROOT/"tests/qwen-native-recurrent-parity.py",
         "--exe",BUILD/"Release/roots-qwen-native-recurrent.exe","--model",talker])
    with tempfile.TemporaryDirectory(prefix="roots-qwen-stack-",dir=local) as temp:
        for stack,model in (("talker",talker),("code_pred",talker),("codec",codec)):
            fixture=pathlib.Path(temp)/(stack+".bin")
            flags=["--codes"] if stack=="codec" else []
            run([sys.executable,ROOT/"tests/prepare-qwen-native-stack.py","--model",model,
                 "--stack",stack,"--rows","3","--output",fixture,*flags])
            run([BUILD/"Release/roots-qwen-native-stack-check.exe",model,fixture,"5"])
            print(f"grasshoppah_qwen_stack_validated=yes stack={stack}",flush=True)
        dac_fixture=pathlib.Path(temp)/"dac.bin"
        run([sys.executable,ROOT/"tests/prepare-qwen-native-dac.py","--model",codec,
             "--rows","1","--upsample","--output",dac_fixture])
        run([exe,"--dac-fixture",dac_fixture,"3"])
        print("grasshoppah_qwen_dac_validated=yes",flush=True)
        reference=pathlib.Path(os.environ.get("ROOTS_AUDIO_REFERENCE") or r"U:\roots-vulkan\elusiaa_clone.wav")
        if reference.is_file():
            speaker=pathlib.Path(temp)/"speaker.bin"
            speaker_log=log.with_suffix(".speaker.log")
            voice_embedding=pathlib.Path(temp)/"speaker.f32"
            # Personal audio, embeddings and parity mismatch values remain on
            # GRASSHOPPAH. Never print the raw preparation or execution logs.
            with log.with_suffix(".speaker-prepare.log").open("w",encoding="utf-8") as prep:
                result=subprocess.run([sys.executable,str(ROOT/"tests/prepare-qwen-native-speaker.py"),
                    "--model",str(talker),"--reference",str(reference),"--output",str(speaker)],
                    cwd=ROOT,stdout=prep,stderr=subprocess.STDOUT)
            if result.returncode:
                raise SystemExit("Speaker fixture preparation failed; private local log retained")
            with speaker_log.open("w",encoding="utf-8") as private:
                result=subprocess.run([str(exe),"--speaker-fixture",str(speaker),"3",str(voice_embedding)],
                    cwd=ROOT,stdout=private,stderr=subprocess.STDOUT)
            qualified=False
            for line in speaker_log.read_text(encoding="utf-8",errors="replace").splitlines():
                if re.fullmatch(r"resident_voice_route=(interpreter|compiled) warm_ms_per_prompt=[\d.eE+-]+ prompt_replays=\d+",line):
                    print(line,flush=True)
                if re.fullmatch(r"qwen_speaker_conditioning_validated=yes frames=\d+ embedding_width=\d+ extraction_runs_per_trial=1 resident_prompt_replays=3",line):
                    qualified=True
                    print(line,flush=True)
            if result.returncode or not qualified:
                raise SystemExit("Native speaker conditioning failed; private local log retained")
            print("grasshoppah_qwen_speaker_validated=yes",flush=True)
            # Keep WAV, voice state, runtime logs and generated tokens private.
            # The native model processes warm all graphs before the first
            # measured utterance and remain resident across both requests.
            session=pathlib.Path(temp)/"session";session.mkdir()
            tts_log=log.with_suffix(".tts.log")
            with tts_log.open("w",encoding="utf-8") as private:
                result=subprocess.run([sys.executable,str(ROOT/"tests/qwen-native-session.py"),
                    "--build",str(BUILD/"Release"),"--model",str(talker),"--codec",str(codec),
                    "--voice",str(voice_embedding),"--work",str(session),"--frames","16",
                    "--text","Hello.","--repeat","2","--native-predictor","--output",str(local/(os.environ["GITHUB_RUN_ID"]+"-elusiaa.wav"))],
                    cwd=ROOT,stdout=private,stderr=subprocess.STDOUT)
            for diagnostic in session.glob("*.log"):
                shutil.copyfile(diagnostic,log.with_suffix(".tts-"+diagnostic.name))
                if diagnostic.name in ("talker.log","code_pred.log","codec.log"):
                    for line in diagnostic.read_text(encoding="utf-8",errors="replace").splitlines():
                        if re.fullmatch(r"qwen_filesystem_array=(yes|no) queue_requests=\d+ worker_jobs=\d+ read_ahead_bytes=\d+ fallback_bytes=\d+",line):
                            print(f"qwen_session_{diagnostic.stem} "+line,flush=True)
                        if re.fullmatch(r"qwen_weight_ingress workers=\d+ lanes=\d+ bytes=\d+ physical_read=\d+ unbuffered=\d+ requests=\d+ ms=[\d.eE+-]+ GBps=[\d.eE+-]+",line):
                            print(f"qwen_session_{diagnostic.stem} "+line,flush=True)

            dac_log=session/"dac.log"
            if dac_log.is_file():
                for line in dac_log.read_text(encoding="utf-8",errors="replace").splitlines():
                    if re.fullmatch(r"qwen_dac_route_calibrated=yes baseline_ms=[\d.eE+-]+ tiled_ms=[\d.eE+-]+ tiled_parity=(yes|no) tiled_launches=\d+ selected=(tiled|baseline)",line):
                        print(line,flush=True)

            ready=complete=False;requests=0
            for line in tts_log.read_text(encoding="utf-8",errors="replace").splitlines():
                if re.fullmatch(r"qwen_tts_startup_stage=(acoustic|tokenizer|conditioning_weights|codec_plans|codec_graph|dac_graph|warm_utterance)",line):
                    print(line,flush=True)
                if re.fullmatch(r"qwen_startup_parallel=(yes|no) storage_workers_per_model=\d+",line) or re.fullmatch(r"qwen_startup_(loaded|warmed)=(talker|code_pred|codec|dac) elapsed_ms=[\d.]+",line) or re.fullmatch(r"qwen_startup_all_loaded=yes elapsed_ms=[\d.]+",line):
                    print(line,flush=True)
                if re.fullmatch(r"qwen_metadata_cache=(hit|prepared)",line) or re.fullmatch(r"qwen_startup_(metadata|rootsmap|voice)_ms=[\d.]+",line):
                    print(line,flush=True)
                if line=="qwen_native_predictor_validated=yes greedy_and_topk=yes":
                    print(line,flush=True)
                if re.fullmatch(r"qwen_tts_plan_(started|ready|cache_hit)=(codec-plan|dac-plan)",line) or re.fullmatch(r"qwen_tts_plan_failed=(codec-plan|dac-plan) exit=-?\d+",line):
                    print(line,flush=True)
                if re.fullmatch(r"qwen_tts_error_type=(ValueError|KeyError|IndexError|RuntimeError|MemoryError|CalledProcessError|OSError|FileNotFoundError|TypeError|OverflowError|BrokenPipeError|NameError|ImportError|AttributeError|AssertionError)",line):
                    print(line,flush=True)
                if re.fullmatch(r"qwen_native_tts_ready=yes warmup_utterances=1 prefix_cached=yes cold_ms=[\d.]+",line):
                    ready=True;print(line,flush=True)
                if re.fullmatch(r"qwen_native_tts_request=yes index=\d+ frames=\d+ samples=\d+ rate=24000 elapsed_ms=[\d.]+ first_code_ms=[\d.]+ codec_ms=[\d.]+ rtf=[\d.]+ stop=(eos|limit)",line):
                    requests+=1;print(line,flush=True)
                if line=="qwen_native_tts_session_complete=yes":
                    complete=True;print(line,flush=True)
            if result.returncode or not (ready and complete and requests==2):
                raise SystemExit("Native TTS session qualification failed; private local diagnostic log retained")
            print("grasshoppah_native_tts_validated=yes requests=2",flush=True)
            # Restart with identical local fixtures to qualify reuse, not
            # just a second request in the same resident process.
            restart_log=log.with_suffix(".tts-restart.log")
            with restart_log.open("w",encoding="utf-8") as private:
                restart=subprocess.run([sys.executable,str(ROOT/"tests/qwen-native-session.py"),
                    "--build",str(BUILD/"Release"),"--model",str(talker),"--codec",str(codec),
                    "--voice",str(voice_embedding),"--work",str(session),"--frames","16",
                    "--text","Hello.","--repeat","1","--native-predictor","--stream-test","--stream-first-frames","2","--stream-chunk-frames","8","--stream-overlap","--output",str(local/(os.environ["GITHUB_RUN_ID"]+"-cached-elusiaa.wav"))],
                    cwd=ROOT,stdout=private,stderr=subprocess.STDOUT)
            restart_text=restart_log.read_text(encoding="utf-8",errors="replace")
            route_text=(session/"dac.log").read_text(encoding="utf-8",errors="replace")
            if restart.returncode or not all(x in restart_text for x in (
                    "qwen_tts_plan_cache_hit=codec-plan","qwen_tts_plan_cache_hit=dac-plan","qwen_metadata_cache=hit",
                    "qwen_native_tts_session_complete=yes","qwen_stream_prefix_validated=yes","qwen_stream_request_validated=yes","qwen_stream_schedule first_frames=2 steady_frames=8 overlap=yes")) or not re.search(r"^qwen_dac_route_cache=hit selected=(tiled|baseline) parity=yes$",route_text,re.M):
                raise SystemExit("Native TTS cached restart failed; private local logs retained")
            for line in restart_text.splitlines():
                if re.fullmatch(r"qwen_native_tts_ready=yes warmup_utterances=1 prefix_cached=yes cold_ms=[\d.]+",line):
                    print("cached_restart "+line,flush=True)
                if re.fullmatch(r"qwen_stream_prefix_validated=yes chunk_frames=\d+ max_abs=[\d.eE+-]+",line) or re.fullmatch(r"qwen_stream_request_validated=yes chunks=\d+ first_pcm_ms=[\d.]+ max_abs=[\d.eE+-]+",line):
                    print(line,flush=True)

            print("grasshoppah_tts_cached_restart_validated=yes",flush=True)

        else:
            print("grasshoppah_qwen_speaker_skipped=reference_not_visible",flush=True)


    print("full_context_checkpoint_qualification_started=yes",flush=True)
    qualify_fixture(exe,FIXTURE,log.with_suffix(".checkpoint.log"),whisper)
    print("grasshoppah_checkpoint_context_validated=yes",flush=True)
    # Reference audio stays local. Use an ephemeral fixture and private raw log.
    reference=pathlib.Path(os.environ.get("ROOTS_AUDIO_REFERENCE") or r"U:\roots-vulkan\elusiaa_clone.wav")
    if reference.is_file():
        with tempfile.TemporaryDirectory(prefix="roots-native-policy-",dir=local) as temp:
            policy_fixture=pathlib.Path(temp)/"policy.bin"
            with log.with_suffix(".policy-prepare.log").open("w",encoding="utf-8") as prep:
                subprocess.run([sys.executable,str(ROOT/"tests/prepare-audio-native-fixture.py"),
                    "--reference",str(reference),"--whisper-model",str(whisper),"--offset","0",
                    "--full-context","--encoder-blocks","32","--decoder-prompt","50258,50259,50360,50364",
                    "--decode-steps","2","--text-only","--output",str(policy_fixture)],
                    cwd=ROOT,stdout=prep,stderr=subprocess.STDOUT,check=True)
            qualify_fixture(exe,policy_fixture,log.with_suffix(".generation.log"),whisper,128)
            print("grasshoppah_text_generation_validated=yes",flush=True)
    else:
        print("grasshoppah_text_generation_skipped=reference_not_visible",flush=True)



def qualify_fixture(exe,fixture,log,checkpoint=None,generate=0):
    full = decode = loaded = generated = False
    command=[str(exe),"--fixture",str(fixture),"--repeat","3","--graph","--gpu-only"]
    if checkpoint:
        command += ["--checkpoint",str(checkpoint)]
    if generate:
        command += ["--generate",str(generate)]
    with log.open("w", encoding="utf-8", newline="") as out:
        with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors="replace") as proc:
            for line in proc.stdout:
                out.write(line)
                out.flush()
                line = line.rstrip("\r\n")
                if any(p.fullmatch(line) for p in PATTERNS):
                    print(line, flush=True)
                if re.fullmatch(r"whisper_checkpoint_ranges_loaded=yes tensors=\d+ fp16_bytes=[1-9]\d* staged_dma_bytes=\d+ physical_read=\d+ unbuffered=\d+ setup_ms=[\d.eE+-]+",line):
                    loaded=True
                if re.fullmatch(r"whisper_generation_complete=yes tokens=\d+ stop=(eot|limit) scalar_d2h_bytes=\d+ payload_h2d=0 elapsed_ms=[\d.eE+-]+",line):
                    generated=True
                    print(line,flush=True)
                if re.fullmatch(r"real_audio_fixture_validated=yes frames=3000 mels=\d+ normalization=window_global", line):
                    full = True
                if re.fullmatch(r"whisper_resident_decode_validated=yes steps=\d+ encoder_runs=1 cross_kv_reused=yes self_kv_appended=yes", line):
                    decode = True
            code = proc.wait()
    if code:
        raise SystemExit(f"Full-context qualification failed (exit {code}); raw log retained locally")
    if not (full and decode):
        raise SystemExit("Full-context or resident decode completion marker missing")
    if checkpoint and not loaded:
        raise SystemExit("Original FP16 checkpoint range marker missing")
    if generate and not generated:
        raise SystemExit("Generation completion marker missing")


if __name__ == "__main__":
    main()
