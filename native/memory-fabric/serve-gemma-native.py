#!/usr/bin/env python3
"""Loopback-only experimental HTTP adapter for a retained native Gemma plan."""
import argparse
import json
import pathlib
import subprocess
import queue
import threading
import os
import hmac
import socket
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
from live_knowledge_broker import Broker

class LoopbackServer(HTTPServer):
    # On Windows SO_REUSEADDR can permit an overlapping live bind.
    # Reserve the actual endpoint before any native model allocation.
    allow_reuse_address = os.name != "nt"

    def server_bind(self):
        if os.name == "nt":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class LiveLoopbackServer(ThreadingMixIn, LoopbackServer):
    # Only explicit, authenticated live mode needs concurrent HTTP ingress.
    daemon_threads = True
    block_on_close = False
    def __init__(self, *args):
        self.slots = threading.BoundedSemaphore(16)
        super().__init__(*args)
    def process_request(self, request, address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except BaseException:
            self.slots.release()
            raise
    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.slots.release()

def fields(line):
    return dict(x.split("=",1) for x in line.split() if "=" in x)

class Decoder:
    def __init__(self,a):
        cmd=[str(a.exe.resolve()),str(a.plan.resolve()),
            "--gguf",str(a.gguf.resolve()),"--whole-token","--stream-load","--session",
            "--quiet","--temperature",str(a.temperature),"--prepared"]
        if a.no_prepared:cmd.remove("--prepared")
        if a.gpu_embeddings:cmd.append("--gpu-embeddings")
        if a.fast_gemv:cmd.append("--fast-gemv")
        for flag in ("vector_gemv","multi_row_gemv","dynamic_attention","gpu_positions"):
            if getattr(a,flag):cmd.append("--"+flag.replace("_","-"))
        if a.fuse_epilogues:cmd.append("--fuse-epilogues")
        if a.no_shared_weights:cmd.append("--no-shared-weights")
        if a.gpu_greedy:cmd.append("--gpu-greedy")
        self.proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,text=True,bufsize=1)
        self.queue=queue.Queue()
        def reader():
            try:
                for line in self.proc.stdout:self.queue.put(line.strip())
            finally:self.queue.put(None)
        threading.Thread(target=reader,daemon=True).start()
        self.tokenizer=None
        try:
            while True:
                line=self.next()
                if line.startswith("session_ready "):
                    data=fields(line);self.prompt_count=int(data["prompt_tokens"])
                    self.predictions=int(data["predictions"]);self.vocab=int(data["vocab"]);self.capacity=int(data.get("context_capacity",0));self.reusable=int(data.get("reusable_position",0))
                    break
                print(line,flush=True)
            if a.tokenizer:
                from tokenizers import Tokenizer
                self.tokenizer=Tokenizer.from_file(str(a.tokenizer))
        except BaseException:
            self.close();raise

    def next(self):
        try:line=self.queue.get(timeout=300)
        except queue.Empty:
            self.proc.kill()
            raise RuntimeError("native decoder timeout")
        if line is None:raise RuntimeError("native decoder exited")
        return line

    def complete(self,body):
        if not isinstance(body,dict):raise ValueError("JSON object required")
        prompt=body.get("prompt")
        if isinstance(prompt,str):
            if self.tokenizer is None:raise ValueError("text requires --tokenizer")
            prompt=self.tokenizer.encode(prompt).ids
        if not isinstance(prompt,list) or not prompt or any(type(x) is not int or not 0<=x<self.vocab for x in prompt):
            raise ValueError("prompt must contain valid token IDs")
        count=body.get("n_predict",1 if self.capacity else self.predictions)
        if self.capacity:
            if type(count) is not int or count<1 or len(prompt)+count-1>self.capacity:
                raise ValueError(f"prompt plus generated inputs must fit {self.capacity} positions")
        elif len(prompt)!=self.prompt_count or count!=self.predictions:
            raise ValueError(f"plan requires {self.prompt_count} input tokens and {self.predictions} predictions")
        if body.get("stream",False):raise ValueError("streaming HTTP not implemented")
        if self.proc.poll() is not None:raise RuntimeError("native decoder exited")
        line=" ".join(map(str,prompt))
        if self.capacity:line=f"complete {count} "+line
        self.proc.stdin.write(line+"\n");self.proc.stdin.flush()
        tokens=[];telemetry={}
        while True:
            line=self.next()
            if line.startswith("session_error"):raise ValueError(line)
            if line.startswith("prediction="):tokens.append(int(fields(line)["token_id"]))
            elif line.startswith("native_gemma "):telemetry=fields(line)
            elif line.startswith("session_result "):break
        if not tokens:raise RuntimeError("native decoder returned no tokens")
        result={"tokens":tokens,"tokens_predicted":len(tokens),"tokens_evaluated":len(prompt),
                "telemetry":telemetry,"stop":True}
        if self.tokenizer is not None:result["content"]=self.tokenizer.decode(tokens)
        return result

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write("quit\n");self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:self.proc.kill();self.proc.wait()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend",choices=("native","rax","rct"),default="native")
    p.add_argument("--exe",type=pathlib.Path,required=True)
    p.add_argument("--gguf",type=pathlib.Path)
    p.add_argument("--map",type=pathlib.Path)
    p.add_argument("--rax",choices=("all","off","q6","plan"),default="all")
    p.add_argument("--plan",type=pathlib.Path)
    p.add_argument("--selection")
    p.add_argument("--gpu-layers",type=int)
    p.add_argument("--context",type=int)
    p.add_argument("--elastic-kv",action="store_true")
    p.add_argument("--operation-memo-mib",type=int)
    p.add_argument("--partial-memo-mib",type=int)
    p.add_argument("--attention",choices=("stock","recursive","mesh"))
    from rax_http_backend import add_raw_rax_options
    add_raw_rax_options(p)
    p.add_argument("--tokens")
    p.add_argument("--prompt-mode",choices=("raw","chat","formatted"),default="raw")
    p.add_argument("--verbose","-v",action="store_true")
    p.add_argument("--threads",type=int,default=20)
    p.add_argument("--threads-batch",type=int,default=24)
    p.add_argument("--instance",default="standalone")
    p.add_argument("--tokenizer",type=pathlib.Path)
    p.add_argument("--port",type=int,default=8081)
    p.add_argument("--temperature",type=float,default=0)
    p.add_argument("--no-prepared",action="store_true")
    p.add_argument("--fuse-epilogues",action="store_true")
    p.add_argument("--fast-gemv",action="store_true")
    for flag in ("vector-gemv","multi-row-gemv","dynamic-attention","gpu-positions"):
        p.add_argument("--"+flag,action="store_true")
    p.add_argument("--no-shared-weights",action="store_true")
    p.add_argument("--gpu-embeddings",action="store_true")
    p.add_argument("--gpu-greedy",action="store_true")
    a=p.parse_args()
    if a.context is None:a.context=(8192 if a.elastic_kv else 2048) if a.backend=="rax" else 512
    if a.selection is None:a.selection="gpu@auto+elastic+workers" if a.backend=="rax" else "26-29@auto+workers"
    if a.gpu_layers is None:a.gpu_layers=30 if a.backend=="rax" else 20
    if a.gpu_greedy and a.temperature!=0:p.error("GPU greedy requires temperature 0")
    rax=a.backend in ("rax","rct")
    key=os.environ.get("ROOTS_RESIDENT_API_KEY","") if rax else ""
    if rax:
        if a.temperature!=0:p.error("RAX requires temperature 0")
        if a.backend=="rct":
            if not a.plan or a.gguf or a.tokenizer:p.error("RCT requires --plan and owns the packaged tokenizer; no raw --gguf")
            from rax_http_backend import RctDecoder as ResidentDecoder
        else:
            if not a.gguf or a.plan or a.tokenizer or a.map:p.error("RAX requires raw --gguf and owns its native tokenizer and runtime")
            from rax_http_backend import RaxDecoder as ResidentDecoder, raw_rax_arguments
            try:
                raw_rax_arguments(a)
            except ValueError as e:p.error(str(e))
    else:
        if not a.plan or not a.gguf:p.error("--plan and --gguf are required for the native plan backend")
    decoder=None
    live_enabled = a.backend == "rax" and bool(key) and os.environ.get("ROOTS_RAX_LIVE_KNOWLEDGE") == "1"
    broker = Broker() if live_enabled else None
    owner_lock = threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,data):
            raw=json.dumps(data).encode()
            self.send_response(status);self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(raw)));self.end_headers();self.wfile.write(raw)
        def setup(self):
            super().setup();self.connection.settimeout(15)
        def authorized(self):
            host=self.headers.get("Host","")
            origin=self.headers.get("Origin")
            if host not in (f"localhost:{a.port}",f"127.0.0.1:{a.port}") or (origin is not None and origin!="http://"+host):
                self.reply(403,{"error":"local clients only"})
                return False
            if not rax or not key:return True
            actual=self.headers.get("Authorization","").encode("utf-8")
            if hmac.compare_digest(actual,("Bearer "+key).encode("utf-8")):return True
            self.reply(401,{"error":"authentication required"})
            return False
        def do_GET(self):
            if not self.authorized():return
            if rax:
                if self.path=="/v1/models":
                    alias=os.environ.get("ROOTS_MODEL_ALIAS") or "roots-"+a.backend
                    return self.reply(200,{"object":"list","data":[{"id":alias,"object":"model","owned_by":"roots"}]})
                if self.path not in ("/health","/props"):return self.reply(404,{"error":"not found"})
                try:
                    if owner_lock.acquire(blocking=False):
                        try:
                            status=decoder.refresh()
                        finally:
                            owner_lock.release()
                    else:
                        status=decoder.status_data.copy()
                        status["busy"]=True
                except (RuntimeError,OSError,ValueError):
                    return self.reply(503,{"status":"failed","backend":a.backend,"instance":a.instance})
                status["instance"]=a.instance
                status["total_slots"]=1
                return self.reply(200 if status["status"]=="ready" else 503,status)
            if self.path!="/health":return self.reply(404,{"error":"not found"})
            ok=decoder.proc.poll() is None
            self.reply(200 if ok else 503,{"status":"ready" if ok else "failed",
                "prompt_tokens":decoder.prompt_count,"predictions":decoder.predictions,"context_capacity":decoder.capacity,"reusable_position":bool(decoder.reusable)})
        def stream_completion(self,body,compatible):
            started=False
            disconnected=False
            def event(data):
                nonlocal started,disconnected
                if disconnected:return
                try:
                    if not started:
                        self.send_response(200)
                        self.send_header("Content-Type","text/event-stream; charset=utf-8")
                        self.send_header("Cache-Control","no-cache")
                        self.send_header("Connection","close")
                        self.end_headers()
                        self.close_connection=True
                        started=True
                    payload=data if isinstance(data,str) else json.dumps(data,ensure_ascii=True)
                    self.wfile.write(("data: "+payload+"\n\n").encode("utf-8"))
                    self.wfile.flush()
                except OSError:
                    # Drain this request so the shared native owner stays usable.
                    disconnected=True
                    self.close_connection=True
            def delta(text):
                if compatible:
                    event({"object":"text_completion","model":"roots-"+a.backend,
                           "choices":[{"index":0,"text":text,"finish_reason":None}]})
                else:
                    event({"content":text,"stop":False})
            try:
                result=decoder.complete(body,on_token=delta)
            except (ValueError,TypeError,RuntimeError,OSError) as e:
                if disconnected:return
                if not started:
                    return self.reply(400 if isinstance(e,(ValueError,TypeError)) else 503,{"error":str(e)})
                event({"error":str(e)})
                event("[DONE]")
                return
            if compatible:
                pt=result["tokens_evaluated"];ct=result["tokens_predicted"]
                event({"object":"text_completion","model":"roots-"+a.backend,
                       "choices":[{"index":0,"text":"","finish_reason":"stop" if result["stop"] else "length"}],
                       "usage":{"prompt_tokens":pt,"completion_tokens":ct,"total_tokens":pt+ct},
                       "telemetry":result["telemetry"]})
            else:
                event(dict(result,content="",stop=True,stopped_on_eos=result["stop"]))
            event("[DONE]")
        def live_post(self):
            if not broker or decoder.status_data.get("live_knowledge") != "yes":
                return self.reply(404,{"error":"live knowledge unavailable"})
            # This privileged local surface is not a browser API.
            if self.headers.get("Origin") is not None or self.headers.get("Referer") is not None:
                return self.reply(403,{"error":"native service clients only"})
            try:
                n=int(self.headers.get("Content-Length","0"))
                if not 0<n<=65536:raise ValueError("request size")
                body=json.loads(self.rfile.read(n))
                if not isinstance(body,dict):raise ValueError("JSON object required")
                op=self.path.rsplit("/",1)[-1]
                if op=="open":
                    session=broker.open(body.get("ttl",120))
                    return self.reply(200,{"request":session.id})
                session=broker.get(body.get("request"))
                if op=="publish":
                    sequence=session.publish(body.get("source"),body.get("content"))
                    return self.reply(200,{"queued":True,"sequence":sequence})
                if op=="cancel":
                    broker.close(session)
                    return self.reply(200,{"closed":True})
                if op!="complete":return self.reply(404,{"error":"not found"})
                payload=body.get("completion")
                reserve=body.get("reserve_tokens")
                if not isinstance(payload,dict) or payload.get("stream"):
                    raise ValueError("live completion requires a non-streaming request")
                if not owner_lock.acquire(blocking=False):
                    return self.reply(409,{"error":"model owner busy"})
                try:
                    session.attach()
                    result=decoder.complete_live(payload,reserve,session.retrieve,request_id=session.id)
                finally:
                    broker.close(session)
                    owner_lock.release()
                return self.reply(200,result)
            except (ValueError,TypeError) as e:return self.reply(400,{"error":str(e)})
            except (RuntimeError,OSError) as e:return self.reply(503,{"error":str(e)})
        def do_POST(self):
            if not self.authorized():return
            if self.path.startswith("/roots/live-knowledge/"):
                return self.live_post()
            compatible=rax and self.path=="/v1/completions"
            if self.path!="/completion" and not compatible:return self.reply(404,{"error":"not found"})
            try:
                n=int(self.headers.get("Content-Length","0"))
                if not 0<n<=65536:raise ValueError("request size")
                body=json.loads(self.rfile.read(n))
                if not isinstance(body,dict):raise ValueError("JSON object required")
                if "temperature" in body and body["temperature"]!=a.temperature:raise ValueError("temperature fixed at launch")
                # PLaMo's existing OpenAI text-completion client supplies
                # explicit output delimiters. Apply them to the returned text;
                # do not claim early native cancellation or token-level stopping.
                stops=body.get("stop")
                if stops:
                    if not compatible or body.get("stream",False):
                        raise ValueError("stop strings are supported for non-streaming text completions only")
                    if isinstance(stops,str):stops=[stops]
                    if not isinstance(stops,list) or len(stops)>4 or any(not isinstance(x,str) or not x or len(x)>256 for x in stops):
                        raise ValueError("invalid stop strings")
                    body.pop("stop",None)
                if body.get("stream",False):
                    if a.backend!="rax":raise ValueError("token streaming requires the resident RAX backend")
                    with owner_lock:
                        return self.stream_completion(body,compatible)
                with owner_lock:
                    result=decoder.complete(body)
                if stops:
                    end=min((result["content"].find(x) for x in stops if x in result["content"]),default=-1)
                    if end>=0:
                        result["content"]=result["content"][:end]
                        result["stop"]=True
            except (ValueError,TypeError) as e:return self.reply(400,{"error":str(e)})
            except (RuntimeError,OSError) as e:return self.reply(503,{"error":str(e)})
            if compatible:
                prompt_tokens=result["tokens_evaluated"];completion_tokens=result["tokens_predicted"]
                result={"object":"text_completion","model":os.environ.get("ROOTS_MODEL_ALIAS") or "roots-"+a.backend,
                        "choices":[{"index":0,"text":result["content"],
                                    "finish_reason":"stop" if result["stop"] else "length"}],
                        "usage":{"prompt_tokens":prompt_tokens,"completion_tokens":completion_tokens,
                                 "total_tokens":prompt_tokens+completion_tokens},
                        "telemetry":result["telemetry"]}
            self.reply(200,result)
    try:
        server_type=LiveLoopbackServer if live_enabled else LoopbackServer
        with server_type(("127.0.0.1",a.port),Handler) as server:
            decoder=ResidentDecoder(a) if a.backend=="rax" else ResidentDecoder(a) if rax else Decoder(a)
            if rax:
                print(f"Roots native model API: http://127.0.0.1:{a.port} backend={a.backend} context={decoder.capacity}",flush=True)
                if a.backend=="rax":
                    print("rax_service_ready="+json.dumps(decoder.status_data,sort_keys=True),flush=True)
                # Recheck local owner policy even without incoming HTTP
                # requests. The single native owner serializes requests
                # and resize/idle operations; no per-token HTTP calls.
                server.timeout=1
                deadline=time.monotonic()+1
                try:
                    while decoder.proc.poll() is None:
                        server.handle_request()
                        if time.monotonic()>=deadline:
                            if owner_lock.acquire(blocking=False):
                                try:
                                    decoder.refresh()
                                finally:
                                    owner_lock.release()
                            deadline=time.monotonic()+1
                except KeyboardInterrupt:pass
                if decoder.proc.poll() is not None:raise decoder.exit_error()
            else:
                print(f"Roots native decoder: http://127.0.0.1:{a.port} prompt_tokens={decoder.prompt_count} predictions={decoder.predictions}",flush=True)
                try:server.serve_forever()
                except KeyboardInterrupt:pass
    finally:
        if decoder is not None:decoder.close()

if __name__=="__main__":
    main()
