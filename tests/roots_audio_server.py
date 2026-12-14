"""Local Qwen-compatible speech endpoints backed by the resident Roots engine.

One engine, one active synthesis at a time. WebSocket binary messages and HTTP
chunked bodies carry signed little-endian PCM16, mono, 24000 Hz. No remote bind,
voice registration, or user-supplied filesystem access.
"""
import asyncio
import concurrent.futures
import threading
import time
import json
import numpy as np
from aiohttp import web, WSMsgType

def pcm16(samples):
    return np.round(np.clip(samples,-1,1)*32767).astype("<i2").tobytes()

def request_text(body):
    if not isinstance(body,dict): raise ValueError("JSON object required")
    text=body.get("input")
    if not isinstance(text,str) or not text.strip() or len(text)>1024:
        raise ValueError("input must contain 1..1024 characters")
    if body.get("response_format","pcm")!="pcm": raise ValueError("only pcm supported")
    return text

class AudioServer:
    def __init__(self,engine):
        self.engine=engine
        self.lock=asyncio.Lock()
    async def stream(self,text,send):
        if self.lock.locked(): raise web.HTTPServiceUnavailable(text="speech engine busy")
        async with self.lock:
            loop=asyncio.get_running_loop()
            queue=asyncio.Queue(maxsize=2)
            stop=threading.Event()
            def publish(item):
                if stop.is_set(): raise ConnectionError("audio channel closed")
                future=asyncio.run_coroutine_threadsafe(queue.put(item),loop)
                try:
                    while not stop.is_set():
                        try: future.result(timeout=.2);return
                        except concurrent.futures.TimeoutError: pass
                    raise ConnectionError("audio channel closed")
                finally:
                    if not future.done(): future.cancel()
            def produce():
                try:
                    _,stats=self.engine.synthesize_stream(text,lambda pcm:publish(("pcm",pcm16(pcm))))
                    publish(("done",stats))
                except Exception as exc:
                    if not stop.is_set():
                        try: publish(("error",type(exc).__name__))
                        except ConnectionError: pass
            job=asyncio.create_task(asyncio.to_thread(produce))
            try:
                while True:
                    kind,value=await queue.get()
                    if kind=="pcm": await send(value)
                    elif kind=="done": return value
                    else: raise RuntimeError(value)
            finally:
                stop.set()
                # Drain the worker before releasing the engine lock, even
                # on disconnect. Never permit concurrent engine mutation.
                await asyncio.shield(job)
    async def health(self,request):
        return web.json_response({"status":"ready","busy":self.lock.locked(),
                                  "format":"pcm_s16le","rate":24000,"channels":1,
                                  "max_frames":self.engine.frames})
    async def speech(self,request):
        try: text=request_text(await request.json())
        except (ValueError,TypeError): raise web.HTTPBadRequest(text="invalid speech request")
        if self.lock.locked(): raise web.HTTPServiceUnavailable(text="speech engine busy")
        response=web.StreamResponse(headers={"Content-Type":"application/octet-stream",
            "X-Audio-Format":"pcm_s16le","X-Audio-Sample-Rate":"24000","X-Audio-Channels":"1",
            "X-Audio-Max-Frames":str(self.engine.frames)})
        await response.prepare(request)
        try:
            stats=await self.stream(text,response.write)
            await response.write_eof()
            print(f"roots_audio_http_complete=yes frames={stats['frames']} first_pcm_ms={stats['first_pcm_ms']:.3f} stop={stats['stop']}",flush=True)
        except Exception:
            # Do not present a partial body as a clean completed request.
            if request.transport is not None: request.transport.close()
        return response
    async def websocket(self,request):
        ws=web.WebSocketResponse(max_msg_size=16384,heartbeat=30)
        await ws.prepare(request)
        await ws.send_json({"type":"ready","format":"pcm_s16le","rate":24000,
                            "channels":1,"max_frames":self.engine.frames})
        async for msg in ws:
            if msg.type!=WSMsgType.TEXT: break
            try:
                body=json.loads(msg.data);text=request_text(body)
                if self.lock.locked():
                    await ws.send_json({"type":"error","error":"busy"});continue
                await ws.send_json({"type":"begin","format":"pcm_s16le","rate":24000,"channels":1})
                stats=await self.stream(text,ws.send_bytes)
                await ws.send_json({"type":"done",**stats})
            except (ValueError,TypeError):
                await ws.send_json({"type":"error","error":"invalid request"})
            except Exception as exc:
                if not ws.closed:
                    await ws.send_json({"type":"error","error":type(exc).__name__})
                break
        await ws.close()
        return ws

@web.middleware
async def local_only(request,handler):
    # Deny browser cross-origin and DNS-rebinding access to the private
    # local voice engine. No CORS, no arbitrary bind address.
    if request.headers.get("Origin") or request.host.split(":")[0] not in ("localhost","127.0.0.1"):
        raise web.HTTPForbidden()
    return await handler(request)

def serve(engine,port):
    server=AudioServer(engine)
    app=web.Application(middlewares=[local_only],client_max_size=16384)
    app.add_routes([web.get("/health",server.health),web.post("/v1/audio/speech",server.speech),
                    web.get("/v1/audio/stream",server.websocket)])
    print(f"roots_audio_server_ready=yes port={port} transport=http,websocket",flush=True)
    web.run_app(app,host="127.0.0.1",port=port,access_log=None)
