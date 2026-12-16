"""Quick end-to-end WebSocket PCM streaming benchmark; no audio-device dependency."""
import argparse
import asyncio
import json
import pathlib
import time
import wave
from aiohttp import ClientSession,ClientTimeout,WSMsgType

async def main(a):
    async with ClientSession(timeout=ClientTimeout(total=120)) as session:
        async with session.ws_connect(f"http://127.0.0.1:{a.port}/v1/audio/stream") as ws:
            ready=await ws.receive_json()
            if ready.get("type")!="ready" or ready.get("format")!="pcm_s16le" or ready.get("rate")!=24000 or ready.get("channels")!=1:
                raise RuntimeError("audio channel negotiation")
            for i in range(a.repeat):
                path=a.output if i==0 else a.output.with_name(a.output.stem+f"-{i+1}"+a.output.suffix)
                path.parent.mkdir(parents=True,exist_ok=True)
                first=None;chunks=0;size=0;done=None;begun=False
                player=None
                if a.play:
                    player=await asyncio.create_subprocess_exec("ffplay","-hide_banner","-loglevel","error",
                        "-nodisp","-autoexit","-f","s16le","-ar","24000","-ac","1","-i","pipe:0",
                        stdin=asyncio.subprocess.PIPE)
                start=time.perf_counter()
                try:
                    with wave.open(str(path),"wb") as wav:
                        wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(24000)
                        await ws.send_json({"input":a.text,"response_format":"pcm"})
                        async for msg in ws:
                            if msg.type==WSMsgType.BINARY:
                                if not begun or len(msg.data)%2: raise RuntimeError("invalid audio packet")
                                if first is None: first=(time.perf_counter()-start)*1000
                                wav.writeframesraw(msg.data);chunks+=1;size+=len(msg.data)
                                if player is not None:
                                    player.stdin.write(msg.data);await player.stdin.drain()
                            elif msg.type==WSMsgType.TEXT:
                                event=json.loads(msg.data)
                                if event.get("type")=="begin": begun=True
                                elif event.get("type")=="done": done=event;break
                                elif event.get("type")=="error": raise RuntimeError(event.get("error","server error"))
                            else: raise RuntimeError("audio channel closed")
                    elapsed=(time.perf_counter()-start)*1000
                finally:
                    if player is not None:
                        player.stdin.close()
                        try: await asyncio.wait_for(player.wait(),timeout=10)
                        except asyncio.TimeoutError:
                            player.kill();await player.wait()
                if done is None or first is None or size!=done["frames"]*1920*2:
                    raise RuntimeError("incomplete PCM channel")
                print(f"roots_audio_ws_complete=yes index={i+1} chunks={chunks} samples={size//2} first_pcm_ms={first:.3f} elapsed_ms={elapsed:.3f} server_first_pcm_ms={done['first_pcm_ms']:.3f} stop={done['stop']}",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port",type=int,default=8086)
    p.add_argument("--text",default="Welcome to the light.")
    p.add_argument("--repeat",type=int,default=3)
    p.add_argument("--play",action="store_true",help="play incoming PCM through ffplay (must be on PATH)")
    p.add_argument("--output",type=pathlib.Path,required=True)
    a=p.parse_args()
    if not 1<=a.repeat<=20: p.error("repeat must be 1..20")
    asyncio.run(main(a))
