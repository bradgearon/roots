"""Local transport contract using a deterministic synthetic PCM producer."""
import asyncio
import numpy as np
from aiohttp import web, WSMsgType
from aiohttp.test_utils import TestClient,TestServer
from roots_audio_server import AudioServer,local_only,pcm16

class Fixture:
    frames=8
    def synthesize_stream(self,text,sink):
        pcm=np.linspace(-.5,.5,3840,dtype=np.float32)
        sink(pcm[:1920]);sink(pcm[1920:])
        return pcm,{"frames":2,"first_pcm_ms":1.0,"stop":"eos","chunks":2}

async def main():
    engine=AudioServer(Fixture())
    app=web.Application(middlewares=[local_only],client_max_size=16384)
    app.add_routes([web.get("/health",engine.health),web.post("/v1/audio/speech",engine.speech),
                    web.get("/v1/audio/stream",engine.websocket)])
    expected=pcm16(np.linspace(-.5,.5,3840,dtype=np.float32))
    async with TestClient(TestServer(app)) as client:
        response=await client.get("/health");assert response.status==200
        response=await client.post("/v1/audio/speech",json={"input":"test"})
        assert response.status==200 and await response.read()==expected
        async with client.ws_connect("/v1/audio/stream") as ws:
            assert (await ws.receive_json())["type"]=="ready"
            for _ in range(2):
                await ws.send_json({"input":"test"})
                assert (await ws.receive_json())["type"]=="begin"
                chunks=[]
                for _ in range(2):
                    m=await ws.receive();assert m.type==WSMsgType.BINARY;chunks.append(m.data)
                assert b"".join(chunks)==expected
                assert (await ws.receive_json())["type"]=="done"
        response=await client.get("/health",headers={"Origin":"https://example.invalid"})
        assert response.status==403
        response=await client.post("/v1/audio/speech",json={"input":""})
        assert response.status==400
    print("roots_audio_channel_contract=yes http=yes websocket=yes persistent=yes origin_rejected=yes")

if __name__=="__main__": asyncio.run(main())
