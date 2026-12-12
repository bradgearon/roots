"""Exercise the sizing sweep's configuration and qualification gates."""
import argparse
import copy
import importlib.util
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from unittest.mock import patch
from urllib.error import HTTPError

spec=importlib.util.spec_from_file_location("tune",Path(__file__).with_name("vulkan-stream-tune.py"))
t=importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)

assert t.REQUEST_SIZE_CONFIGS==[(8192,32,256),(16384,16,256),(32768,8,256),(65536,4,256)]
assert t.parse_config("16384:4")== (16384,4,64)
for c in t.REQUEST_SIZE_CONFIGS:
    assert t.parse_config(":".join(map(str,c)))==c
for value in ("65537:4:256","65536:5:256","16384:16:128","8192:33:256","65536:4:257","foo","8192:8:64:1"):
    try:
        t.parse_config(value)
    except argparse.ArgumentTypeError:
        pass
    else:
        raise AssertionError(value)

def fixture(c,verify):
    k,d,m=c
    n=4*2**30
    record={"requests":n//(k*1024),"configured_depth":d,"chunk_bytes":k*1024,
            "effective_chunk_bytes":k*1024,"effective_depth":d,"peak_pending":d,
            "inflight_budget_bytes":m*2**20,"inflight_limit_bytes":d*k*1024,
            "peak_pending_bytes":d*k*1024}
    return {"outputs":[{"tokens":[1,2,3]}],"portable_vulkan_storage":{
        "candidate_bytes":n,"unbuffered_bytes":n,"completed_bytes":n,
        "verified_bytes":n if verify else 0,"fast_bytes":0 if verify else n,
        "activation_count":1,"read_ms":800,"stream":{"enabled":1,"physical_io_bytes":n},
        "staging":{"enabled":1,"staged_io_bytes":n,"direct_gpu_io_bytes":0,"capacity_bytes":m*2**20},
        "sector_allocation":{"planned":719},"tensors":719,"queue":{"records":[record]}}}

for c in t.REQUEST_SIZE_CONFIGS:
    for verify in (True,False):
        r=fixture(c,verify)
        mapped={"outputs":[{"tokens":[1,2,3]}]}
        assert t.qualify(r,mapped,c,verify)
        assert not t.qualify(r,mapped,c,not verify)
        for field,val in (("effective_chunk_bytes",4096),("effective_depth",1),
                          ("inflight_budget_bytes",64*2**20),("peak_pending_bytes",257*2**20),
                          ("inflight_limit_bytes",1)):
            wrong=copy.deepcopy(r)
            wrong["portable_vulkan_storage"]["queue"]["records"][0][field]=val
            assert not t.qualify(wrong,mapped,c,verify),field
        for field,val in (("staged_io_bytes",0),("direct_gpu_io_bytes",1),("capacity_bytes",257*2**20)):
            wrong=copy.deepcopy(r)
            wrong["portable_vulkan_storage"]["staging"][field]=val
            assert not t.qualify(wrong,mapped,c,verify),field
        streamed=copy.deepcopy(r)
        streamed["portable_vulkan_storage"]["staging"].update(streaming_copy=1,streamed_copy_bytes=4*2**30-64)
        assert t.qualify(streamed,mapped,c,verify,streaming=1)
        assert not t.qualify(streamed,mapped,c,verify)
        streamed["portable_vulkan_storage"]["staging"]["streamed_copy_bytes"]=0
        assert not t.qualify(streamed,mapped,c,verify,streaming=1)
        wrong=copy.deepcopy(r)
        wrong["portable_vulkan_storage"]["fallback_bytes"]=1
        assert not t.qualify(wrong,mapped,c,verify)
        assert not t.qualify(r,{"outputs":[{"tokens":[2,3]}]},c,verify)
# Exercise real localhost HTTP while forbidding any SSL context creation.
class LoopbackHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/health":
            self.send_error(503)
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')

    def do_POST(self):
        assert self.path == "/completion"
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass

with HTTPServer(("127.0.0.1", 0), LoopbackHandler) as server:
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_port
        with patch("ssl._create_default_https_context", side_effect=AssertionError("unexpected TLS setup")):
            assert t.hw.request(port, "health") == {"status": "ok"}
            assert t.hw.request(port, "completion", {"prompt": "test"}) == {"prompt": "test"}
            try:
                t.hw.request(port, "not-ready")
            except HTTPError as error:
                assert error.code == 503
                error.close()
            else:
                raise AssertionError("HTTP failure was not propagated")
    finally:
        server.shutdown()
        thread.join()

print("Fixed-budget request-size parsing, qualification and loopback HTTP checks passed.")
