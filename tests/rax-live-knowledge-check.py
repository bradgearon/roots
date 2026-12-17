#!/usr/bin/env python3
"""Real GGUF live knowledge qualification using an actual loopback service."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "native/memory-fabric"))
from rax_http_backend import RaxDecoder

EVIDENCE = ("The verified observatory equipment code is VIOLET-7319. "
            "The latest measurement is 482 millimeters, not the provisional estimate. "
            "Use these values when continuing the equipment report.")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--host", type=Path, required=True)
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--tokens", type=int, default=192)
    p.add_argument("--reserve", type=int, default=384)
    p.add_argument("--gpu-layers", type=int, default=30)
    p.add_argument("--selection", default="gpu@auto+elastic+workers")
    p.add_argument("--expect-route", choices=("dense","routed_resident","paged_routed"))
    p.add_argument("--require-index", action="store_true",
                   help="Require actual CUDA VMM row metadata; unsupported layouts must fail explicitly")
    p.add_argument("--threads", type=int, default=20)
    p.add_argument("--threads-batch", type=int, default=24)
    a = p.parse_args()
    a.gguf = a.model.resolve(strict=True)
    a.exe = a.host.resolve(strict=True)
    a.prompt_mode = "chat"
    a.verbose = True
    env = dict(os.environ, ROOTS_RAX_LIVE_KNOWLEDGE="1")
    if a.require_index:
        env["ROOTS_RAX_KV_VMM"]="1"
        env["ROOTS_RAX_KV_INDEX"]="1"
    payload = EVIDENCE.encode("utf-8")
    class EvidenceService(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/evidence":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(("127.0.0.1", 0), EvidenceService)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    decoder = None
    try:
        decoder = RaxDecoder(a, env=env, diagnostic_stream=sys.stderr)
        if decoder.status_data.get("live_knowledge") != "yes":
            raise RuntimeError("live knowledge native owner is not enabled")
        route=decoder.status_data.get("model_route")
        if a.expect_route and route!=a.expect_route:
            raise RuntimeError("expected route %s, actual %s"%(a.expect_route,route))
        prompt = ("Write a lengthy technical observatory equipment report, with many "
                  "numbered sections. Begin with provisional observations; you may receive "
                  "verified external evidence during the report. Incorporate new evidence "
                  "in subsequent sections, identifying corrections clearly.")
        body = dict(prompt=prompt, prompt_mode="chat", n_predict=a.tokens, temperature=0)
        control = decoder.complete(body)
        event = threading.Event()
        pieces = []
        sent = []
        def token(text):
            pieces.append(text)
            if len(pieces) >= 4:
                event.set()
        def retrieve(publish):
            if not event.wait(30):
                return
            url = "http://127.0.0.1:%d/evidence" % server.server_port
            with urlopen(url, timeout=5) as response:
                content = response.read(16385).decode("utf-8")
            sent.append(publish("loopback:observatory/evidence", content))
        result = decoder.complete_live(body, a.reserve, retrieve, on_token=token)
        receipts = result["knowledge_receipts"]
        if a.require_index and not (result["telemetry"].get("kv_index_groups",0)>0 and
                result["telemetry"].get("kv_index_ready_rows",0)>0 and
                result["telemetry"].get("kv_index_layers",0)>0):
            raise RuntimeError("actual physical KV index not admitted for this layout")
        if sent != [True] or len(receipts) != 1:
            raise RuntimeError("service evidence was not consumed")
        r = receipts[0]
        before = r["generated_before"]
        if not 0 < before < len(result["tokens"]) or before > len(control["tokens"]):
            raise RuntimeError("publication was not during active generation")
        if r["sha256"] != hashlib.sha256(payload).hexdigest():
            raise RuntimeError("published evidence digest mismatch")
        if control["tokens"][:before] != result["tokens"][:before]:
            raise RuntimeError("same-route prefix changed before evidence publication")
        if control["tokens"] == result["tokens"]:
            raise RuntimeError("evidence did not alter the generated continuation")
        # A fresh ordinary request must not inherit the injected context.
        after = decoder.complete(body)
        if after["tokens"] != control["tokens"] or "knowledge_receipts" in after:
            raise RuntimeError("knowledge escaped request scope or baseline changed")
        print("rax_live_knowledge_model=passed " + json.dumps({
            "model_route":route, "publication": r, "telemetry": result["telemetry"],
            "same_route_prefix": True, "continuation_changed": True,
            "request_isolation": True, "literal_marker_observed": "VIOLET-7319" in result["content"]}),
            flush=True)
        return 0
    finally:
        if decoder:
            decoder.close()
        server.shutdown()
        server.server_close()
        worker.join()

if __name__ == "__main__":
    sys.exit(main())
