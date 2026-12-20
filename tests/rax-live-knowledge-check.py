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
    p.add_argument("--full-rax", action="store_true",
                   help="Require the full eligible dense RAX profile, persistent operation memo, exact KV checkpoints and actual TMA replay")
    p.add_argument("--require-restored", action="store_true",
                   help="Full RAX: require restored native segment, canonical index and Arc records after restart")
    p.add_argument("--require-index", action="store_true",
                   help="Require actual CUDA VMM row metadata; unsupported layouts must fail explicitly")
    p.add_argument("--threads", type=int, default=20)
    p.add_argument("--threads-batch", type=int, default=24)
    a = p.parse_args()
    if a.require_restored and not a.full_rax:
        p.error("--require-restored requires --full-rax")
    a.gguf = a.model.resolve(strict=True)
    a.exe = a.host.resolve(strict=True)
    a.prompt_mode = "chat"
    a.verbose = True
    env = dict(os.environ, ROOTS_RAX_LIVE_KNOWLEDGE="1")
    if a.full_rax:
        # No measured stock route. Startup still runs numerical admission
        # oracles. Full scope also prevents stock batch-prefill bypass.
        env.update(ROOTS_RAX_FIXED_PROFILE="auto", ROOTS_RAX_DENSE_MEMO_POLICY="exact",
                   ROOTS_RAX_DENSE_MEMO_GROWTH="elastic", ROOTS_RAX_OPERATION_MEMO_MIB="256",
                   ROOTS_RAX_DENSE_MEMO_STORAGE="gpu", ROOTS_RAX_STOCK_MEMO="0",
                   ROOTS_RAX_SPARSE_CACHE_MIB="0", ROOTS_RAX_LIVE_CHECKPOINTS="1",
                   ROOTS_RAX_LIVE_FULL_MEMO="1", ROOTS_RAX_PROMPT_MEMO_MIB="256",
                   ROOTS_RAX_ATTENTION="mesh", ROOTS_RAX_MESH_TMA="1",
                   ROOTS_RAX_MESH_TMA_MMA="auto", ROOTS_RAX_MESH_RESIDENCY="1",
                   ROOTS_RAX_MESH_TRACE="1", ROOTS_RAX_KV_CANONICAL="1",
                   ROOTS_RAX_SEGMENT_MEMO_MIB=os.environ.get("ROOTS_RAX_SEGMENT_MEMO_MIB","512"))
        a.require_index=True
        if a.expect_route not in (None,"dense") or a.tokens<64:
            p.error("--full-rax currently qualifies dense models with at least 64 output tokens")
        a.expect_route="dense"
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
        if a.full_rax:
            status=decoder.status_data
            required=dict(rax_admitted="yes",rax_profile="all",dense_memo_enabled="yes",
                          dense_memo_persistent="yes",dense_memo_storage="gpu",
                          prompt_memo_enabled="yes",live_full_memo="yes",
                          rax_attention_policy="mesh",rax_kv_tma_requested="yes",kv_owner="rax_vmm",
                          canonical_index_enabled="yes",segment_memo_enabled="yes")
            mismatch={k:(status.get(k),v) for k,v in required.items() if status.get(k)!=v}
            if mismatch or status.get("cpu_layers")!=0 or not int(status.get("dense_memo_tensor_count",0)):
                raise RuntimeError("full RAX cache admission failed: "+str(mismatch))
            eligible=int(status["dense_memo_tensor_count"])
            if (eligible!=int(status.get("dense_used_matrices",0)) or
                (decoder.vocab>65536 and int(status.get("dense_memo_max_record_words",0))<=decoder.vocab)):
                raise RuntimeError("not all qualified matrices have memo partitions, including vocabulary output")
            def verify_full(row):
                q=row["telemetry"]
                executed=(q["prefill_tokens_executed"]+q["decoded_tokens"]+
                          q.get("knowledge_tokens",0)-q.get("knowledge_reused_tokens",0)+
                          q.get("knowledge_discarded_tokens",0)+q.get("knowledge_replayed_prompt_tokens",0))
                if (q.get("execution_route")!="rax_projection" or q.get("rax_profile")!="all" or
                    q.get("dense_memo_persistent")!="yes" or not q.get("rax_full_memo_scope") or
                    q.get("prefill_batch_tokens",0) or q.get("dense_memo_lookups",0)<executed*eligible-q.get("knowledge_batch_tokens",0)+q.get("knowledge_batches",0) or
                    q.get("rax_kv_tma_bulk_tiles_total",0)<=0 or
                    q.get("kv_index_ready_rows",0)<=0 or q.get("segment_memo_lookups",0)<=0 or
                    q.get("canonical_pages",0)<=0 or q.get("arc_observations",0)<=0):
                    raise RuntimeError("incomplete full RAX coverage: "+str(q))
            body=dict(prompt=("Write a long numbered observatory equipment report. "
                              "If verified equipment evidence is present, explicitly state the exact "
                              "equipment code and measurement in your first section. Otherwise describe "
                              "the pending measurement without inventing a code. Continue for many sections."),
                      prompt_mode="chat",n_predict=a.tokens,temperature=0)
            control=decoder.complete(body);verify_full(control)
            if a.require_restored and (not control["telemetry"].get("segment_memo_hits",0) or
                any(not int(control["telemetry"].get(k,0)) for k in
                    ("segment_memo_restored","canonical_restored","arc_restored"))):
                raise RuntimeError("restart did not restore and use native cache records: "+str(control["telemetry"]))
            def run_live(reconsider=False):
                def retrieve(publish):
                    url="http://127.0.0.1:%d/evidence"%server.server_port
                    with urlopen(url,timeout=5) as response:
                        content=response.read(16385).decode("utf-8")
                    publish("loopback:observatory/evidence",content)
                row=decoder.complete_live(body,a.reserve,retrieve,publish_after=24,reconsider=reconsider)
                verify_full(row)
                receipts=row["knowledge_receipts"]
                if (len(receipts)!=1 or receipts[0]["generated_before"]!=24 or
                    receipts[0]["sha256"]!=hashlib.sha256(payload).hexdigest()):
                    raise RuntimeError("deterministic publication boundary missed")
                return row
            cold=run_live();warm=run_live()
            if not warm["telemetry"].get("segment_memo_row_digest_hits",0):
                raise RuntimeError("native row digest generations were not reused")
            if not warm["telemetry"].get("segment_memo_hits",0):
                raise RuntimeError("recursive state cache did not replay any actual segment")
            if status.get("native_evidence_batch")=="yes" and not cold["telemetry"].get("knowledge_batch_tokens",0):
                raise RuntimeError("qualified native batch was not used for cold evidence")
            if (cold["tokens"][:24]!=control["tokens"][:24] or cold["tokens"]==control["tokens"] or
                warm["tokens"]!=cold["tokens"] or not warm["telemetry"].get("knowledge_reused_tokens",0) or
                not warm["telemetry"].get("dense_memo_hits",0)):
                raise RuntimeError("exact live attachment failed")
            revised=run_live(True);replayed=run_live(True)
            if (not revised["telemetry"].get("knowledge_reconsiderations") or
                revised["telemetry"].get("knowledge_discarded_tokens")!=24 or
                revised["tokens"]!=replayed["tokens"] or
                not replayed["telemetry"].get("knowledge_reused_tokens",0)):
                raise RuntimeError("buffered correction/replay failed")
            if "VIOLET-7319" not in revised["content"] or "482" not in revised["content"]:
                raise RuntimeError("corrected answer did not incorporate both verified facts: "+revised["content"])
            after=decoder.complete(body);verify_full(after)
            if after["tokens"]!=control["tokens"]:
                raise RuntimeError("corrected context escaped its request")
            batch_ok=status.get("native_evidence_batch")=="yes"
            print("rax_live_knowledge_full_rax="+("passed" if batch_ok else "partial")+" "+json.dumps({
                "model_route":route,"eligible_memo_tensors":eligible,
                "control":control["telemetry"],"cold":cold["telemetry"],"warm":warm["telemetry"],
                "revised":revised["telemetry"],"replayed":replayed["telemetry"],
                "exact_attachment":True,"correction":True,"verified_facts":True,"request_isolation":True,
                "native_batch_qualified":batch_ok}),flush=True)
            return 0 if batch_ok else 1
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
