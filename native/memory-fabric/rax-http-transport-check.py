"""CPU-only transport regressions; no model or GPU required."""
import contextlib
import io
import os
import socket
import subprocess
import sys
import unittest
from pathlib import Path
from rax_http_backend import RaxDecoder, raw_rax_arguments, parse_prediction_budget
from types import SimpleNamespace

READY = (
    "rax_api_ready version=1 status=ready context_capacity=512 vocab=1000 "
    "pool_bytes=200 populated_bytes=100 ram_packed_bytes=400 source_read_bytes=400 "
    "trial_source_bytes=0 gpu_free_bytes=1000 floor_bytes=500 effective_cap_bytes=200 "
    "requests=0 pool_epochs=1 selected_slots=2 gpu_slots=1 exact_startup_logits=1000 "
    "workers=4 transfer_queues=2 packed_format=Q4_K"
)
RESULT = (
    "rax_api_result prompt_tokens=1 generated=2 prefill_ms=1 decode_ms=2 "
    "decoded_tokens=1 tokens_per_second=500 stopped=no tokens=10,11 content_hex=6f6b"
)


class RaxTransportCheck(unittest.TestCase):
    def decoder(self, source):
        return RaxDecoder(None, command=[sys.executable, "-u", "-c", source])

    def test_run_serve_runtime_settings(self):
        args=SimpleNamespace(context=8192,gpu_layers=30,threads=20,threads_batch=24,
            selection="gpu@auto+elastic+workers",elastic_kv=True,attention="mesh",
            operation_memo_mib=None,partial_memo_mib=32,tokens="auto")
        args.routed_prefill_width=32
        args.mesh_tma=True
        args.mesh_tma_mma="auto"
        args.segment_memo_mib=128
        args.kv_canonical=True
        args.async_operation_restore=False
        flags=raw_rax_arguments(args)
        self.assertEqual(flags,["--partial-memo-mib","32","--segment-memo-mib","128",
            "--attention","mesh","--routed-prefill-width","32","--mesh-tma-mma","auto",
            "--elastic-kv","--kv-canonical","--mesh-tma","--no-async-operation-restore"])
        args.operation_memo_mib=0
        self.assertEqual(raw_rax_arguments(args)[:2],["--operation-memo-mib","0"])
        self.assertEqual(parse_prediction_budget("auto",8192),0)
        self.assertEqual(parse_prediction_budget("512",8192),512)
        args.tokens="8193"
        with self.assertRaises(ValueError):raw_rax_arguments(args)

    def test_dense_elastic_mesh_telemetry_and_defaults(self):
        kv=(" kv_owner=rax_vmm kv_reserved_bytes=1000 kv_committed_bytes=100"
            " kv_prepared_cells=256 kv_growth_events=1 kv_buffers=2 kv_fallback_buffers=0")
        ready=("rax_api_ready version=1 status=ready model_route=dense "
               "context_capacity=512 vocab=1000 requests=0 exact_startup_logits=1000 "
               "gpu_layers=26 cpu_layers=14 gpu_weight_charge_bytes=12000 "
               "gpu_free_bytes=1000 floor_bytes=500 effective_cap_bytes=20000 dense_host_submissions=30 "
               "rax_admitted=yes elastic_pool=no rax_attention_policy=mesh"+kv)
        result=(RESULT+kv+" rax_attention_policy=mesh rax_attention_host_submissions=7"
                " rax_attention_fallback_nodes=1 rax_attention_submitted_pages=14"
                " rax_kv_mesh_nodes=7 rax_kv_mesh_segments=21")
        code=f"""
import sys
print({ready!r})
for line in sys.stdin:
    if line.strip()=="chat 2 78":
        print({result!r})
    else:
        break
"""
        args=SimpleNamespace(prompt_mode="chat",tokens="2",verbose=True)
        out=io.StringIO()
        with contextlib.redirect_stdout(out):
            decoder=RaxDecoder(args,command=[sys.executable,"-u","-c",code])
            try:
                self.assertEqual(decoder.status_data["kv_committed_bytes"],100)
                telemetry=decoder.complete({"prompt":"x"})["telemetry"]
                self.assertEqual(telemetry["rax_attention_policy"],"mesh")
                self.assertEqual(telemetry["rax_kv_mesh_nodes"],7)
                self.assertEqual(telemetry["kv_owner"],"rax_vmm")
            finally:decoder.close()
        self.assertIn("rax_kv_mesh_nodes=7",out.getvalue())
        self.assertNotIn("content_hex=",out.getvalue())
        self.assertNotIn("tokens=10,11",out.getvalue())

    def test_live_and_exit(self):
        code = f"""
import sys
print({READY!r})
for line in sys.stdin:
    if line.startswith("complete "):
        print({RESULT!r})
    elif line.strip() == "status":
        print("rax_api_pool_retiring=yes epoch=2 pool_bytes=200")
        sys.exit(23)
    else:
        sys.exit(0)
"""
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            decoder = self.decoder(code)
            try:
                self.assertEqual(decoder.capacity, 512)
                self.assertEqual(decoder.complete({"prompt": "x", "n_predict": 2})["content"], "ok")
                with self.assertRaisesRegex(RuntimeError, r"exit_code=23 exit_hex=0x00000017 last_record=rax_api_pool_retiring=yes"):
                    decoder.refresh()
            finally:
                decoder.close()
        self.assertIn("rax_api_pool_retiring=yes", out.getvalue())
        self.assertNotIn("content_hex=", out.getvalue())

    def test_dense_same_api(self):
        ready = ("rax_api_ready version=1 status=ready model_route=dense "
                 "context_capacity=512 vocab=1000 requests=0 exact_startup_logits=1000 "
                 "gpu_layers=26 cpu_layers=14 gpu_weight_charge_bytes=12000 "
                 "gpu_free_bytes=1000 floor_bytes=500 effective_cap_bytes=20000 dense_host_submissions=30 "
                 "rax_admitted=yes elastic_pool=no")
        status = ready.replace("rax_api_ready", "rax_api_status")
        code = f"""
import sys
print({ready!r})
for line in sys.stdin:
    if line.strip() == "status":
        print({status!r})
    elif line.startswith(("complete ", "chat ", "formatted ", "tokens ")):
        print({RESULT!r})
    else:
        break
"""
        decoder = self.decoder(code)
        try:
            self.assertEqual(decoder.refresh()["model_route"], "dense")
            self.assertEqual(decoder.status_data["backend"], "rax")
            self.assertEqual(decoder.status_data["gpu_layers"], 26)
            result = decoder.complete({"prompt": "x", "prompt_mode": "chat", "n_predict": 2})
            self.assertEqual(result["content"], "ok")
            self.assertNotIn("expert_slots", result["telemetry"])
        finally:
            decoder.close()

    def test_dense_replan_same_api(self):
        ready = ("rax_api_ready version=1 status=ready model_route=dense "
                 "context_capacity=512 vocab=1000 requests=0 exact_startup_logits=1000 "
                 "gpu_layers=26 cpu_layers=14 gpu_weight_charge_bytes=12000 "
                 "gpu_free_bytes=1000 floor_bytes=500 effective_cap_bytes=20000 dense_host_submissions=30 "
                 "rax_admitted=yes rax_profile=all elastic_pool=no placement_epoch=1 "
                 "gpu_effective_free_bytes=900 dense_runtime_reserve_bytes=100 gpu_output=yes")
        replanned = (ready.replace("rax_api_ready", "rax_api_replanned")
                     .replace("gpu_layers=26 cpu_layers=14", "gpu_layers=0 cpu_layers=40")
                     .replace("gpu_weight_charge_bytes=12000", "gpu_weight_charge_bytes=0")
                     .replace("dense_host_submissions=30", "dense_host_submissions=0")
                     .replace("rax_admitted=yes rax_profile=all", "rax_admitted=no rax_profile=stock")
                     .replace("placement_epoch=1", "placement_epoch=2")
                     .replace("gpu_output=yes", "gpu_output=no"))
        code = f"""
import sys
print({ready!r})
for line in sys.stdin:
    if line.startswith("complete "):
        print({replanned!r})
        print({RESULT!r}+" execution_route=stock_projection rax_profile=stock rax_host_submissions=0")
    else:
        break
"""
        decoder = self.decoder(code)
        try:
            result = decoder.complete({"prompt": "x", "n_predict": 2})
            self.assertEqual(result["telemetry"]["execution_route"], "stock_projection")
            self.assertEqual(decoder.status_data["gpu_layers"], 0)
            self.assertEqual(decoder.status_data["placement_epoch"], 2)
        finally:
            decoder.close()

    def test_prompt_modes(self):
        code = f"""
import sys
print({READY!r})
for line in sys.stdin:
    command = line.strip()
    if command in ("complete 2 78", "chat 2 78", "formatted 2 78", "tokens 2 5"):
        print({RESULT!r})
    elif command == "chat 2 79":
        print("rax_api_error code=chat_template_unsupported")
    elif command == "quit":
        break
    else:
        print("rax_api_error code=invalid_request")
"""
        decoder = self.decoder(code)
        try:
            for mode in ("raw", "chat", "formatted"):
                result = decoder.complete({"prompt": "x", "prompt_mode": mode, "n_predict": 2})
                self.assertEqual(result["telemetry"]["prompt_mode"], mode)
                self.assertEqual(result["content"], "ok")
            result = decoder.complete({"prompt": [5], "n_predict": 2})
            self.assertEqual(result["telemetry"]["prompt_mode"], "token_ids")
            with self.assertRaisesRegex(ValueError, "embedded chat template unavailable or render failed"):
                decoder.complete({"prompt": "y", "prompt_mode": "chat", "n_predict": 2})
            with self.assertRaises(ValueError):
                decoder.complete({"prompt": [5], "prompt_mode": "chat", "n_predict": 2})
            with self.assertRaises(ValueError):
                decoder.complete({"prompt": "x", "prompt_mode": "unknown", "n_predict": 2})
        finally:
            decoder.close()

    def test_request_residency_telemetry(self):
        cache = (" expert_slots=64 expert_gpu_slots=48 expert_mapped_slots=16"
                 " expert_upload_bytes=2230272 expert_evictions=1"
                 " expert_pool_bytes=4460544 expert_populated_bytes=2230272"
                 " backfill_ms=0.25 ready_group_lookups=8 ready_group_hits=6 ready_prefetch_bytes=2230272"
                 " expert_memo_slots=0 operation_memo_lookups=8 operation_memo_hits=0")
        code = f"""
import sys
print({READY!r})
for line in sys.stdin:
    if line.startswith("complete "):
        print({(RESULT + cache)!r})
    else:
        break
"""
        decoder = self.decoder(code)
        try:
            telemetry = decoder.complete({"prompt": "x", "n_predict": 2})["telemetry"]
            self.assertEqual(telemetry["expert_slots"], 64)
            self.assertEqual(telemetry["expert_gpu_hit_rate"], 0.75)
            self.assertEqual(telemetry["expert_evictions"], 1)
            self.assertEqual(telemetry["backfill_ms"], 0.25)
            self.assertEqual(telemetry["ready_group_hit_rate"], 0.75)
            self.assertEqual(telemetry["ready_prefetch_bytes"], 2230272)
        finally:
            decoder.close()

    def test_prompt_memo_telemetry(self):
        result = (RESULT.replace("prompt_tokens=1", "prompt_tokens=3") +
                  " prefill_tokens_reused=2 prefill_tokens_executed=1"
                  " prompt_memo_enabled=yes prompt_memo_bytes=1024"
                  " prompt_memo_restore_ms=0.5 prompt_memo_save_ms=0")
        code = f"""
import sys
print({READY!r})
for line in sys.stdin:
    if line.startswith("complete "):
        print({result!r})
    else:
        break
"""
        decoder = self.decoder(code)
        try:
            telemetry = decoder.complete({"prompt": "x", "n_predict": 2})["telemetry"]
            self.assertEqual(telemetry["prefill_tokens_reused"], 2)
            self.assertEqual(telemetry["prefill_tokens_executed"], 1)
            self.assertTrue(telemetry["prompt_memo_enabled"])
            self.assertEqual(telemetry["prompt_memo_bytes"], 1024)
        finally:
            decoder.close()

    def test_startup_exit(self):
        with self.assertRaisesRegex(RuntimeError, r"exit_code=7 exit_hex=0x00000007"):
            self.decoder("raise SystemExit(7)")

    def test_idle_exit(self):
        decoder = self.decoder(f"print({READY!r}); raise SystemExit(19)")
        try:
            decoder.proc.wait(timeout=5)
            self.assertIn("exit_code=19 exit_hex=0x00000013", str(decoder.exit_error()))
        finally:
            decoder.close()

    def test_occupied_endpoint_before_child(self):
        with socket.socket() as listener:
            if os.name == "nt":
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            port = listener.getsockname()[1]
            env = dict(os.environ, ROOTS_RESIDENT_API_KEY="test-key")
            p = subprocess.run([
                sys.executable, str(Path(__file__).with_name("serve-gemma-native.py")),
                "--backend", "rax", "--exe", "must-not-launch-native.exe",
                "--gguf", "unused.gguf", "--port", str(port),
            ], env=env, capture_output=True, text=True, timeout=10)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("bind", p.stderr)
            self.assertNotIn("FileNotFoundError", p.stderr)


if __name__ == "__main__":
    unittest.main()
