"""Retained RAX native-model transport for the existing loopback API.

The native process alone owns model allocation, qualification, packed
RAM, routing and policy. HTTP never accepts paths or memory addresses.
"""
import codecs
import json
import math
import os
import queue
import subprocess
import threading
import time
from rax_host_build import prepare_rax_host, resolve_rax_host


def fields(line):
    return dict(x.split("=", 1) for x in line.split()[1:] if "=" in x)


KV_COUNTERS=("kv_reserved_bytes","kv_committed_bytes","kv_prepared_cells","kv_growth_events","kv_buffers","kv_fallback_buffers")
ATTENTION_COUNTERS=("rax_attention_host_submissions","rax_attention_fallback_nodes","rax_attention_submitted_pages",
                    "rax_kv_mesh_nodes","rax_kv_mesh_segments",
                    "rax_kv_tma_host_submissions","rax_kv_tma_fallback_nodes",
                    "rax_kv_tma_map_hits","rax_kv_tma_map_encodes","rax_kv_tma_mma_host_submissions",
                    "rax_kv_tma_trace_buffers","rax_kv_tma_bulk_tiles_total",
                    "rax_kv_tma_guarded_tiles_total","rax_kv_tma_mma_tiles_total",
                    "rax_kv_tma_masked_rows_total","rax_kv_tma_masked_bulk_tiles_total")

def add_raw_rax_options(parser):
    """Common run/serve options, forwarded verbatim to the native owner."""
    parser.add_argument("--routed-prefill-width",type=int,choices=range(1,33),metavar="1..32")
    parser.add_argument("--async-operation-restore",action="store_true",default=None)
    parser.add_argument("--no-async-operation-restore",dest="async_operation_restore",action="store_false")
    parser.add_argument("--mesh-tma-mma",choices=("off","on","auto"))
    for name in ("kv-index","kv-canonical","mesh-tma","mesh-trace"):
        parser.add_argument("--"+name,action="store_true")
    parser.add_argument("--mesh-residency",action="store_true",default=None)
    parser.add_argument("--no-mesh-residency",dest="mesh_residency",action="store_false")
    parser.add_argument("--segment-memo-mib",type=int)
    parser.add_argument("--prompt-memo-mib",type=int)
    parser.add_argument("--persist-dir")
    parser.add_argument("--persist-archive")
    parser.add_argument("--reuse-archive")
    parser.add_argument("--accept-cache-upgrade",action="store_true")

def raw_rax_arguments(args, *, skip_chat_probe=False):
    """The only configuration channel for the native run/serve options."""
    if not (128<=args.context<=131072 and 1<=args.gpu_layers<=2147483647 and
            1<=args.threads<=128 and 1<=args.threads_batch<=128 and args.selection):
        raise ValueError("resident model bounds")
    parse_prediction_budget(getattr(args,"tokens",None),args.context)
    output=[]
    for name in ("operation_memo_mib","partial_memo_mib","prompt_memo_mib","segment_memo_mib"):
        value=getattr(args,name,None)
        if value is not None:
            if not 0<=value<=(2**64-1)//(1<<20):raise ValueError("invalid "+name)
            output.extend(("--"+name.replace("_","-"),str(value)))
    for name in ("attention","routed_prefill_width","mesh_tma_mma","persist_dir","persist_archive","reuse_archive"):
        value=getattr(args,name,None)
        if value is not None:output.extend(("--"+name.replace("_","-"),str(value)))
    for name in ("elastic_kv","kv_index","kv_canonical","mesh_tma","mesh_trace","accept_cache_upgrade"):
        if getattr(args,name,False):output.append("--"+name.replace("_","-"))
    for name in ("async_operation_restore","mesh_residency"):
        value=getattr(args,name,None)
        if value is not None:output.append(("--" if value else "--no-")+name.replace("_","-"))
    if skip_chat_probe:output.append("--skip-chat-probe")
    return output

def parse_prediction_budget(value,capacity):
    if value is None or value=="auto" or value=="-1":return 0
    if not isinstance(value,(str,int)) or isinstance(value,bool):raise ValueError("prediction count")
    if isinstance(value,str) and (not value or not value.isascii() or not value.isdecimal()):raise ValueError("prediction count")
    count=int(value)
    if not -1<=count<=capacity:raise ValueError("prediction count")
    return max(0,count)

def kv_status(record,values):
    for key in KV_COUNTERS:
        if key in record:values[key]=int(record[key])
    if record.get("kv_owner")=="rax_vmm":
        if (not all(k in values for k in KV_COUNTERS) or any(values[k]<0 for k in KV_COUNTERS) or
                not values["kv_buffers"] or values["kv_fallback_buffers"] or
                not 0<values["kv_committed_bytes"]<=values["kv_reserved_bytes"]):
            raise ValueError("invalid physical KV ownership")

class RaxDecoder:
    def __init__(self, args, command=None, env=None, diagnostic_stream=None, startup_progress=None):
        # RCT supplies its own command; raw GGUF resolves a prebuilt
        # resident host. Native RAX operation JIT remains inside that host.
        self.diagnostic_stream = diagnostic_stream
        self.verbose=bool(getattr(args,"verbose",False))
        self.default_mode=getattr(args,"prompt_mode",None) or "raw"
        self.default_tokens=getattr(args,"tokens",None)
        def log(message):
            print(message, file=self.diagnostic_stream, flush=True)
            if startup_progress is not None and message.startswith("rax_startup_") and not getattr(self,"capacity",0):
                startup_progress(message)
        self.log = log
        def host():
            if diagnostic_stream is None:
                return prepare_rax_host(args.exe)
            path = resolve_rax_host(args.exe)
            log(f"roots_rax_host_executable={path}")
            return path
        cmd = command if command is not None else [
            str(host()), str(args.gguf.resolve()),
            str(args.gpu_layers), str(args.context), str(args.threads),
            str(args.threads_batch), args.selection,
        ]
        if command is None:
            cmd.extend(raw_rax_arguments(args,skip_chat_probe=getattr(args,"skip_chat_probe",False)))
        env = dict(os.environ if env is None else env)
        self.requested_elastic=command is None and bool(getattr(args,"elastic_kv",False))
        self.requested_attention=getattr(args,"attention",None) if command is None else None
        self.requested_memo=command is None and getattr(args,"operation_memo_mib",None) not in (None,0)
        self.persistent_requested = command is None and (bool(getattr(args,"persist_archive",None)) or
            (getattr(args,"persist_dir",None)!="0" and (os.name=="nt" or bool(getattr(args,"persist_dir",None)))))
        # Ctrl+C belongs to the parent. The child should retire its
        # CUDA leases and finish its write queue on the explicit quit.
        flags = (subprocess.CREATE_NEW_PROCESS_GROUP
                 if os.name == "nt" and self.persistent_requested else 0)
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=diagnostic_stream, text=True,
                                     encoding="utf-8", errors="replace", bufsize=1,
                                     creationflags=flags, env=env)
        self._write_lock = threading.Lock()
        self.lines = queue.Queue(maxsize=256)
        self.status_data = {}
        self.capacity = 0
        self.vocab = 0
        self.last_native_record = "startup"

        def reader():
            try:
                for line in self.proc.stdout:
                    if len(line) > 64 * 1024 * 1024:
                        raise ValueError("native response exceeds limit")
                    line = line.strip()
                    if not line:
                        continue
                    # Log phase records promptly, even when no HTTP call
                    # is awaiting a native reply. Never log result payloads.
                    if line.startswith(("rax_api_ready ", "rax_api_status ",
                                        "rax_api_result ", "rax_api_error ", "rax_api_replanned ", "rax_api_delta ")):
                        self.last_native_record = line.split(" ", 1)[0]
                        if self.verbose and not line.startswith("rax_api_delta "):
                            # Expose counters, not generated text, token IDs or encoded content.
                            self.log(" ".join(part for part in line.split() if
                                not part.startswith(("content_hex=","tokens=","prompt_hex="))))
                        self.lines.put(line)
                    else:
                        self.last_native_record = line.split(" ", 1)[0][:128]
                        self.log(line)
            except (OSError, ValueError) as exc:
                self.log("rax_native_reader_failed=" + type(exc).__name__)
            finally:
                self.lines.put(None)

        threading.Thread(target=reader, daemon=True).start()
        try:
            self._status(self._receive("rax_api_ready", 600))
            parse_prediction_budget(self.default_tokens,self.capacity)
            if self.requested_elastic and self.status_data.get("kv_owner")!="rax_vmm":
                raise RuntimeError("elastic KV unavailable; rebuild the native RAX host and inspect its diagnostics")
            if self.requested_attention and self.status_data.get("rax_attention_policy")!=self.requested_attention:
                raise RuntimeError("requested attention policy is not active; rebuild the native RAX host")
            if self.requested_memo and self.status_data.get("model_route")=="paged_routed":
                if not self.status_data.get("operation_memo_bytes") or self.status_data.get("operation_memo_qualified")!="yes":
                    raise RuntimeError("requested exact operation memo is not qualified")
        except BaseException:
            self.close()
            raise

    def _abort(self):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()

    def exit_error(self, *, stdout_closed=False):
        code = self.proc.poll()
        if code is None and stdout_closed:
            try:
                code = self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._abort()
                return RuntimeError(
                    f"native stdout closed before exit; terminated pid={self.proc.pid} "
                    f"last_record={self.last_native_record}")
        if code is None:
            return RuntimeError(f"native protocol unavailable pid={self.proc.pid} "
                                f"last_record={self.last_native_record}")
        return RuntimeError(
            f"native model exited pid={self.proc.pid} exit_code={code} "
            f"exit_hex=0x{code & 0xffffffff:08X} last_record={self.last_native_record}")

    def _receive(self, prefix, timeout, on_delta=None):
        end = time.monotonic() + timeout
        while True:
            try:
                line = self.lines.get(timeout=max(0, end-time.monotonic()))
            except queue.Empty:
                self._abort()
                raise RuntimeError("native model deadline exceeded") from None
            if line is None:
                raise self.exit_error(stdout_closed=True)
            if line.startswith(prefix + " "):
                return fields(line)
            if line.startswith("rax_api_delta "):
                if prefix != "rax_api_result" or on_delta is None:
                    self._abort()
                    raise RuntimeError("unexpected native token stream")
                try:
                    chunk = bytes.fromhex(fields(line)["content_hex"])
                    if not chunk:raise ValueError("empty delta")
                    on_delta(chunk)
                except BaseException:
                    self._abort()
                    raise
                # Deadline is for stalled generation, not response length.
                end = time.monotonic() + timeout
                continue
            if line.startswith("rax_api_replanned "):
                if prefix != "rax_api_result" or self.status_data.get("model_route") not in ("dense", "routed_resident"):
                    self._abort()
                    raise RuntimeError("unexpected native placement change")
                record = fields(line)
                try:
                    if int(record["placement_epoch"]) <= int(self.status_data.get("placement_epoch", 1)):
                        raise ValueError("nonmonotone placement epoch")
                except (KeyError, ValueError, OverflowError) as exc:
                    self._abort()
                    raise RuntimeError("invalid native placement change") from exc
                self._status(record)
                continue
            if line.startswith("rax_api_error "):
                code = fields(line).get("code")
                if code in ("vram_pressure", "policy_changed"):
                    raise RuntimeError("owner VRAM pressure policy")
                if code == "chat_template_unsupported":
                    raise ValueError("embedded chat template unavailable or render failed; check startup template diagnostics, or use formatted or token IDs")
                raise ValueError("native model rejected request")
            if line.startswith(("rax_api_ready ", "rax_api_status ", "rax_api_result ")):
                self._abort()
                raise RuntimeError("native protocol out of sequence")
            self._abort()
            raise RuntimeError("unexpected native protocol record")

    def _write_command(self, line):
        with self._write_lock:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()

    def _exchange(self, line, prefix, timeout=300, on_delta=None, on_sent=None):
        if self.proc.poll() is not None:
            raise self.exit_error()
        try:
            self._write_command(line)
            if on_sent is not None:
                on_sent()
        except OSError as exc:
            if self.proc.poll() is not None:
                raise self.exit_error() from exc
            self._abort()
            raise RuntimeError("native model pipe unavailable; child terminated") from exc
        return self._receive(prefix, timeout, on_delta)

    def _status(self, record):
        if record.get("model_route") in ("dense", "routed_resident"):
            return self._dense_status(record)
        if self.status_data.get("model_route") in ("dense", "routed_resident"):
            self._abort()
            raise RuntimeError("native model route changed")
        numeric = (
            "context_capacity", "vocab", "pool_bytes", "populated_bytes",
            "ram_packed_bytes", "source_read_bytes", "trial_source_bytes",
            "gpu_free_bytes", "floor_bytes", "effective_cap_bytes", "requests",
            "pool_epochs", "selected_slots", "gpu_slots", "exact_startup_logits",
            "workers", "transfer_queues",
        )
        try:
            values = {k: int(record[k]) for k in numeric}
            values["active_experts"] = int(record.get("active_experts", 8))
            values["expert_count"] = int(record.get("expert_count", 128))
            for k in ("gpu_evictions", "uploaded_weight_bytes", "rebalance_batches",
                      "ram_ready_bytes", "ready_group_entries", "ready_group_lookups",
                      "ready_group_hits", "ready_retired_experts", "ready_prefetch_bytes",
                      "prepared_projection_plans", "prompt_memo_bytes", "prompt_memo_cap_bytes",
                      "prompt_memo_hits", "prompt_memo_reused_tokens", "prompt_memo_entries", "prompt_memo_evictions", "ram_logical_bytes",
                      "rcp_compressed_experts", "pool_segments", "pool_resizes", "pool_retired_slots", "pool_preserved_slots",
                      "operation_memo_bytes", "operation_memo_slots_per_tensor", "operation_memo_target_slots", "operation_memo_lookups", "operation_memo_hits", "memo_slots",
                      "operation_memo_bypassed_nodes", "routed_prepared_reuses",
                      "partial_memo_bytes", "partial_memo_tensors", "partial_memo_calls",
                      "persistent_operation_records_restored", "persistent_operation_records_saved", "persistent_operation_records_dirty",
                      "persistent_operation_records_indexed", "persistent_operation_records_rejected", "persistent_operation_index_unreadable",
                      "persistent_operation_records_imported",
                      "persistent_kv_restored", "persistent_kv_saved", "persistent_profile_saved",
                      "persistent_archive_bytes", "persistent_archive_bound", "persistent_archive_flushes", "persistent_package_source_offset",
                      "persistent_operation_records_flushed", "persistent_kv_flushed", "persistent_profile_flushed", "persistent_kv_index_entries",
                      "predicted_promotions", "predicted_useful", "predicted_late",
                      "kv_reserved_bytes", "kv_committed_bytes", "kv_prepared_cells", "kv_growth_events", "kv_buffers", "kv_fallback_buffers"):
                if k in record:
                    values[k] = int(record[k])
            if (record.get("version") != "1" or
                record.get("status") not in ("ready", "pressure") or
                any(v < 0 for v in values.values()) or
                not values["exact_startup_logits"] or
                values["trial_source_bytes"] != 0 or
                values["source_read_bytes"] != values.get("ram_logical_bytes", values["ram_packed_bytes"]) or
                values["ram_packed_bytes"] > values.get("ram_logical_bytes", values["ram_packed_bytes"]) or
                values["populated_bytes"] > values["pool_bytes"] or
                values["pool_bytes"] > values.get("ram_logical_bytes", values["ram_packed_bytes"]) or
                values["gpu_slots"] > values["selected_slots"] or
                not 0 < values["vocab"] < 1000000 or
                not 0 < values["context_capacity"] <= 131072 or
                not 0 < values["active_experts"] <= min(values["expert_count"],65535) or
                not 0 < values["expert_count"] <= 2147483647 or
                record.get("packed_format") not in ("Q4_K", "Q5_K")):
                raise ValueError("inconsistent native residency status")
            kv_status(record,values)
            if self.capacity and (self.capacity != values["context_capacity"] or
                                  self.vocab != values["vocab"]):
                raise ValueError("native model identity changed")
        except (KeyError, ValueError, OverflowError) as exc:
            self._abort()
            raise RuntimeError("invalid native residency status") from exc
        self.capacity = values["context_capacity"]
        self.vocab = values["vocab"]
        self.status_data = dict(record, **values, backend="rax", total_slots=1)
        return self.status_data.copy()

    def _dense_status(self, record):
        try:
            keys = ("context_capacity", "vocab", "requests", "exact_startup_logits",
                    "gpu_layers", "cpu_layers", "gpu_weight_charge_bytes",
                    "gpu_free_bytes", "floor_bytes", "effective_cap_bytes", "dense_host_submissions")
            values = {k: int(record[k]) for k in keys}
            for k in ("gpu_free_before_bytes", "gpu_free_after_load_bytes", "estimated_kv_bytes", "loader_gpu_layers",
                      "dense_prepared_reuses", "dense_pair_claims", "dense_glu_groups", "dense_glu_stock_qualified", "dense_glu_stock_rejected", "dense_used_matrices", "routed_host_submissions",
                      "placement_epoch", "gpu_effective_free_bytes", "dense_runtime_reserve_bytes",
                      "dense_decode_threads", "dense_requested_threads", "worker_catalog_bytes", "worker_budget_bytes", "worker_resident_bytes",
                      "dxgi_local_budget_bytes", "dxgi_local_usage_bytes", "ram_available_bytes", "ram_commit_available_bytes",
                      "prompt_memo_cap_bytes", "prompt_memo_bytes", "prompt_memo_hits", "prompt_memo_reused_tokens",
                      "dense_prefill_width", "dense_memo_bytes", "dense_memo_used_bytes", "dense_memo_records_per_tensor", "dense_memo_tensor_count", "dense_memo_max_record_words",
                      "dense_memo_restored_records", "dense_memo_queued_records", "dense_memo_saved_records",
                      "dense_sparse_matrices", "dense_sparse_cache_bytes", "dense_hybrid_percent"):
                if k in record:
                    values[k] = int(record[k])
            kv_status(record,values)
            gpu = values["gpu_layers"]
            elastic = record.get("elastic_pool") == "yes"
            if elastic and (record.get("model_route") != "dense" or record.get("elastic_workers") != "yes" or
                    record.get("residency_mode") != "dense_dma_next_use" or values["cpu_layers"] != 0 or
                    not 0 < values.get("worker_budget_bytes", 0) <= values.get("worker_catalog_bytes", 0) or
                    not 0 <= values.get("worker_resident_bytes", -1) <= values["worker_budget_bytes"]):
                raise ValueError("invalid dense worker pool status")
            epoch = values.get("placement_epoch", 1)
            effective_free = values.get("gpu_effective_free_bytes", values["gpu_free_bytes"])
            reserve = values.get("dense_runtime_reserve_bytes", 0)
            ready = (values["gpu_weight_charge_bytes"] <= values["effective_cap_bytes"] and
                     (not gpu or effective_free >= values["floor_bytes"] + reserve))
            if (record.get("model_route") not in ("dense", "routed_resident") or
                record.get("version") != "1" or record.get("status") not in ("ready", "pressure") or
                any(v < 0 for v in values.values()) or
                not 0 < values["context_capacity"] <= 131072 or not 0 < values["vocab"] < 1000000 or
                not 0 < gpu + values["cpu_layers"] <= 256 or
                bool(gpu) != bool(values["gpu_weight_charge_bytes"]) or
                not epoch or effective_free > values["gpu_free_bytes"] or
                (not gpu and (record.get("gpu_output") != "no" or record.get("rax_admitted") != "no")) or
                not values["exact_startup_logits"] or
                record.get("rax_admitted") not in ("yes", "no") or
                record.get("elastic_pool") not in ("yes", "no") or
                (record["rax_admitted"] == "yes" and not values["dense_host_submissions"]) or
                (record["status"] == "ready") != ready):
                raise ValueError("invalid dense residency status")
            if record.get("model_route") == "routed_resident" and record.get("routed_kernel") not in ("stock", "qualified_resident"):
                raise ValueError("invalid fixed routed kernel status")
            if self.capacity:
                old = self.status_data
                old_epoch = old.get("placement_epoch", 1)
                if (old.get("model_route") != record.get("model_route") or
                    self.capacity != values["context_capacity"] or self.vocab != values["vocab"] or
                    gpu + values["cpu_layers"] != old["gpu_layers"] + old["cpu_layers"] or
                    epoch < old_epoch or gpu > old["gpu_layers"] or
                    (epoch == old_epoch and gpu != old["gpu_layers"]) or
                    (epoch > old_epoch and gpu >= old["gpu_layers"])):
                    raise ValueError("native dense model identity or placement epoch changed")
        except (KeyError, ValueError, OverflowError) as exc:
            self._abort()
            raise RuntimeError("invalid native dense residency status") from exc
        self.capacity = values["context_capacity"]
        self.vocab = values["vocab"]
        self.status_data = dict(record, **values, backend="rax", total_slots=1)
        return self.status_data.copy()

    def refresh(self):
        return self._status(self._exchange("status", "rax_api_status"))

    def complete_live(self, body, reserve_tokens, retrieve, on_token=None, request_id=None,
                      publish_after=0, reconsider=False):
        """Trusted local service bridge. retrieve(publish) may issue an
        authorized service request; publish(source, text) sends evidence to
        the active generation. Token callbacks are provisional, not final.
        No public HTTP endpoint or remote credentials are granted here.
        As with complete(), a caller must serialize completion/status calls."""
        import uuid
        if (self.status_data.get("live_knowledge") != "yes" or
                type(reserve_tokens) is not int or not 0 < reserve_tokens < self.capacity or
                not callable(retrieve)):
            raise ValueError("live knowledge unavailable or invalid reserve")
        if type(publish_after) is not int or not 0 <= publish_after < self.capacity:
            raise ValueError("knowledge publication boundary")
        if reconsider and (on_token is not None or body.get("stream") or
                          self.status_data.get("prompt_memo_enabled") != "yes"):
            raise ValueError("reconsideration requires buffered output and qualified checkpoints")
        request = request_id or uuid.uuid4().hex
        if not isinstance(request, str) or len(request) != 32 or any(c not in "0123456789abcdef" for c in request):
            raise ValueError("live knowledge request identity")
        active = threading.Event()
        active.set()
        lock = threading.Lock()
        sequence = 0
        def publish(source, content):
            nonlocal sequence
            if not isinstance(source, str) or not isinstance(content, str):
                raise ValueError("knowledge must be source-labelled text")
            a, b = source.encode("utf-8"), content.encode("utf-8")
            if not 0 < len(a) <= 512 or not 0 < len(b) <= 16384 or b"\0" in a or b"\0" in b:
                raise ValueError("knowledge extent")
            with lock:
                if not active.is_set():
                    return False
                sequence += 1
                self._write_command(f"knowledge {request} {sequence} {a.hex()} {b.hex()}")
                return True  # sent, not necessarily consumed
        def producer():
            try:
                retrieve(publish)
            except Exception as exc:
                self.log("rax_knowledge_provider_failed=" + type(exc).__name__)
        def started():
            threading.Thread(target=producer, daemon=True).start()
        try:
            return self.complete(body, on_token, _live=(request, reserve_tokens, started, publish_after, reconsider))
        finally:
            with lock:
                active.clear()

    def complete(self, body, on_token=None, _live=None):
        if not isinstance(body, dict):
            raise ValueError("JSON object required")
        if body.get("stream", False) and on_token is None:
            raise ValueError("streaming requires a token consumer")
        if body.get("temperature", 0) != 0:
            raise ValueError("RAX native API uses greedy sampling")
        for key in ("stop", "logprobs", "logit_bias"):
            if body.get(key):
                raise ValueError("unsupported option: " + key)
        if body.get("n", 1) != 1 or body.get("echo", False):
            raise ValueError("one completion without prompt echo is supported")
        count = body.get("n_predict", body.get("max_tokens", parse_prediction_budget(self.default_tokens,self.capacity)))
        if type(count) is not int or not -1 <= count <= self.capacity:
            raise ValueError("prediction count")
        count = max(0, count) # zero or -1 means remaining context
        prompt = body.get("prompt")
        # Token IDs remain raw; a messages array is inherently chat.
        default_mode="chat" if body.get("messages") is not None else "raw" if isinstance(prompt,list) else self.default_mode
        mode = body.get("prompt_mode", default_mode)
        if mode not in ("raw", "chat", "formatted"):
            raise ValueError("prompt_mode must be raw, chat or formatted")
        if body.get("messages") is not None:
            if prompt is not None or mode != "chat":raise ValueError("messages require chat mode and no prompt")
            if self.status_data.get("chat_history") != "yes":raise ValueError("native host does not support chat history; rebuild it")
            messages=body["messages"]
            if not isinstance(messages,list) or not messages or len(messages)%2!=1 or any(
                not isinstance(m,dict) or m.get("role")!=("assistant" if i%2 else "user") or
                not isinstance(m.get("content"),str) for i,m in enumerate(messages)):
                raise ValueError("messages must alternate user and assistant and end with user")
            raw=json.dumps(messages,ensure_ascii=False,separators=(",",":")).encode("utf-8")
            if len(raw)>65536:raise ValueError("chat history extent")
            command=f"history {count} "+raw.hex()
        elif isinstance(prompt, str):
            raw = prompt.encode("utf-8")
            if not raw or len(raw) > 65536 or b"\0" in raw:
                raise ValueError("prompt extent")
            op = "complete" if mode == "raw" else mode
            command = f"{op} {count} " + raw.hex()
        elif isinstance(prompt, list):
            if mode != "raw":
                raise ValueError("token IDs cannot also request prompt formatting")
            if (not prompt or len(prompt) >= self.capacity or len(prompt) + count > self.capacity or
                any(type(x) is not int or not 0 <= x < self.vocab for x in prompt)):
                raise ValueError("invalid token IDs or context extent")
            command = f"tokens {count} " + " ".join(map(str, prompt))
        else:
            raise ValueError("prompt must be text or token IDs")
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace") if on_token else None
        def consume(chunk):
            text = decoder.decode(chunk, final=False)
            if text:on_token(text)
        if on_token:command = "stream_" + command
        if _live:
            request, reserve, started, after, reconsider = _live
            if reconsider or after:
                op = "live_revise" if reconsider else "live_at"
                command = f"{op} {request} {reserve} {after} " + command
            else:
                command = f"live {request} {reserve} " + command
        else:
            started = None
        if _live:
            data = self._exchange(command, "rax_api_result", on_delta=consume if on_token else None, on_sent=started)
        else:
            data = self._exchange(command, "rax_api_result", on_delta=consume if on_token else None)
        if on_token:
            tail = decoder.decode(b"", final=True)
            if tail:on_token(tail)
        try:
            tokens = [] if data["tokens"] == "-" else [int(t) for t in data["tokens"].split(",")]
            content = "" if data["content_hex"] == "-" else bytes.fromhex(data["content_hex"]).decode("utf-8", "replace")
            evaluated, generated = int(data["prompt_tokens"]), int(data["generated"])
            decoded = int(data["decoded_tokens"])
            metrics = {k: float(data[k]) for k in ("prefill_ms", "decode_ms", "tokens_per_second")}
            cache_fields = ("expert_slots", "expert_gpu_slots", "expert_mapped_slots",
                            "expert_upload_bytes", "expert_evictions", "expert_pool_bytes",
                            "expert_populated_bytes")
            cache = {}
            if any(k in data for k in cache_fields):
                cache = {k: int(data[k]) for k in cache_fields}
                if any(k in data for k in ("expert_memo_slots", "operation_memo_lookups", "operation_memo_hits")):
                    cache.update({k: int(data[k]) for k in ("expert_memo_slots", "operation_memo_lookups", "operation_memo_hits")})
                    if (cache["operation_memo_hits"] > cache["operation_memo_lookups"] or
                        cache["expert_memo_slots"] != self.status_data.get("active_experts", 8) * cache["operation_memo_hits"]):
                        raise ValueError("invalid operation memo accounting")
                    cache["operation_memo_hit_rate"] = (cache["operation_memo_hits"] / cache["operation_memo_lookups"]
                                                        if cache["operation_memo_lookups"] else 0.0)
                for k in ("operation_memo_bypassed_nodes", "routed_prepared_reuses",
                          "partial_memo_bytes", "partial_memo_tensors", "partial_memo_calls",
                          "partial_unchanged_pairs", "partial_delta_pairs", "partial_eligible_pairs", "partial_reused_experts"):
                    if k in data:
                        cache[k] = int(data[k])
                if (any(v < 0 for v in cache.values()) or
                    cache["expert_slots"] != cache["expert_gpu_slots"] + cache["expert_mapped_slots"] + cache.get("expert_memo_slots", 0) or
                    cache["expert_populated_bytes"] > cache["expert_pool_bytes"]):
                    raise ValueError("invalid request expert accounting")
                executed = cache["expert_slots"] - cache.get("expert_memo_slots", 0)
                cache["expert_gpu_hit_rate"] = cache["expert_gpu_slots"] / executed if executed else 0.0
                cache["expert_executed_slots"] = executed
                metrics["backfill_ms"] = float(data["backfill_ms"])
            ready_fields = ("ready_group_lookups", "ready_group_hits", "ready_prefetch_bytes")
            if any(k in data for k in ready_fields):
                ready = {k: int(data[k]) for k in ready_fields}
                if (not cache or any(v < 0 for v in ready.values()) or
                    ready["ready_group_hits"] > ready["ready_group_lookups"] or
                    ready["ready_group_lookups"] * self.status_data.get("active_experts", 8) != cache["expert_slots"] or
                    ready["ready_prefetch_bytes"] > cache["expert_upload_bytes"]):
                    raise ValueError("invalid ready group accounting")
                ready["ready_group_hit_rate"] = (ready["ready_group_hits"] / ready["ready_group_lookups"]
                                                if ready["ready_group_lookups"] else 0.0)
                cache.update(ready)
            if "rcp_promotion_source_bytes" in data or "rcp_materialized_slots" in data:
                rcp = {k: int(data[k]) for k in ("rcp_promotion_source_bytes", "rcp_materialized_slots")}
                if any(v < 0 for v in rcp.values()):
                    raise ValueError("invalid RCP accounting")
                cache.update(rcp)
            memo_fields = ("prefill_tokens_reused", "prefill_tokens_executed", "prompt_memo_bytes")
            if any(k in data for k in memo_fields):
                memo = {k: int(data[k]) for k in memo_fields}
                if (any(v < 0 for v in memo.values()) or
                    memo["prefill_tokens_reused"] + memo["prefill_tokens_executed"] != evaluated or
                    memo["prefill_tokens_executed"] < 1 or
                    ("prompt_memo_cap_bytes" in self.status_data and
                     memo["prompt_memo_bytes"] > self.status_data["prompt_memo_cap_bytes"]) or
                    data.get("prompt_memo_enabled") not in ("yes", "no")):
                    raise ValueError("invalid prompt memo accounting")
                cache.update(memo)
                if "prefill_batches" in data:
                    batched, batches = int(data["prefill_batch_tokens"]), int(data["prefill_batches"])
                    if not 0 < batches <= batched <= memo["prefill_tokens_executed"] - 1:
                        raise ValueError("invalid prefill batch accounting")
                    cache.update(prefill_batch_tokens=batched, prefill_batches=batches)
                live_reused=int(data.get("live_chat_reused",0))
                if not 0<=live_reused<=memo["prefill_tokens_reused"]:
                    raise ValueError("invalid live chat KV accounting")
                cache["live_chat_reused"]=live_reused
                cache["prompt_memo_enabled"] = data["prompt_memo_enabled"] == "yes"
                metrics["prompt_memo_restore_ms"] = float(data["prompt_memo_restore_ms"])
                metrics["prompt_memo_save_ms"] = float(data["prompt_memo_save_ms"])
            if data.get("kv_owner")=="rax_vmm":
                kv={k:int(data[k]) for k in ("kv_reserved_bytes","kv_committed_bytes","kv_prepared_cells","kv_growth_events","kv_buffers","kv_fallback_buffers")}
                if (any(v<0 for v in kv.values()) or not kv["kv_buffers"] or kv["kv_fallback_buffers"] or
                    not 0<kv["kv_committed_bytes"]<=kv["kv_reserved_bytes"]):
                    raise ValueError("invalid physical KV telemetry")
                cache.update(kv,kv_owner="rax_vmm")
            if "canonical_pages" in data:
                canonical={k:int(data[k]) for k in ("canonical_pages","canonical_rows","canonical_rejected",
                    "canonical_index_hits","canonical_restored","arc_observations","arc_restored")}
                if any(v<0 for v in canonical.values()) or canonical["arc_observations"]>canonical["canonical_pages"]:
                    raise ValueError("invalid canonical index activity accounting")
                cache.update(canonical)
                metrics["arc_priority"]=float(data["arc_priority"])
                metrics["canonical_index_ms"]=float(data["canonical_index_ms"])
            if "segment_memo_lookups" in data:
                seg={k:int(data[k]) for k in ("segment_memo_lookups","segment_memo_hits","segment_memo_stores",
                    "segment_memo_hashed_rows","segment_memo_row_digest_hits","segment_memo_restored","segment_memo_queued")}
                if any(v<0 for v in seg.values()) or seg["segment_memo_hits"]+seg["segment_memo_stores"]>seg["segment_memo_lookups"]:
                    raise ValueError("invalid segment memo accounting")
                cache.update(seg)
                metrics["segment_memo_checkpoint_ms"]=float(data["segment_memo_checkpoint_ms"])
            if "kv_index_groups" in data:
                index = {k:int(data[k]) for k in ("kv_index_groups", "kv_index_layers",
                    "kv_index_ready_rows", "kv_index_retired_rows", "kv_index_invalidated_rows")}
                if any(v < 0 for v in index.values()) or index["kv_index_ready_rows"] > index["kv_index_retired_rows"]:
                    raise ValueError("invalid native KV index accounting")
                cache.update(index)
            if "rax_attention_policy" in data:
                policy=data["rax_attention_policy"]
                if policy not in ("stock","recursive","mesh") or (
                        "rax_attention_policy" in self.status_data and policy!=self.status_data["rax_attention_policy"]):
                    raise ValueError("invalid native attention policy")
                counters={k:int(data[k]) for k in ATTENTION_COUNTERS if k in data}
                if (any(v<0 for v in counters.values()) or
                        counters.get("rax_kv_mesh_nodes",0)>counters.get("rax_attention_host_submissions",0) or
                        counters.get("rax_kv_tma_host_submissions",0)>counters.get("rax_kv_mesh_nodes",0) or
                        counters.get("rax_kv_tma_mma_host_submissions",0)>counters.get("rax_kv_tma_host_submissions",0) or
                        counters.get("rax_kv_tma_masked_bulk_tiles_total",0)>counters.get("rax_kv_tma_bulk_tiles_total",0) or
                        counters.get("rax_kv_tma_mma_tiles_total",0)>counters.get("rax_kv_tma_bulk_tiles_total",0) or
                        (policy!="mesh" and (counters.get("rax_kv_mesh_nodes",0) or counters.get("rax_kv_mesh_segments",0)))):
                    raise ValueError("invalid native attention accounting")
                cache.update(counters,rax_attention_policy=policy)
            # The transport can be RAX even when stock owns every projection.
            if self.status_data.get("model_route") in ("dense", "routed_resident"):
                admitted = self.status_data.get("rax_admitted") == "yes"
                route = "rax_projection" if admitted else "stock_projection"
                profile = self.status_data.get("rax_profile", "all" if admitted else "stock")
                if "execution_route" in data:
                    submissions = int(data["rax_host_submissions"])
                    if (data["execution_route"] != route or data["rax_profile"] != profile or
                        submissions < 0 or (not admitted and submissions)):
                        raise ValueError("invalid fixed projection execution telemetry")
                    cache["rax_host_submissions"] = submissions
                cache.update(execution_route=route, rax_profile=profile, rax_admitted=admitted)
                if "rax_full_memo_scope" in data:
                    if data["rax_full_memo_scope"]!="yes" or not admitted or profile!="all":
                        raise ValueError("invalid full RAX memo scope")
                    cache["rax_full_memo_scope"]=True
                worker_fields = ("worker_dma_bytes", "worker_prefetch_bytes", "worker_evictions", "worker_resident_bytes", "worker_budget_bytes")
                if any(k in data for k in worker_fields):
                    worker = {k: int(data[k]) for k in worker_fields}
                    if (any(v < 0 for v in worker.values()) or worker["worker_resident_bytes"] > worker["worker_budget_bytes"] or
                            self.status_data.get("elastic_pool") != "yes"):
                        raise ValueError("invalid dense worker completion")
                    cache.update(worker)
                    for k in ("worker_direct_gpu_sources", "worker_direct_mapped_sources"):
                        if k in data:
                            cache[k] = int(data[k])
                    if "worker_dma_wait_ms" in data:
                        metrics["worker_dma_wait_ms"] = float(data["worker_dma_wait_ms"])
                if "dense_memo_persistent" in data:
                    if data["dense_memo_persistent"] not in ("yes","no"):
                        raise ValueError("invalid dense persistence state")
                    cache["dense_memo_persistent"]=data["dense_memo_persistent"]
                for group in (("dense_memo_lookups", "dense_memo_hits", "dense_memo_bytes", "dense_memo_used_bytes"),
                              ("dense_memo_restored_records", "dense_memo_queued_records", "dense_memo_saved_records"),
                              ("hybrid_calls", "hybrid_cpu_rows"),
                              ("sparse_cache_bytes", "sparse_changed_blocks", "sparse_reused_blocks", "sparse_exceptional_blocks",
                               "sparse_delta_words", "sparse_reused_words", "sparse_recomputed_words"),
                              ("delta_pairs", "delta_coordinates", "delta_changed", "delta_blocks", "delta_changed_blocks", "delta_exact_pairs", "delta_sparse_pairs")):
                    if any(k in data for k in group):
                        values = {k: int(data[k]) for k in group}
                        if any(v < 0 for v in values.values()):
                            raise ValueError("invalid dense projection counters")
                        cache.update(values)
                if cache.get("dense_memo_hits", 0) > cache.get("dense_memo_lookups", 0) or cache.get("dense_memo_used_bytes", 0) > cache.get("dense_memo_bytes", 0):
                    raise ValueError("invalid dense memo accounting")
                if cache.get("delta_changed", 0) > cache.get("delta_coordinates", 0) or cache.get("delta_changed_blocks", 0) > cache.get("delta_blocks", 0):
                    raise ValueError("invalid activation delta accounting")
                if "delta_relative_l2" in data:
                    metrics["delta_relative_l2"] = float(data["delta_relative_l2"])
            knowledge_tokens = 0
            receipts = []
            reserve = _live[1] if _live else 0
            if _live:
                info = {k: int(data[k]) for k in ("knowledge_reserved", "knowledge_tokens",
                    "knowledge_events", "knowledge_rejected", "knowledge_pending")}
                knowledge_tokens = info["knowledge_tokens"]
                if (info["knowledge_reserved"] != reserve or
                        any(v < 0 for v in info.values()) or knowledge_tokens > reserve or
                        info["knowledge_events"] > knowledge_tokens):
                    raise ValueError("invalid live knowledge accounting")
                if data["knowledge_request"] != _live[0]:
                    raise ValueError("knowledge request identity mismatch")
                extra = {k:int(data.get(k,0)) for k in ("knowledge_reused_tokens","knowledge_checkpoint_saves",
                    "knowledge_discarded_tokens","knowledge_replayed_prompt_tokens","knowledge_reconsiderations")}
                revised = extra["knowledge_reconsiderations"]
                if (any(v<0 for v in extra.values()) or extra["knowledge_reused_tokens"]>knowledge_tokens or
                    revised>1 or (revised and not _live[4]) or (not revised and
                    (extra["knowledge_discarded_tokens"] or extra["knowledge_replayed_prompt_tokens"]))):
                    raise ValueError("invalid knowledge checkpoint accounting")
                batched=int(data.get("knowledge_batch_tokens",0));batches=int(data.get("knowledge_batches",0))
                if not 0<=batches<=batched<=knowledge_tokens-extra["knowledge_reused_tokens"]:
                    raise ValueError("invalid evidence batch accounting")
                cache.update(extra,knowledge_batch_tokens=batched,knowledge_batches=batches,
                             native_evidence_batch=data.get("native_evidence_batch")=="yes")
                metrics["knowledge_checkpoint_ms"]=float(data.get("knowledge_checkpoint_ms",0))
                raw_receipts = data["knowledge_receipts"]
                previous = 0
                inserted = 0
                last_generated = 0
                for entry in ([] if raw_receipts == "-" else raw_receipts.split(",")):
                    seq, pos, size, before, digest = entry.split(":")
                    seq, pos, size, before = map(int, (seq, pos, size, before))
                    expected_position=evaluated+inserted+(0 if revised else before)
                    boundary=extra["knowledge_discarded_tokens"] if revised else generated
                    if (seq <= previous or size <= 0 or not last_generated <= before <= boundary or
                            pos != expected_position or
                            len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)):
                        raise ValueError("invalid knowledge publication receipt")
                    receipts.append(dict(sequence=seq, position=pos, tokens=size,
                                         generated_before=before, sha256=digest, epoch=len(receipts)+1))
                    previous, last_generated = seq, before
                    inserted += size
                if (inserted != knowledge_tokens or len(receipts) != info["knowledge_events"] or
                    (revised and (len(receipts)!=1 or receipts[0]["generated_before"]!=extra["knowledge_discarded_tokens"]))):
                    raise ValueError("knowledge publication totals mismatch")
                cache.update(info)
                metrics["knowledge_feed_ms"] = float(data["knowledge_feed_ms"])
            budget = count or self.capacity-evaluated-reserve
            if (generated != len(tokens) or generated > budget or not 0 <= decoded <= generated or
                not 0 < evaluated < self.capacity or evaluated + generated + knowledge_tokens > self.capacity or
                (count and evaluated + count + reserve > self.capacity) or
                any(t < 0 or t >= self.vocab for t in tokens) or
                data.get("stopped") not in ("yes", "no") or
                any(not math.isfinite(v) or v < 0 for v in metrics.values())):
                raise ValueError("inconsistent native completion")
        except (KeyError, ValueError, OverflowError) as exc:
            self._abort()
            raise RuntimeError("invalid native completion") from exc
        result = {"content": content, "tokens": tokens, "tokens_predicted": generated,
                  "tokens_evaluated": evaluated, "stop": data["stopped"] == "yes",
                  "telemetry": dict(metrics, **cache, decoded_tokens=decoded, backend="rax",
                                    prompt_mode=mode if isinstance(prompt, str) or body.get("messages") is not None else "token_ids")}
        if _live:
            result.update(knowledge_request=_live[0], knowledge_receipts=receipts)
        return result

    def close(self):
        if self.proc.poll() is None:
            try:
                self._write_command("quit")
                self.proc.wait(timeout=300 if self.persistent_requested else 5)
            except KeyboardInterrupt:
                # First Ctrl+C requests a graceful quit. A second Ctrl+C
                # cancels the wait, without emitting a Python traceback.
                self._abort()
            except (OSError, subprocess.TimeoutExpired):
                self._abort()
        # Windows can report EINVAL/BrokenPipe while closing a pipe
        # whose child has already exited. Do not mask the real error.
        for stream in (self.proc.stdin, self.proc.stdout):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

class RctDecoder(RaxDecoder):
    """Same retained transport, but the immutable native owner is an RCT package.
    Do not invent MoE expert-slot accounting for a dense model.
    """
    def __init__(self,args):
        import argparse
        import importlib.util
        from pathlib import Path
        root=Path(__file__).resolve().parents[2]
        spec=importlib.util.spec_from_file_location("roots_rct_model_planner",root/"scripts/roots-model.py")
        planner=importlib.util.module_from_spec(spec);spec.loader.exec_module(planner)
        request=argparse.Namespace(plan=args.plan,host=args.exe,selection=args.selection,
            map=args.map,rax=args.rax,verify_source=False,full_audit=False,gpu_layers=None,
            context=args.context,tokens=128,threads=args.threads,threads_batch=args.threads_batch,
            interactive=False,benchmark=None,prompt_mode="raw",prompt=None)
        cmd,env=planner.rct_launch(request,serve=True)
        super().__init__(args,command=cmd,env=env)

    def _status(self,record):
        try:
            keys=("context_capacity","vocab","archive_matrices","requests","logical_weight_bytes",
                  "worker_catalog_bytes","worker_resident_bytes","worker_budget_bytes")
            values={key:int(record[key]) for key in keys}
            if (record.get("version")!="1" or record.get("backend")!="rct" or record.get("status")!="ready" or
                any(v<0 for v in values.values()) or not 512<=values["context_capacity"]<=8192 or
                not 0<values["vocab"]<1000000 or not 1<=values["archive_matrices"]<=217 or
                values["logical_weight_bytes"]<=0 or
                values["worker_resident_bytes"]>min(values["worker_catalog_bytes"],values["worker_budget_bytes"]) or
                record.get("workers_auto") not in ("yes","no") or record.get("rax_admitted") not in ("yes","no") or
                record.get("remote_mesh")!="no" or record.get("storage") not in ("mapped","prefetch","rootsmap")):
                raise ValueError("invalid RCT status")
            if record["workers_auto"]=="yes" and (not values["worker_catalog_bytes"] or not values["worker_budget_bytes"] or record["storage"]!="rootsmap"):
                raise ValueError("missing RCT worker ownership")
            if self.capacity and (self.capacity!=values["context_capacity"] or self.vocab!=values["vocab"]):
                raise ValueError("RCT model identity changed")
        except (KeyError,ValueError,OverflowError) as exc:
            self._abort()
            raise RuntimeError("invalid native RCT residency status") from exc
        self.capacity=values["context_capacity"];self.vocab=values["vocab"]
        self.status_data=dict(record,**values,total_slots=1)
        return self.status_data.copy()

    def complete(self,body):
        if not isinstance(body,dict) or not isinstance(body.get("prompt"),str):
            raise ValueError("RCT service requires a text prompt")
        body=dict(body)
        count=body.get("n_predict",body.get("max_tokens",32))
        if type(count) is not int or not 1<=count<=min(1024,self.capacity):
            raise ValueError("RCT prediction count")
        body["n_predict"]=count
        result=super().complete(body)
        result["telemetry"]["backend"]="rct"
        return result
