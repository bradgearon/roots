#!/usr/bin/env python3
"""Devstral: striped native startup, pinned-host FFN inference and one C++ completion.
Original GGUF required for metadata and host tensors. No model readback.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import struct
import sys
import tempfile
import threading
import time
import urllib.request

def layer_regex(count):
    """Compact ECMAScript-compatible decimal range [0,count), no huge list."""
    if count <= 0:
        raise ValueError("positive layer count required")
    top = str(count - 1)
    parts = ["0"]
    def digit_range(lo, hi):
        return str(lo) if lo == hi else "[" + str(lo) + "-" + str(hi) + "]"
    def suffix(n):
        return "[0-9]" + ("{" + str(n) + "}" if n > 1 else "") if n else ""
    for length in range(1, len(top)):
        parts.append("[1-9]" + suffix(length - 1))
    if count > 1:
        for i, char in enumerate(top):
            low = 1 if i == 0 else 0
            high = int(char) - 1
            if high >= low:
                parts.append(top[:i] + digit_range(low, high) + suffix(len(top) - i - 1))
        parts.append(top)
    return "(" + "|".join(parts) + ")"

def read_chat_request(path, from_log=False, index=0):
    """Read one saved request locally; never send log contents other than its request JSON."""
    raw=path.read_text(encoding="utf-8-sig")
    if from_log:
        marker="Full request payload JSON:"
        starts=list(re.finditer(r"(?m)^"+re.escape(marker)+r"[ \t]*\r?$",raw))
        if not 0<=index<len(starts):
            raise ValueError(f"request index {index} outside 0..{len(starts)-1}")
        body,_=json.JSONDecoder().raw_decode(raw[starts[index].end():].lstrip())
    else:
        body=json.loads(raw)
    if not isinstance(body,dict) or not isinstance(body.get("messages"),list) or not body["messages"]:
        raise ValueError("expected a chat completion request with messages")
    if body.get("stream"):
        raise ValueError("chat replay currently measures original non-streaming requests only")
    return body

def qualified_profile_args(profile_id):
    path=Path(__file__).resolve().parents[1]/"native"/"llama-vulkan-bar"/"profiles"/(profile_id+".json")
    profile=json.loads(path.read_text(encoding="utf-8"))
    if profile["schema"]!=1 or profile["id"]!=profile_id:
        raise ValueError("unsupported Roots llama profile")
    s,l=profile["storage"],profile["llama"]
    args=["--placement","native","--striped-cpu","--shared-storage",
          "--storage-depth",str(s["depth"]),"--storage-chunk-kib",str(s["chunk_kib"]),
          "--storage-inflight-mib",str(s["inflight_mib"]),"--host-copy-workers",str(s["host_copy_workers"]),
          "--gpu-reserved-slots",str(s["gpu_reserved_slots"]),"--reserve-rank-lookahead",str(s["reserve_rank_lookahead"]),
          "--striped-schedule",s["schedule"],"--load-order",s["load_order"],
          "--gpu-layers",str(l["gpu_layers"]),"--device",l["device"],"--context",str(l["context"]),
          "--batch",str(l["batch"]),"--ubatch",str(l["ubatch"]),
          "--threads",str(l["threads"]),"--threads-batch",str(l["threads_batch"])]
    for key,flag in (("prepare_ingress","--startup-prewarm"),("plan_cache","--startup-plan-cache"),
                     ("ingress_logits","--startup-ingress-logits")):
        if profile["startup"][key]:args.append(flag)
    return args+profile["benchmark"]["args"]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile",choices=("devstral-24b-q6k-5080",),help="Qualified baseline; explicit later flags can override it")
    p.add_argument("--engine",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--map",type=Path,help="Striped map (required unless --normal-engine)")
    p.add_argument("--placement",choices=("stream","native"),default="stream",
                   help="native: keep ordinary CPU/GPU layers resident; no FFN weight streaming")
    p.add_argument("--normal-engine",action="store_true",help="Native placement with ordinary loader, for A/B control")
    p.add_argument("--gpu-layers",default="auto",help="Native placement: auto, all, or exact layer count")
    p.add_argument("--device",default="Vulkan0")
    p.add_argument("--striped-cpu",action="store_true",help="Native placement: load ordinary allocated CPU weights from the striped map")
    p.add_argument("--host-layers",type=int,default=None)
    p.add_argument("--lookahead-mib",type=int,default=512)
    p.add_argument("--lookahead-splits",type=int,default=1,help="Positive split horizon, limited by the actual graph")
    p.add_argument("--execution-slots-mib",type=int,default=0,help="Persistent device-local execution pool budget in MiB (0 disables)")
    p.add_argument("--independent-dma",action="store_true",help="Use slot retirement events and transfer timeline instead of broad prefetch fences")
    p.add_argument("--gpu-retirement",action="store_true",help="Enqueue GPU-side slot-reuse dependencies rather than blocking the scheduler CPU")
    p.add_argument("--retained-weights-mib",type=int,default=0,help="Reserve this portion of the execution pool for immutable retained weights")
    p.add_argument("--cross-split-group",action="store_true",help="Group eligible copies across consumer splits")
    p.add_argument("--cpu-layers",default="",help="Comma-separated subset of host FFN layers to compute on CPU, e.g. 0,2,4,6")
    p.add_argument("--threads",type=int,default=0,help="Generation CPU threads")
    p.add_argument("--threads-batch",type=int,default=None,help="Prompt CPU threads; defaults to --threads")
    p.add_argument("--cpu-mask",help="Generation affinity hex mask; use actual OS logical CPU indices")
    p.add_argument("--cpu-mask-batch",help="Prompt affinity hex mask")
    p.add_argument("--cpu-strict",action="store_true",help="Strict generation and batch CPU affinity")
    p.add_argument("--log-verbosity",type=int,choices=range(6),default=3)
    p.add_argument("--host-storage-depth",type=int,default=4,help="Host reader queue depth per physical shard")
    p.add_argument("--host-storage-chunk-kib",type=int,default=16384)
    p.add_argument("--host-storage-inflight-mib",type=int,default=64,help="Host staging budget per shard, separate from GPU ring")
    p.add_argument("--load-order",choices=("file","layer","layer-fine"),default="file",help="Layer-aware startup range order; layer-fine splits coalesced ranges at rank boundaries; does not enable early inference")
    p.add_argument("--host-matrices",choices=("all","gate-up","down"),default="all")
    p.add_argument("--spec",action="store_true")
    p.add_argument("--draft",type=Path,help="Compatible draft GGUF, runs on CPU")
    p.add_argument("--draft-max",type=int,default=8)
    p.add_argument("--mapped-gpu",action="store_true",help="Legacy mapped GPU publication control")
    p.add_argument("--vk-op-profile",action="store_true",help="Diagnostic Vulkan per-operation timestamps; not a throughput benchmark")
    p.add_argument("--vk-q6-register-pair",action="store_true",help="Experimental dual-accumulator workgroup sharing activation reads")
    p.add_argument("--vk-q6-pair",action="store_true",help="Experimental paired Q6_K projection dispatch; requires eligible adjacent GPU projections")
    p.add_argument("--vk-q6-packed-scales",action="store_true",help="Experimental packed signed 16-bit Q6_K scale loads")
    p.add_argument("--vk-q6-direct-scales",action="store_true",help="Experimental NVIDIA Q6_K single-column direct scale loads instead of scale-cache barriers")
    p.add_argument("--vk-q6-wg",choices=("auto","small","large","ffn-large"),default="auto",help="Experimental NVIDIA Q6_K single-column workgroup selection")
    p.add_argument("--vk-q6-rows",type=int,choices=(0,1,2,4),default=0,help="Experimental NVIDIA Q6_K single-column rows per workgroup; 0 uses upstream default")
    p.add_argument("--vk-mmvq",choices=("auto","force","disable"),default="auto",help="Vulkan quantized matrix-vector dispatch")
    p.add_argument("--vk-decode-schedule",choices=("adaptive","nodes-only"),default="adaptive",help="Experimental node-budget scheduling for single-token dense Q6 graphs")
    p.add_argument("--vk-submit-nodes",type=int,default=0,help="Vulkan graph submission node limit; 0 uses engine default")
    p.add_argument("--weight-local-only",action="store_true",help="Strict device-local sector weights; leave ordinary Vulkan allocations host-visible eligible")
    p.add_argument("--host-visible-vram",choices=("default","allow","disable"),default="default",
                   help="Independently control Vulkan host-visible VRAM; default preserves legacy behavior")
    p.add_argument("--batch",type=int,default=256,help="Logical prompt batch")
    p.add_argument("--ubatch",type=int,default=128,help="Physical prompt microbatch")
    p.add_argument("--original-host",action="store_true",help="Load pinned weights from original instead of stripes")
    p.add_argument("--storage-depth",type=int,default=12,help="Startup global staging slots")
    p.add_argument("--storage-chunk-kib",type=int,default=16384,help="Startup maximum request size in KiB")
    p.add_argument("--storage-inflight-mib",type=int,default=256,help="Startup staging budget in MiB")
    p.add_argument("--startup-prewarm",action="store_true",help="Prepare Vulkan staging resources during metadata processing")
    p.add_argument("--startup-plan-cache",action="store_true",help="Use exact geometry cache and sweep planner")
    p.add_argument("--startup-ingress-logits",action="store_true",help="Attempt final logits on fully published GPU dependencies")
    p.add_argument("--ordinary-host-staging",action="store_true",help="Use a bounded additional VirtualAlloc CPU staging pool, not Vulkan-mapped backing")
    p.add_argument("--reserve-rank-lookahead",type=int,default=0,help="Bound reservation GPU bypass by earliest unsubmitted CPU layer rank")
    p.add_argument("--gpu-reserved-slots",type=int,default=0,help="Reserve logical GPU staging capacity when CPU reads/copies accumulate")
    p.add_argument("--host-copy-workers",type=int,default=0,help="Bounded asynchronous staging-to-CPU copy workers (0 synchronous)")
    p.add_argument("--early-cpu-threads",type=int,choices=range(0,65),default=0,metavar="0..64",help="Independent early CPU graph thread count (0 retains backend default)")
    p.add_argument("--direct-host-ingress",action="store_true",help="Read CPU weights directly into final RAM when storage alignment allows")
    p.add_argument("--storage-rank-window",type=int,default=0,help="Physical offset order within bounded layer-rank windows on each shard (0 disables)")
    p.add_argument("--striped-schedule",choices=("round-robin","adaptive"),default=os.environ.get("WDS_NVME_STRIPED_SCHEDULE","round-robin"))
    p.add_argument("--gpu-timestamps",action="store_true",help="Profile startup GPU copy intervals without extra fence waits")
    p.add_argument("--parallel-host",action="store_true",help="Overlap eligible pinned host and GPU startup")
    p.add_argument("--shared-storage",action="store_true",help="Use one adaptive staging ring for CPU and device-local Vulkan startup")
    p.add_argument("--early-async-acquire",action="store_true",help="Publish retired ranges on a dedicated acquire worker, batching GPU visibility fences")
    p.add_argument("--require-graph-pipe",action="store_true",help="Require the shared graph publication gate diagnostic from the rebuilt engine")
    p.add_argument("--early-range-acquire",action="store_true",help="Qualify per-range GPU compute visibility during shared startup")
    p.add_argument("--early-embedding",action="store_true",help="Run a real host token embedding GGML graph during weight ingress; output is not reused for the request")
    p.add_argument("--mistral3-reserve-fast",action="store_true",help="Skip unrelated fused-op capability probes for dense Mistral3; keep Flash Attention validation")
    p.add_argument("--early-prefix-compact",action="store_true",help="Reuse the CPU/GPU prefix with only the last activation boundary uploaded")
    p.add_argument("--early-defer-activation",action="store_true",help="Keep compact GPU activations resident and materialize only an ordinary fallback boundary")
    p.add_argument("--early-kv-resident",action="store_true",help="Retain device-local F32 K/V and install through native device copies")
    p.add_argument("--early-gpu-worker",action="store_true",help="Independent GPU worker consumes acquired tensor stages during storage IO")
    p.add_argument("--early-token-delivery",action="store_true",help="Dedicated greedy startup client receives first token before health readiness; verifies HTTP replay")
    p.add_argument("--early-first-logits",action="store_true",help="Prepare final row and vocabulary logits at storage completion, compare to live output")
    p.add_argument("--early-first-logits-reuse",action="store_true",help="Consume storage-produced logits and install final KV using normal request cache")
    p.add_argument("--early-gpu-resident",action="store_true",help="Alias consecutive fused GPU activation buffers; retain diagnostic readbacks")
    p.add_argument("--early-gpu-fused",action="store_true",help="Merge GPU QKV and transformer graphs; qualify by live comparison before reuse")
    p.add_argument("--early-gpu-chain-reuse",action="store_true",help="Consume the contiguous retired CPU/GPU prefix and install its ordinary KV cache rows")
    p.add_argument("--early-gpu-chain",action="store_true",help="Probe the contiguous GPU suffix during storage ingress; compare against normal graph")
    p.add_argument("--early-gpu-layer",action="store_true",help="Probe first contiguous GPU layer during ingress; compare against normal live graph, no GPU reuse")
    p.add_argument("--early-layer-chain-reuse",action="store_true",help="Reuse the retired host prefix and install its cached K/V via ordinary cache writes")
    p.add_argument("--early-layer-chain-trace",action="store_true",help="Trace raw QKV and attention at the first additional host layer")
    p.add_argument("--early-layer-chain",action="store_true",help="Execute the contiguous host layer prefix during ingress and compare every retired layer to live outputs")
    p.add_argument("--early-layer-reuse",action="store_true",help="Reuse validated layer boundary while retaining normal attention and KV writes")
    p.add_argument("--early-layer-compare",action="store_true",help="Compare early dense layer output with ordinary request output; diagnostic synchronization")
    p.add_argument("--early-layer",action="store_true",help="Probe a full dense layer-zero causal prefill during ingress; do not replace live KV cache")
    p.add_argument("--early-qkv-reuse",action="store_true",help="Reuse qualified layer-zero QKV projections in ordinary Mistral3 attention")
    p.add_argument("--early-qkv",action="store_true",help="Qualify early first-layer host RMS norm and Q/K/V projections; not reused")
    p.add_argument("--early-prompt-reuse",action="store_true",help="Precompute exact completion prompt embeddings during ingress and select cached graph input")
    p.add_argument("--early-embedding-token",type=int,default=1,help="Token ID for the experimental embedding graph")
    p.add_argument("--fuse-retirement",action="store_true",help="Signal slot retirement on existing final compute submissions")
    p.add_argument("--inference-timestamps",action="store_true",help="Bounded GPU compute and DMA timestamps")
    p.add_argument("--auto-retained",action="store_true",help="Cap execution pool and retained weights using actual free VRAM")
    p.add_argument("--vram-reserve-mib",type=int,default=1024)
    p.add_argument("--auto-rolling-mib",type=int,default=768)
    p.add_argument("--ungrouped",action="store_true",help="One submission per prefetched matrix control")
    p.add_argument("--prompt",default="Write a complete minimal C++17 Hello World program using std::cout. Output only the C++ code, no explanation.")
    chat=p.add_mutually_exclusive_group()
    chat.add_argument("--request-log",type=Path,help="Six Stars log containing Full request payload JSON markers")
    chat.add_argument("--request-json",type=Path,help="Saved non-streaming chat completion JSON")
    p.add_argument("--request-index",type=int,default=0,help="Zero-based request index in --request-log")
    p.add_argument("--chat-max-tokens",type=int,help="Optional override; by default preserve original request")
    p.add_argument("--chat-seed",type=int,help="Optional identical sampling seed for controlled A/B runs")
    p.add_argument("--tokens",type=int,default=96)
    p.add_argument("--context",type=int,default=2048)
    p.add_argument("--timeout",type=int,default=300)
    p.add_argument("--out",type=Path)
    selector=argparse.ArgumentParser(add_help=False)
    selector.add_argument("--profile",choices=("devstral-24b-q6k-5080",))
    chosen,_=selector.parse_known_args()
    try:
        defaults=qualified_profile_args(chosen.profile) if chosen.profile else []
    except (OSError,ValueError,KeyError) as e:
        p.error(f"cannot load qualified profile: {e}")
    a=p.parse_args(defaults+sys.argv[1:])
    chat_body=None
    if a.request_log or a.request_json:
        try:
            chat_body=read_chat_request(a.request_log or a.request_json,bool(a.request_log),a.request_index)
        except (OSError,ValueError) as e:
            p.error(f"cannot read chat request: {e}")
        if a.chat_max_tokens is not None:
            if not 1<=a.chat_max_tokens<a.context: p.error("chat max tokens must be positive and smaller than context")
            chat_body["max_tokens"]=a.chat_max_tokens
        if a.chat_seed is not None: chat_body["seed"]=a.chat_seed
    elif a.chat_max_tokens is not None or a.chat_seed is not None or a.request_index:
        p.error("chat options require a saved request")
    native=a.placement=="native"
    if a.vk_decode_schedule != "adaptive" and (a.normal_engine or not a.device.startswith("Vulkan") or not a.vk_submit_nodes):
        p.error("nodes-only scheduling requires patched Vulkan engine and explicit --vk-submit-nodes")
    if not 0<=a.vk_submit_nodes<=4096:
        p.error("Vulkan submission node limit must be 0..4096")
    if (a.vk_mmvq!="auto" or a.vk_submit_nodes or a.vk_op_profile) and not a.device.startswith("Vulkan"):
        p.error("Vulkan dispatch controls require a Vulkan device")
    if not 1<=a.ubatch<=a.batch<=a.context:
        p.error("require 1 <= ubatch <= batch <= context")
    if a.host_visible_vram!="default" and not a.device.startswith("Vulkan"):
        p.error("host-visible VRAM policy requires Vulkan")
    if a.vk_q6_register_pair and (a.vk_q6_pair or not a.vk_q6_direct_scales or a.vk_q6_rows != 1 or a.vk_q6_wg != "auto" or a.vk_mmvq != "disable"):
        p.error("--vk-q6-register-pair requires direct scales, rows=1, auto workgroup and disabled MMVQ; do not combine with --vk-q6-pair")
    if a.vk_q6_packed_scales and a.vk_q6_direct_scales:
        p.error("choose direct or packed Q6_K scales, not both")
    if (a.vk_q6_rows or a.vk_q6_wg!="auto" or a.vk_q6_direct_scales or a.vk_q6_packed_scales or a.vk_q6_pair) and (a.normal_engine or not a.device.startswith("Vulkan") or a.vk_mmvq=="force"):
        p.error("Q6 tuning requires patched Vulkan and non-forced MMVQ")
    if a.weight_local_only and (not native or a.normal_engine or a.mapped_gpu or
                                not a.device.startswith("Vulkan") or a.gpu_layers in ("0","auto") or
                                a.host_visible_vram=="disable"):
        p.error("--weight-local-only requires native Roots Vulkan, explicit nonzero GPU layers, and host-visible VRAM allowed")
    disable_visible=(a.host_visible_vram=="disable" or
                     (a.host_visible_vram=="default" and not a.mapped_gpu and not a.normal_engine and not a.weight_local_only))
    if a.shared_storage and (not native or a.normal_engine or not a.striped_cpu or a.original_host or a.mapped_gpu or a.gpu_layers=="0"):
        p.error("--shared-storage requires resident Vulkan placement, striped CPU, and device-local GPU weights")
    if a.load_order=="layer-fine" and not a.shared_storage:
        p.error("layer-fine requires --shared-storage")
    if a.early_token_delivery:
        if a.spec or a.draft or a.tokens<1:
            p.error("early token delivery requires ordinary greedy completion")
        a.early_first_logits_reuse=True
    if a.early_defer_activation:
        a.early_kv_resident=True
    if a.early_kv_resident: a.early_first_logits=True
    if a.early_gpu_worker: a.early_gpu_resident=True
    if a.early_first_logits_reuse: a.early_first_logits=True
    if a.early_first_logits:
        a.early_prefix_compact=True
        a.early_gpu_resident=True
    if a.early_prefix_compact: a.early_gpu_chain_reuse=True
    if a.early_gpu_chain_reuse:
        a.early_gpu_chain=True
        a.early_layer_chain_reuse=True
    if a.early_layer_chain_reuse and (a.early_layer_chain_trace or a.early_layer_compare or a.early_layer_reuse):
        p.error("prefix reuse and comparison/individual layer reuse are separate experiments")
    if a.early_gpu_resident: a.early_gpu_fused=True
    if a.early_gpu_fused: a.early_gpu_chain=True
    if a.early_gpu_chain: a.early_gpu_layer=True
    if a.early_gpu_layer:
        if (a.early_layer_chain_reuse and not a.early_gpu_chain_reuse) or a.early_layer_reuse:
            p.error("Use --early-gpu-chain-reuse for combined CPU/GPU prefix reuse")
        a.early_layer_chain=True
    if a.early_layer_chain_trace: a.early_layer_chain=True
    if a.early_layer_chain_reuse:
        a.early_layer_chain=True
        a.early_layer=True
    if a.early_layer_chain and not a.early_layer_chain_reuse: a.early_layer_compare=True
    if a.early_layer_reuse and a.early_layer_compare: p.error("layer reuse and live comparison are separate experiments")
    if a.early_layer_reuse or a.early_layer_compare: a.early_layer=True
    if a.early_layer and not a.early_layer_chain_reuse: a.early_qkv_reuse=True
    if a.early_layer_chain_reuse: a.early_qkv=True
    if a.early_qkv_reuse: a.early_qkv=True
    if a.early_qkv: a.early_prompt_reuse=True
    if a.early_prompt_reuse:
        if chat_body is not None or a.normal_engine or not a.prompt or len(a.prompt.encode("utf-8"))>16384:
            p.error("early prompt reuse requires a native plain completion prompt up to 16 KiB")
        a.early_embedding=True
    if a.early_embedding and (not a.early_range_acquire or not a.shared_storage):
        p.error("--early-embedding requires --early-range-acquire and --shared-storage")
    if not 0<=a.early_embedding_token<=2147483647:
        p.error("early embedding token must fit a nonnegative int32")
    if a.early_async_acquire and not (a.early_range_acquire and a.shared_storage and a.early_gpu_worker):
        p.error("--early-async-acquire requires --early-range-acquire, --shared-storage and --early-gpu-worker")
    if a.early_range_acquire and not a.shared_storage:
        p.error("--early-range-acquire requires --shared-storage")
    if a.shared_storage: a.parallel_host=True
    if a.threads_batch is None: a.threads_batch=a.threads
    if not 0<=a.threads_batch<=1024 or not 0<=a.threads<=1024:
        p.error("thread counts must be 0..1024")
    for mask,count in ((a.cpu_mask,a.threads),(a.cpu_mask_batch or a.cpu_mask,a.threads_batch)):
        if mask is not None:
            if not re.fullmatch(r"(?:0[xX])?[0-9a-fA-F]+",mask) or not int(mask,16):
                p.error("CPU mask must be nonzero hexadecimal")
            if a.cpu_strict and count and int(mask,16).bit_count()<count:
                p.error("strict CPU affinity mask contains fewer logical CPUs than requested threads")
    if a.cpu_strict and not a.cpu_mask: p.error("--cpu-strict requires --cpu-mask")
    if (not 1<=a.host_storage_depth<=32 or not 64<=a.host_storage_chunk_kib<=65536
        or a.host_storage_chunk_kib%64 or not 64<=a.host_storage_inflight_mib<=512
        or a.host_storage_depth*a.host_storage_chunk_kib>a.host_storage_inflight_mib*1024):
        p.error("host per-lane depth 1..32, chunk 64..65536 KiB aligned to 64 KiB, budget 64..512 MiB; depth times chunk must fit budget")
    if a.normal_engine and a.load_order!="file": p.error("normal engine does not use Roots load ordering")
    if a.host_layers is None: a.host_layers=0 if native else 16
    if a.normal_engine and not native: p.error("--normal-engine requires --placement native")
    if a.normal_engine and (a.striped_cpu or a.parallel_host or a.gpu_timestamps or a.inference_timestamps):
        p.error("normal-engine control cannot enable native loader or profiling extensions")
    if not a.normal_engine and not a.map: p.error("--map required for striped loading")
    if not re.fullmatch(r"(Vulkan|CUDA)[0-9]+",a.device): p.error("select a single Vulkan or CUDA device")
    if not a.normal_engine and not a.device.startswith("Vulkan"): p.error("striped loader requires Vulkan")
    if not native and (a.gpu_layers!="auto" or a.striped_cpu): p.error("GPU layer selection and striped CPU loading require native placement")
    if a.gpu_layers not in ("auto","all") and not re.fullmatch(r"[0-9]+",a.gpu_layers):
        p.error("gpu-layers must be auto, all, or a nonnegative integer")
    if native:
        if a.host_layers or a.execution_slots_mib or a.retained_weights_mib or a.independent_dma or a.gpu_retirement or a.auto_retained or a.fuse_retirement or a.cross_split_group or a.cpu_layers:
            p.error("native placement cannot use host FFN overrides or execution slot options")
        a.lookahead_mib=0
    if a.auto_retained and (not a.gpu_retirement or not a.execution_slots_mib):
        p.error("auto retained requires GPU retirement and execution slots")
    if a.fuse_retirement and not a.gpu_retirement:
        p.error("fused retirement requires GPU retirement")
    if not 0<=a.vram_reserve_mib<=65536 or not 1<=a.auto_rolling_mib<=65536:
        p.error("invalid auto budget reserves")
    if (not 2<=a.storage_depth<=32 or a.storage_depth%2 or not 64<=a.storage_chunk_kib<=65536
            or a.storage_chunk_kib%64 or not 64<=a.storage_inflight_mib<=32*64
            or a.storage_depth*a.storage_chunk_kib>a.storage_inflight_mib*1024):
        p.error("storage depth even 2..32, chunk 64..65536 KiB aligned to 64 KiB, budget 64..2048 MiB; depth times chunk must fit budget")
    if not 0<=a.storage_rank_window<=64:
        p.error("storage rank window must be 0..64")
    if a.ordinary_host_staging and (not a.gpu_reserved_slots or not a.host_copy_workers or a.direct_host_ingress):
        p.error("ordinary CPU staging requires reservation and copy workers; disable direct host ingress")
    if (a.startup_prewarm or a.startup_plan_cache or a.startup_ingress_logits) and (a.normal_engine or not a.shared_storage or a.load_order!="layer-fine"):
        p.error("startup experiments require native shared layer-fine loading")
    if not 0<=a.reserve_rank_lookahead<=64 or (a.reserve_rank_lookahead and (not a.gpu_reserved_slots or a.load_order!="layer-fine")):
        p.error("reservation rank lookahead requires GPU reservation and layer-fine order")
    if not 0<=a.gpu_reserved_slots<a.storage_depth or (a.gpu_reserved_slots and not a.host_copy_workers):
        p.error("GPU reserved slots must be less than depth and require CPU copy workers")
    if not 0<=a.host_copy_workers<=8 or a.host_copy_workers>a.storage_depth:
        p.error("host copy workers must be 0..8 and no greater than ring depth")
    if (a.direct_host_ingress or a.storage_rank_window or a.host_copy_workers) and (not a.shared_storage or a.normal_engine or a.striped_schedule!="adaptive"):
        p.error("storage experiments require native shared adaptive storage")
    if a.striped_schedule not in ("round-robin","adaptive"):
        p.error("invalid striped scheduler")
    if a.gpu_retirement and not a.independent_dma: p.error("GPU retirement requires --independent-dma")
    if not 0<=a.retained_weights_mib<a.execution_slots_mib and a.retained_weights_mib:
        p.error("retained weight budget must be nonnegative and smaller than the execution pool")
    if a.retained_weights_mib and not a.gpu_retirement:
        p.error("retained weights require --gpu-retirement")
    size_max=(1 << (8*struct.calcsize("P")))-1
    mib_max=size_max//(1024*1024)
    if not 0<=a.execution_slots_mib<=mib_max or (a.independent_dma and not a.execution_slots_mib):
        p.error("execution slots must be nonnegative and fit native size_t; independent DMA requires slots")
    if not 1<=a.lookahead_splits<=size_max:
        p.error("lookahead splits must be positive and fit native size_t")
    if a.execution_slots_mib and a.mapped_gpu: p.error("execution slots require device-local GPU policy")
    if not 1<=a.draft_max<=32 or (a.draft and a.spec): p.error("choose CPU draft or ngram speculation; draft-max 1..32")
    if a.draft:
        a.draft=a.draft.resolve(strict=True)
        if not a.draft.is_file() or a.draft.suffix.lower()!=".gguf": p.error("draft must be a compatible GGUF")
    try: cpu_layers=sorted(set(int(x) for x in a.cpu_layers.split(",") if x.strip()))
    except ValueError: p.error("invalid CPU layer list")
    if not 0<=a.lookahead_mib<=mib_max or a.threads<0 or any(x<0 or x>=a.host_layers for x in cpu_layers):
        p.error("invalid lookahead, CPU layer or thread setting")
    if not 0<=a.host_layers<=size_max or not 512<=a.context<=32768 or not 1<=a.tokens<a.context or a.timeout<=0:
        p.error("invalid host layer, context, token or timeout limit")
    a.engine=a.engine.resolve(strict=True)
    a.model=a.model.resolve(strict=True)
    if not a.engine.is_file() or not a.model.is_file() or a.model.suffix.lower()!=".gguf":
        p.error("use the original local Devstral GGUF, not a .rootsmap")
    if a.map:
        a.map=a.map.resolve(strict=True)
        if not a.map.is_file(): p.error("missing RootsMap")
    folder=a.out.resolve() if a.out else Path(tempfile.mkdtemp(prefix="roots-devstral-striped-"))
    folder.mkdir(parents=True,exist_ok=True)
    log=folder/"server.log"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    secret=secrets.token_hex(32)
    # Reproducible child environment; do not inherit stale Roots settings
    # from manual experiments or another engine launch.
    env={k:v for k,v in os.environ.items() if not k.upper().startswith(("LLAMA_ARG_","WDS_NVME_","WDS_LLAMA_"))}
    for k in ("WDS_NVME_PREWARM_BUFFER_BYTES","WDS_NVME_SERVER_WARM_SECONDS",
              "ROOTS_KV_PAGE_MODE","ROOTS_KV_PAGE_DIR","ROOTS_QUEST_PAGES",
              "GGML_VK_ASYNC_USE_TRANSFER_QUEUE","GGML_OP_OFFLOAD_MIN_BATCH",
              "GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM","GGML_VK_PREFER_HOST_MEMORY","GGML_VK_ALLOW_SYSMEM_FALLBACK",
              "GGML_VK_DISABLE_FUSION","GGML_VK_DISABLE_GRAPH_OPTIMIZE","GGML_VK_MAX_NODES_PER_SUBMIT",
              "GGML_VK_FORCE_MMVQ","GGML_VK_DISABLE_MMVQ",
              "GGML_VK_PERF_LOGGER","GGML_VK_PERF_LOGGER_FREQUENCY","GGML_VK_PERF_LOGGER_CONCURRENT"):
        env.pop(k,None)
    env.update(WDS_LLAMA_DIRECTSTORAGE="0",WDS_LLAMA_DIRECTSTORAGE_FINAL="0",
               WDS_LLAMA_VULKAN_BAR="1",WDS_LLAMA_VULKAN_BAR_VERIFY="0",
               WDS_NVME_GPU_PUBLICATION="1",WDS_NVME_GPU_PUBLICATION_FAST="1",
               WDS_NVME_STARTUP_PREPARE_INGRESS="1" if a.startup_prewarm else "0",
               WDS_NVME_STARTUP_PLAN_CACHE="1" if a.startup_plan_cache else "0",
               WDS_NVME_STARTUP_INGRESS_LOGITS="1" if a.startup_ingress_logits else "0",
               WDS_NVME_GPU_PUBLICATION_CACHE="1",WDS_NVME_SERVER_POOL_MIB="0",
               WDS_NVME_SECTOR_LAYOUT="1",WDS_NVME_STREAM="1",WDS_NVME_PACK_SECTORS="1",
               WDS_NVME_COALESCE="1",WDS_NVME_CHUNK_KIB=str(a.storage_chunk_kib),WDS_NVME_QUEUE_DEPTH=str(a.storage_depth),
               WDS_NVME_ORDINARY_HOST_STAGING="1" if a.ordinary_host_staging else "0",
               WDS_NVME_RESERVE_RANK_LOOKAHEAD=str(a.reserve_rank_lookahead),
               WDS_NVME_GPU_RESERVED_SLOTS=str(a.gpu_reserved_slots),
               WDS_NVME_HOST_COPY_WORKERS=str(a.host_copy_workers),
               WDS_NVME_DIRECT_HOST_INGRESS="1" if a.direct_host_ingress else "0",
               WDS_NVME_STORAGE_RANK_WINDOW=str(a.storage_rank_window),
               WDS_NVME_STRIPED_SCHEDULE=a.striped_schedule,WDS_NVME_GPU_TIMESTAMPS="1" if a.gpu_timestamps else "0",
               WDS_NVME_ROOTSMAP=str(a.map or ""),WDS_NVME_ROOTSMAP_MODEL=str(a.model),
               WDS_NVME_INFLIGHT_MIB=str(a.storage_inflight_mib),WDS_NVME_INFERENCE_STREAM="1" if a.host_layers else "0",
               WDS_NVME_INFERENCE_TRACE="1" if a.host_layers else "0",
               WDS_NVME_LOOKAHEAD_MIB=str(a.lookahead_mib), WDS_NVME_LOOKAHEAD_CPU="1" if cpu_layers else "0",
               WDS_NVME_CPU_FFN_LAYERS=",".join(map(str,cpu_layers)),
               WDS_NVME_DEVICE_LOCAL="0" if a.mapped_gpu else "1",
               WDS_NVME_ROOTSMAP_HOST="0" if a.original_host else "1",
               WDS_NVME_LOOKAHEAD_GROUP="0" if a.ungrouped else "1",
               WDS_NVME_LOOKAHEAD_SPLITS=str(a.lookahead_splits),
               WDS_NVME_EXECUTION_SLOTS_MIB=str(a.execution_slots_mib),
               WDS_NVME_INDEPENDENT_DMA="1" if a.independent_dma else "0",
               WDS_NVME_GPU_RETIREMENT="1" if a.gpu_retirement else "0",
               WDS_NVME_RETAINED_WEIGHTS_MIB=str(a.retained_weights_mib),
               WDS_NVME_CROSS_SPLIT_GROUP="1" if a.cross_split_group else "0")
    env.update(WDS_NVME_PARALLEL_HOST="1" if a.parallel_host else "0",
               WDS_NVME_FUSE_RETIREMENT="1" if a.fuse_retirement else "0",
               WDS_NVME_INFERENCE_TIMESTAMPS="1" if a.inference_timestamps else "0",
               WDS_NVME_AUTO_RETAINED="1" if a.auto_retained else "0",
               WDS_NVME_VRAM_RESERVE_MIB=str(a.vram_reserve_mib),
               WDS_NVME_AUTO_ROLLING_MIB=str(a.auto_rolling_mib))
    env["WDS_NVME_ROOTSMAP_CPU"]="1" if a.striped_cpu else "0"
    env["WDS_NVME_SHARED_STORAGE"]="1" if a.shared_storage else "0"
    env["WDS_NVME_EARLY_RANGE_ACQUIRE"]="1" if a.early_range_acquire else "0"
    env["WDS_NVME_EARLY_ASYNC_ACQUIRE"]="1" if a.early_async_acquire else "0"
    env["WDS_NVME_EARLY_EMBEDDING"]="1" if a.early_embedding else "0"
    env["WDS_NVME_EARLY_EMBEDDING_TOKEN"]=str(a.early_embedding_token)
    env.pop("WDS_NVME_EARLY_PROMPT",None)
    if a.early_prompt_reuse: env["WDS_NVME_EARLY_PROMPT"]=a.prompt
    env.pop("WDS_NVME_EARLY_QKV",None)
    if a.early_qkv: env["WDS_NVME_EARLY_QKV"]="1"
    env.pop("WDS_NVME_EARLY_QKV_REUSE",None)
    if a.early_qkv_reuse: env["WDS_NVME_EARLY_QKV_REUSE"]="1"
    env.pop("WDS_NVME_EARLY_LAYER",None)
    if a.early_layer: env["WDS_NVME_EARLY_LAYER"]="1"
    env.pop("WDS_NVME_EARLY_LAYER_COMPARE",None)
    if a.early_layer_compare: env["WDS_NVME_EARLY_LAYER_COMPARE"]="1"
    env.pop("WDS_NVME_EARLY_LAYER_REUSE",None)
    if a.early_layer_reuse: env["WDS_NVME_EARLY_LAYER_REUSE"]="1"
    env.pop("WDS_NVME_EARLY_CHAIN",None)
    if a.early_layer_chain: env["WDS_NVME_EARLY_CHAIN"]="1"
    env.pop("WDS_NVME_EARLY_GPU_LAYER",None)
    if a.early_gpu_layer: env["WDS_NVME_EARLY_GPU_LAYER"]="1"
    env.pop("WDS_NVME_EARLY_GPU_CHAIN",None)
    if a.early_gpu_chain: env["WDS_NVME_EARLY_GPU_CHAIN"]="1"
    env.pop("WDS_NVME_EARLY_GPU_FUSED",None)
    if a.early_gpu_fused: env["WDS_NVME_EARLY_GPU_FUSED"]="1"
    env.pop("WDS_NVME_EARLY_GPU_RESIDENT",None)
    if a.early_gpu_resident: env["WDS_NVME_EARLY_GPU_RESIDENT"]="1"
    env.pop("WDS_NVME_EARLY_GPU_CHAIN_REUSE",None)
    if a.early_gpu_chain_reuse: env["WDS_NVME_EARLY_GPU_CHAIN_REUSE"]="1"
    env.pop("WDS_NVME_EARLY_DEFER_ACTIVATION",None)
    if a.early_defer_activation: env["WDS_NVME_EARLY_DEFER_ACTIVATION"]="1"
    env.pop("WDS_NVME_EARLY_KV_RESIDENT",None)
    env.pop("WDS_NVME_EARLY_GPU_WORKER",None)
    env.pop("WDS_NVME_EARLY_GREEDY_NONCE",None)
    nonce=secrets.token_hex(16)
    if a.early_kv_resident: env["WDS_NVME_EARLY_KV_RESIDENT"]="1"
    if a.early_gpu_worker: env["WDS_NVME_EARLY_GPU_WORKER"]="1"
    if a.early_token_delivery: env["WDS_NVME_EARLY_GREEDY_NONCE"]=nonce
    env.pop("WDS_NVME_EARLY_FIRST_LOGITS",None)
    env.pop("WDS_NVME_EARLY_FIRST_LOGITS_REUSE",None)
    if a.early_first_logits: env["WDS_NVME_EARLY_FIRST_LOGITS"]="1"
    if a.early_first_logits_reuse: env["WDS_NVME_EARLY_FIRST_LOGITS_REUSE"]="1"
    env.pop("WDS_NVME_EARLY_PREFIX_COMPACT",None)
    if a.early_prefix_compact: env["WDS_NVME_EARLY_PREFIX_COMPACT"]="1"
    env.pop("WDS_NVME_MISTRAL3_RESERVE_FAST",None)
    if a.mistral3_reserve_fast: env["WDS_NVME_MISTRAL3_RESERVE_FAST"]="1"
    env.pop("WDS_NVME_EARLY_PREFIX_REUSE",None)
    if a.early_layer_chain_reuse: env["WDS_NVME_EARLY_PREFIX_REUSE"]="1"
    if a.early_cpu_threads:
        env["WDS_NVME_EARLY_CPU_THREADS"]=str(a.early_cpu_threads)
    env.pop("WDS_NVME_EARLY_CHAIN_TRACE",None)
    if a.early_layer_chain_trace: env["WDS_NVME_EARLY_CHAIN_TRACE"]="1"
    env.update(WDS_NVME_HOST_QUEUE_DEPTH=str(a.host_storage_depth),
               WDS_NVME_HOST_CHUNK_KIB=str(a.host_storage_chunk_kib),
               WDS_NVME_HOST_INFLIGHT_MIB=str(a.host_storage_inflight_mib),
               WDS_NVME_LOAD_LAYER_ORDER="1" if a.load_order!="file" else "0",
               WDS_NVME_LOAD_LAYER_FINE="1" if a.load_order=="layer-fine" else "0")
    if a.weight_local_only: env["WDS_NVME_WEIGHT_LOCAL_ONLY"]="1"
    if disable_visible: env["GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"]="1"
    if a.vk_mmvq!="auto":
        env["GGML_VK_FORCE_MMVQ" if a.vk_mmvq=="force" else "GGML_VK_DISABLE_MMVQ"]="1"
    if a.vk_submit_nodes:
        env["GGML_VK_MAX_NODES_PER_SUBMIT"]=str(a.vk_submit_nodes)
    if a.vk_decode_schedule == "nodes-only": env["WDS_NVME_DECODE_NODES_ONLY"]="1"
    if a.vk_q6_direct_scales: env["WDS_NVME_Q6_DIRECT_SCALES"]="1"
    if a.vk_q6_packed_scales: env["WDS_NVME_Q6_DIRECT_SCALES"]="2"
    if a.vk_q6_pair: env["WDS_NVME_Q6_PAIR"]="1"
    if a.vk_q6_register_pair: env["WDS_NVME_Q6_PAIR"]="2"
    if a.vk_q6_rows: env["WDS_NVME_Q6_ROWS"]=str(a.vk_q6_rows)
    if a.vk_q6_wg!="auto": env["WDS_NVME_Q6_WG"]=a.vk_q6_wg
    if a.vk_op_profile:
        env["GGML_VK_PERF_LOGGER"]="1"
        env["GGML_VK_PERF_LOGGER_FREQUENCY"]="1"
    if a.normal_engine:
        # The control engine may itself be a Roots build. Disable every
        # custom path, including striped host loading and sector allocation.
        env={k:v for k,v in env.items() if not k.upper().startswith(("WDS_NVME_","WDS_LLAMA_"))}
        env.update(WDS_LLAMA_VULKAN_BAR="0",WDS_LLAMA_VULKAN_BAR_VERIFY="0",
                   WDS_LLAMA_DIRECTSTORAGE="0",WDS_LLAMA_DIRECTSTORAGE_FINAL="0",
                   WDS_NVME_ROOTSMAP_HOST="0",WDS_NVME_INFERENCE_STREAM="0")
    gpu_layers=a.gpu_layers if native else "all"
    fit="on" if native and gpu_layers=="auto" else "off"
    cmd=[str(a.engine),"-m",str(a.model),"--device",a.device,"-ngl",gpu_layers,
         "--split-mode","none","--main-gpu","0","--fit",fit,"--load-mode","mmap",
         "--no-warmup","--ctx-size",str(a.context),"--parallel","1",
         "-b",str(a.batch),"-ub",str(a.ubatch),"--cache-ram","0","--spec-type","draft-simple" if a.draft else "ngram-mod" if a.spec else "none",
         "--sleep-idle-seconds","-1","--host","127.0.0.1","--port",str(port),
         "--api-key",secret,"--no-webui"]
    if a.spec: cmd += ["--spec-ngram-mod-n-max",str(a.draft_max)]
    if a.draft: cmd += ["--spec-draft-model",str(a.draft),"--spec-draft-device","none",
                        "--spec-draft-ngl","0","--spec-draft-n-max",str(a.draft_max)]
    if a.threads: cmd += ["--threads",str(a.threads)]
    if a.threads_batch: cmd += ["--threads-batch",str(a.threads_batch)]
    if a.cpu_mask: cmd += ["--cpu-mask",a.cpu_mask]
    if a.cpu_mask_batch: cmd += ["--cpu-mask-batch",a.cpu_mask_batch]
    elif a.cpu_mask: cmd += ["--cpu-mask-batch",a.cpu_mask]
    if a.cpu_strict: cmd += ["--cpu-strict","1","--cpu-strict-batch","1"]
    cmd += ["--log-verbosity",str(a.log_verbosity)]
    if a.host_layers:
        matrices={"all":"gate|up|down","gate-up":"gate|up","down":"down"}[a.host_matrices]
        pattern=r"^blk\."+layer_regex(a.host_layers)+r"\.ffn_("+matrices+r")\.weight$=Vulkan_Host"
        cmd+=["--override-tensor",pattern,"--op-offload"]
        env.update(GGML_VK_ASYNC_USE_TRANSFER_QUEUE="1",GGML_OP_OFFLOAD_MIN_BATCH="1")
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def request(path,body=None,timeout=2):
        req=urllib.request.Request(f"http://127.0.0.1:{port}{path}",
            data=None if body is None else json.dumps(body).encode(),
            headers={"Authorization":"Bearer "+secret,"Content-Type":"application/json"})
        return opener.open(req,timeout=timeout)
    report={"model":str(a.model),"engine":str(a.engine),"source":"rootsmap_gpu_original_host" if a.original_host else "rootsmap_gpu_and_host","map":str(a.map),"spec":a.spec,"draft":str(a.draft) if a.draft else None,"native_device_local_requested":not a.mapped_gpu,"grouped_requested":not a.ungrouped,
            "rootsmap_used":False,"host_layers":a.host_layers,"lookahead_mib":a.lookahead_mib,"lookahead_splits":a.lookahead_splits,"execution_slots_mib":a.execution_slots_mib,"independent_dma_requested":a.independent_dma,"cross_split_group_requested":a.cross_split_group,"cpu_layers":cpu_layers,"host_matrices":a.host_matrices,"threads":a.threads,"log":str(log),
            "fast_observed":False,"host_stream_observed":False,
            "request_completed":False,"stream_completed":False}
    report.update(profile_requested=a.profile,placement=a.placement,normal_engine=a.normal_engine,device=a.device,
                  gpu_layers_requested=gpu_layers,fit_requested=fit,
                  striped_cpu_requested=a.striped_cpu,
                  source="ordinary_gguf" if a.normal_engine else "rootsmap_native" if native else report["source"],
                  native_device_local_requested=not a.mapped_gpu and not a.normal_engine)
    report.update(threads_batch=a.threads_batch,cpu_mask=a.cpu_mask,cpu_mask_batch=a.cpu_mask_batch or a.cpu_mask,
                  cpu_strict=a.cpu_strict,load_order_requested=a.load_order,
                  host_storage_depth_requested=a.host_storage_depth,
                  host_storage_chunk_kib_requested=a.host_storage_chunk_kib,
                  host_storage_inflight_mib_per_lane_requested=a.host_storage_inflight_mib)
    report.update(storage_depth_requested=a.storage_depth,storage_chunk_kib_requested=a.storage_chunk_kib,
                  storage_inflight_mib_requested=a.storage_inflight_mib,striped_schedule_requested=a.striped_schedule,
                  gpu_timestamps_requested=a.gpu_timestamps,
                  batch_requested=a.batch,ubatch_requested=a.ubatch,
                  host_visible_vram_requested=a.host_visible_vram,
                  host_visible_vram_disabled=disable_visible,
                  weight_local_only_requested=a.weight_local_only,
                  vk_mmvq_requested=a.vk_mmvq,vk_submit_nodes_requested=a.vk_submit_nodes,
                  vk_decode_schedule_requested=a.vk_decode_schedule,
                  vk_op_profile_requested=a.vk_op_profile,vk_q6_rows_requested=a.vk_q6_rows,
                  vk_q6_wg_requested=a.vk_q6_wg,
                  vk_q6_direct_scales_requested=a.vk_q6_direct_scales,
                  vk_q6_packed_scales_requested=a.vk_q6_packed_scales,
                  vk_q6_pair_requested=a.vk_q6_pair,
                  vk_q6_register_pair_requested=a.vk_q6_register_pair)
    report.update(request_kind="chat_replay" if chat_body is not None else "completion_smoke",
                  request_index=a.request_index if a.request_log else None,
                  chat_max_tokens=chat_body.get("max_tokens") if chat_body is not None else None,
                  chat_seed=chat_body.get("seed") if chat_body is not None else None)
    print("Native model log:",log,flush=True)
    stage="startup"
    with log.open("wb") as output:
        started=time.perf_counter()
        proc=subprocess.Popen(cmd,cwd=a.engine.parent,env=env,stdout=output,stderr=subprocess.STDOUT)
        delivery={}
        delivery_stop=threading.Event()
        def receive_early():
            pattern=re.compile(rb"roots early token event: request="+nonce.encode()+rb" id=(\d+) hex=([0-9a-f]+)\r?\n")
            offset=0
            tail=b""
            while True:
                with log.open("rb") as source:
                    source.seek(offset)
                    data=source.read()
                    offset+=len(data)
                tail+=data
                match=pattern.search(tail)
                if match:
                    try:
                        piece=bytes.fromhex(match[2].decode()).decode("utf-8",errors="strict")
                        if not piece or any(ord(ch)<32 and ch not in "\r\n\t" for ch in piece):
                            return
                    except (UnicodeError,ValueError):
                        return
                    delivery.update(token=int(match[1]),piece=piece,launch_ms=(time.perf_counter()-started)*1000)
                    print("Devstral: "+piece,end="",flush=True)
                    return
                tail=tail[-4096:]
                if delivery_stop.wait(.005):return
        delivery_thread=threading.Thread(target=receive_early,daemon=True) if a.early_token_delivery else None
        if delivery_thread:delivery_thread.start()
        try:
            while True:
                if proc.poll() is not None: raise RuntimeError(f"engine exited {proc.returncode}")
                if time.perf_counter()-started>a.timeout: raise TimeoutError("model readiness timeout")
                try:
                    with request("/health") as response:
                        if json.load(response).get("status")=="ok": break
                except (OSError,ValueError): pass
                time.sleep(.05)
            report["ready_ms"]=(time.perf_counter()-started)*1000
            if delivery_thread:
                delivery_stop.set()
                delivery_thread.join()
            stage="request"
            before=log.read_bytes()
            offset=len(before)
            start=time.perf_counter()
            report["request_start_epoch_s"]=time.time()
            report["request_start_from_launch_ms"]=(start-started)*1000
            if chat_body is not None:
                with request("/v1/chat/completions",chat_body,a.timeout) as response:
                    result=json.load(response)
                elapsed=(time.perf_counter()-start)*1000
                report["request_end_epoch_s"]=time.time()
                if result.get("error"): raise RuntimeError(str(result["error"]))
                choices=result.get("choices") or []
                if not choices: raise RuntimeError("chat response has no choices")
                content=choices[0].get("message",{}).get("content")
                usage=result.get("usage") or {}
                timings=result.get("timings") or {}
                if not isinstance(content,str) or not usage.get("completion_tokens"):
                    raise RuntimeError("chat response missing content or token usage")
                report.update(request_ms=elapsed,ttft_ms=None,text=content,tokens=[],
                              timings=timings,usage=usage,finish_reason=choices[0].get("finish_reason"),
                              request_completed=True,stream_completed=False)
                if (chat_body.get("response_format") or {}).get("type") in ("json_object","json_schema"):
                    try:
                        report["response_json_valid"]=isinstance(json.loads(content),dict)
                    except ValueError:
                        report["response_json_valid"]=False
                (folder/"chat-response.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
            else:
                parts=[];tokens=[];final=None;ttft=None
                if not delivery: print("Devstral: ",end="",flush=True)
                replay_remaining=delivery.get("piece","")
                completion={"prompt":a.prompt,"n_predict":a.tokens,
                            "temperature":0,"seed":42,"stream":True,"cache_prompt":False,
                            "return_tokens":True}
                if a.early_token_delivery:
                    # Exactly the greedy policy represented by the startup event.
                    completion.update(repeat_penalty=1.0,frequency_penalty=0.0,
                                      presence_penalty=0.0,ignore_eos=False,samplers=["temperature"])
                with request("/completion",completion,a.timeout) as response:
                    for raw in response:
                        if not raw.startswith(b"data:"): continue
                        data=raw[5:].strip()
                        if data==b"[DONE]": break
                        event=json.loads(data)
                        if event.get("error"): raise RuntimeError(str(event["error"]))
                        if event.get("stop"):
                            final=event
                            break
                        part=event.get("content","")
                        ids=event.get("tokens",[])
                        if ttft is None and (part or ids):
                            ttft=(time.perf_counter()-start)*1000
                        parts.append(part);tokens.extend(ids)
                        if replay_remaining and part:
                            n=min(len(part),len(replay_remaining))
                            if part[:n]!=replay_remaining[:n]:
                                raise RuntimeError("early token text mismatch")
                            replay_remaining=replay_remaining[n:]
                            part=part[n:]
                        print(part,end="",flush=True)
                print(flush=True)
                report["request_end_epoch_s"]=time.time()
                report.update(request_ms=(time.perf_counter()-start)*1000,ttft_ms=ttft,
                              text="".join(parts),tokens=tokens)
                if final is None or ttft is None or not final.get("tokens_predicted"):
                    raise RuntimeError("missing streamed generation or final timings")
                report["timings"]=final.get("timings",{})
                report["launch_to_first_token_ms"]=report["request_start_from_launch_ms"]+ttft
                if a.early_token_delivery:
                    report["early_token_delivery"]=delivery
                    report["early_token_launch_ms"]=delivery.get("launch_ms")
                    report["early_token_delivery_observed"]=bool(delivery and tokens and tokens[0]==delivery["token"] and
                        not replay_remaining and delivery["launch_ms"]<report["ready_ms"])
                    if not report["early_token_delivery_observed"]:
                        raise RuntimeError("early delivery not observed before readiness or token replay mismatch")
                # Allow the native logger to flush through process shutdown.
                report["stream_completed"]=True
                report["request_completed"]=True
        except Exception as e:
            report["error"]=str(e).replace(secret,"[redacted]")
            report["error_stage"]=stage
            report["error_type"]=type(e).__name__
            print(f'Native smoke failure ({stage}): {report["error"]}',flush=True)
        finally:
            if delivery_thread:
                delivery_stop.set()
                delivery_thread.join()
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired: proc.kill();proc.wait()
            report["owned_process_exited"]=proc.poll() is not None
            report["engine_exit_code"]=proc.returncode
            if proc.returncode is not None:
                report["engine_exit_hex"]=f"0x{proc.returncode & 0xffffffff:08X}"
    raw=log.read_bytes()
    if "ready_ms" in report:
        # Reuse the existing parser; this mixed-placement test deliberately
        # does not claim full-model GPU coverage (host tensors excluded).
        spec=importlib.util.spec_from_file_location("residency",Path(__file__).with_name("vulkan-server-residency-check.py"))
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        initial=mod.storage(raw[:offset].decode("utf-8",errors="replace"))
        later=raw[offset:].decode("utf-8",errors="replace")
        copies=re.findall(r"roots inference weight copy: bytes=(\d+) async=([01])",later)
        map_rows=re.findall(r"WDS Vulkan RootsMap ingress: bytes=(\d+) unbuffered=(\d+) buffered=(\d+) submissions=(\d+)",before.decode("utf-8",errors="replace"))
        report["striped_gpu_bytes"]=sum(int(x[0]) for x in map_rows)
        report["striped_unbuffered_bytes"]=sum(int(x[1]) for x in map_rows)
        report["rootsmap_used"]=bool(report["striped_gpu_bytes"])
        host_rows=re.findall(r"WDS Vulkan RootsMap host: bytes=(\d+) unbuffered=(\d+) buffered=(\d+) requests=(\d+) elapsed_ms=([\d.]+)",before.decode("utf-8",errors="replace"))
        report["striped_host_bytes"]=sum(int(x[0]) for x in host_rows)
        report["striped_host_unbuffered_bytes"]=sum(int(x[1]) for x in host_rows)
        report["striped_host_buffered_bytes"]=sum(int(x[2]) for x in host_rows)
        report["striped_host_ms"]=sum(float(x[4]) for x in host_rows)
        local_rows=re.findall(r"WDS Vulkan device-local publication: status=(\d+) tensors=(\d+) gpu_bytes=(\d+)",before.decode("utf-8",errors="replace"))
        report["device_local_gpu_bytes"]=sum(int(n) for status,_,n in local_rows if status=="1")
        report["device_local_observed"]=bool(local_rows and all(status=="1" for status,_,_ in local_rows) and
             report["device_local_gpu_bytes"]>0 and report["device_local_gpu_bytes"]==initial["gpu_publication_bytes"])
        grouped=re.findall(r"roots inference grouped submission: copies=(\d+)",later)
        report["grouped_submissions"]=len(grouped)
        report["grouped_copies"]=sum(map(int,grouped))
        report["startup_storage"]=initial
        report["request_host_copy_bytes"]={"async":sum(int(n) for n,x in copies if x=="1"),
                                          "sync":sum(int(n) for n,x in copies if x=="0"),
                                          "calls":len(copies)}
        report["host_stream_observed"]=bool(report["request_host_copy_bytes"]["async"])
        ahead=re.findall(r"roots inference lookahead: copies=(\d+) bytes=(\d+)",later)
        report["lookahead_copies"]=sum(int(n) for n,b in ahead)
        report["lookahead_bytes"]=sum(int(b) for n,b in ahead)
        report["cpu_overlap_submissions"]=sum(int(n) for n in re.findall(r"roots inference cpu overlap submissions: copies=(\d+)",later))
        report["lookahead_observed"]=bool(report["lookahead_copies"])
        pools=re.findall(r"roots inference execution pool: slots=(\d+) bytes=(\d+)",before.decode("utf-8",errors="replace")+"\n"+later)
        report["execution_pool_slots"]=max((int(n) for n,_ in pools),default=0)
        report["execution_pool_bytes"]=max((int(n) for _,n in pools),default=0)
        execution=re.findall(r"roots inference execution: slot_copies=(\d+) retirement_waits=(\d+) independent_splits=(\d+) cross_groups=(\d+)",later)
        for idx,key in enumerate(("execution_slot_copies","execution_retirement_waits","independent_dma_splits","cross_split_groups")):
            report[key]=sum(int(row[idx]) for row in execution)
        tickets=re.findall(r"roots inference slot DMA: batches=(\d+) copies=(\d+) consumer_waits=(\d+)",later)
        for idx,key in enumerate(("slot_dma_batches","slot_dma_copies","slot_dma_consumer_waits")):
            report[key]=sum(int(row[idx]) for row in tickets)
        report["lookahead_max_splits"]=max((int(n) for n in re.findall(r"roots inference lookahead horizon: max_splits=(\d+)",later)),default=0)
        report["no_weight_reload"]=initial==mod.storage(raw.decode("utf-8",errors="replace"))
        report["fast_observed"]=(bool(report.get("request_completed")) and report["rootsmap_used"] and
             report["no_weight_reload"] and (report["host_stream_observed"] or len(cpu_layers)==a.host_layers)
             and (a.mapped_gpu or report["device_local_observed"])
             and (not a.host_layers or a.original_host or report["striped_host_bytes"]>0))
        if native:
            report["native_no_stream_observed"]=(not report["lookahead_copies"] and
                 not report["execution_pool_slots"] and not report["request_host_copy_bytes"]["calls"])
            report["fast_observed"]=(bool(report.get("request_completed")) and report["native_no_stream_observed"] and
                 (a.normal_engine or (report["rootsmap_used"] and report["no_weight_reload"] and
                   (a.mapped_gpu or report["device_local_observed"]))))
    # Keep diagnostic output bounded; the original log retains all rows.
    text=raw.decode("utf-8",errors="replace")
    if report.get("error"):
        report["server_log_tail"]=[line.replace(secret,"[redacted]") for line in text.splitlines()[-80:]]
    lane_rows=re.findall(r"striped scheduler=adaptive lane=(\d+) planned_bytes=(\d+) completed_bytes=(\d+) peak_pending=(\d+) peak_pending_bytes=(\d+)",text)
    report["adaptive_lane_rows"]=[dict(zip(("lane","planned_bytes","completed_bytes","peak_pending","peak_pending_bytes"),map(int,row))) for row in lane_rows]
    report["adaptive_schedule_observed"]=bool(lane_rows)
    report["adaptive_schedule_completed_bytes"]=sum(int(row[2]) for row in lane_rows)
    if not a.normal_engine and a.striped_schedule=="adaptive" and not lane_rows:
        report["adaptive_schedule_warning"]="Adaptive scheduler requested but no native lane records; rebuild or inspect startup route."
    report["parallel_host_rows"]=re.findall(r"roots parallel host: ([^\r\n]+)",text)
    report["auto_retained_rows"]=re.findall(r"roots inference auto budget: ([^\r\n]+)",text)
    report["inference_gpu_profile_rows"]=re.findall(r"roots inference GPU profile: ([^\r\n]+)",text)
    report["fused_retirement_signals"]=sum(map(int,re.findall(r"roots inference GPU profile: [^\r\n]*fused_retirements=(\d+)",text)))
    report["parallel_host_requested"]=a.parallel_host
    report["auto_retained_requested"]=a.auto_retained
    report["inference_timestamps_requested"]=a.inference_timestamps
    report["fuse_retirement_requested"]=a.fuse_retirement
    report["startup_gpu_timestamp_rows"]=re.findall(r"WDS Vulkan GPU ingress timestamps: ([^\r\n]+)",text)
    if a.gpu_timestamps and not report["startup_gpu_timestamp_rows"]:
        report["gpu_timestamps_warning"]="No native timestamp report observed; rebuild or inspect startup route."
    report["override_rows"]=list(dict.fromkeys(re.findall(r"roots inference override: ([^\r\n]+)",text)))[:100]
    report["route_rows"]=list(dict.fromkeys(re.findall(r"roots inference route: ([^\r\n]+)",text)))[:100]
    report["offload_rows"]=list(dict.fromkeys(re.findall(r"roots inference offload: ([^\r\n]+)",text)))[:100]
    matched_layers=sorted({int(n) for n in re.findall(r"roots inference override: tensor=blk\.(\d+)\.ffn_(?:gate|up|down)\.weight buft=Vulkan_Host\b",text)})
    report["host_layers_matched"]=len(matched_layers)
    report["host_layer_indices_matched"]=matched_layers
    if len(matched_layers)!=a.host_layers:
        report["host_layers_note"]="Requested layer count differs from observed overrides; only existing eligible model tensors can match."
    tuning=re.findall(r"roots inference tuning: lookahead_mib=(\d+) execution_mib=(\d+) requested_splits=(\d+) effective_splits=(\d+) graph_splits=(\d+)",text)
    report["lookahead_effective_splits_max"]=max((int(row[3]) for row in tuning),default=0)
    report["graph_splits_max"]=max((int(row[4]) for row in tuning),default=0)
    report["native_tuning_observed"]=bool(tuning)
    # These startup records are useful even when /health never succeeds.
    pools=re.findall(r"roots inference execution pool: slots=(\d+) bytes=(\d+)",text)
    report["execution_pool_slots"]=max((int(n) for n,_ in pools),default=0)
    report["execution_pool_bytes"]=max((int(n) for _,n in pools),default=0)
    report["execution_pool_observed"]=bool(pools)
    request_text=raw[offset:].decode("utf-8",errors="replace") if "ready_ms" in report else ""
    waits=re.findall(r"roots inference scheduler waits: retirement_us=(\d+) broad_us=(\d+) broad_calls=(\d+)",request_text)
    retire=re.findall(r"roots inference GPU retirement: signals=(\d+) dependencies=(\d+)",request_text)
    report["retained_weights_mib"]=a.retained_weights_mib
    retained_alloc=re.findall(r"roots inference retained allocation: bytes=(\d+) total_bytes=(\d+) tensor=([^\r\n]+)",text)
    retained=re.findall(r"roots inference retained weights: hits=(\d+) saved_bytes=(\d+) fills=(\d+)",request_text)
    report["retained_weight_capacity_bytes"]=max((int(row[1]) for row in retained_alloc),default=0)
    report["retained_weight_tensors"]=sorted(set(row[2] for row in retained_alloc))
    report["retained_weight_hits"]=sum(int(row[0]) for row in retained)
    report["retained_weight_saved_bytes"]=sum(int(row[1]) for row in retained)
    report["retained_weight_fills"]=sum(int(row[2]) for row in retained)
    report["retained_weights_observed"]=bool(report["retained_weight_hits"])
    if a.retained_weights_mib and not report["retained_weights_observed"]:
        report["retained_weights_warning"]="Retained budget requested but no cache hits observed."
    report["gpu_retirement_requested"]=a.gpu_retirement
    report["gpu_retirement_signals"]=sum(int(row[0]) for row in retire)
    report["gpu_retirement_dependencies"]=sum(int(row[1]) for row in retire)
    report["gpu_retirement_observed"]=bool(report["gpu_retirement_dependencies"])
    report["scheduler_wait_timing_observed"]=bool(waits)
    report["slot_retirement_wait_ms"]=sum(int(row[0]) for row in waits)/1000 if waits else None
    report["broad_prefetch_wait_ms"]=sum(int(row[1]) for row in waits)/1000 if waits else None
    report["broad_prefetch_wait_calls"]=sum(int(row[2]) for row in waits) if waits else None
    if report.get("error"):
        report["native_log_tail"]=text.splitlines()[-60:]
    report["slot_gate_rows"]=list(dict.fromkeys(re.findall(r"roots inference slot gate: ([^\r\n]+)",text)))[:20]
    report["slot_admission_rows"]=list(dict.fromkeys(re.findall(r"roots inference slot admission: ([^\r\n]+)",text)))[:20]
    report["slot_allocation_rejections"]=list(dict.fromkeys(re.findall(r"roots inference slot allocation rejected: ([^\r\n]+)",text)))[:20]
    report["dense_slot_callback_omitted"]="roots inference dense slot mode: expert callback omitted" in text
    if a.lookahead_mib and not tuning:
        report["native_tuning_warning"]="No configurable native scheduler tuning record. Rebuild engine and confirm engine path."
    if a.execution_slots_mib and not report.get("execution_pool_slots") and "ready_ms" in report:
        report["execution_slots_warning"]="Requested execution pool was not admitted. Inspect slot gate/admission rows; fast_observed describes storage and ordinary inference, not slot DMA."
    if a.execution_slots_mib and "ready_ms" not in report:
        report["execution_slots_warning"]="Engine did not reach readiness; startup slot telemetry is not a completed execution result."
    report["independent_dma_observed"]=bool(report.get("slot_dma_copies") and report.get("slot_dma_consumer_waits"))
    report["mistral3_reserve_fast_requested"]=a.mistral3_reserve_fast
    report["mistral3_reserve_fast_rows"]=[
        dict(skipped=int(n),flash_attn=bool(int(f))) for n,f in
        re.findall(r"roots mistral3 reserve fast: skipped=(\d+) flash_attn=([01])",text)]
    report["startup_reserve_phases"]=[
        dict(setup_ms=float(s),probe_ms=float(p)) for s,p in
        re.findall(r"roots reserve phases: setup_ms=([\d.]+) probe_ms=([\d.]+)",text)]
    report["startup_reserve_totals"]=[
        dict(ms=float(ms),no_alloc=bool(int(n))) for ms,n in
        re.findall(r"roots reserve total: ms=([\d.]+) no_alloc=([01])",text)]
    report["mistral3_reserve_fast_observed"]=bool(report.get("request_completed") and
        any(row["skipped"]>0 and row["flash_attn"] for row in report["mistral3_reserve_fast_rows"]))
    if a.mistral3_reserve_fast and not report["mistral3_reserve_fast_observed"]:
        report["fast_observed"]=False
        report["mistral3_reserve_warning"]="No Mistral3 fast reserve with Flash Attention observed."
    report["startup_ingress_prepare_rows"]=[dict(status=int(s),chunk=int(c),depth=int(d),budget=int(b),ms=float(m))
        for s,c,d,b,m in re.findall(r"roots startup ingress prepare: status=(\d+) chunk=(\d+) depth=(\d+) budget=(\d+) ms=([\d.]+)",text)]
    report["startup_ingress_join_rows"]=[dict(status=int(s),wait_ms=float(m))
        for s,m in re.findall(r"roots startup ingress join: status=(\d+) wait_ms=([\d.]+)",text)]
    report["startup_prewarm_observed"]=bool(a.startup_prewarm and
        any(r["status"] in (1,2) for r in report["startup_ingress_prepare_rows"]) and
        any(r["status"] in (1,2) for r in report["startup_ingress_join_rows"]) and
        re.search(r"WDS Vulkan GPU ingress detail: [^\r\n]*cache_hit=1",text))
    report["startup_plan_cache_rows"]=[dict(queries=int(q),hits=int(h),ms=float(m))
        for q,h,m in re.findall(r"roots startup plan cache: queries=(\d+) hits=(\d+) ms=([\d.]+)",text)]
    report["startup_plan_cache_observed"]=bool(a.startup_plan_cache and
        any(r["queries"]>0 and 0<=r["hits"]<=r["queries"] for r in report["startup_plan_cache_rows"]))
    report["startup_ingress_logits_rows"]=[dict(dispatch_ms=float(d),finish_ms=float(f),ingress_end_ms=float(e))
        for d,f,e in re.findall(r"roots ingress logits completed: dispatch_ms=([\d.]+) finish_ms=([\d.]+) ingress_end_ms=([\d.]+)",text)]
    report["startup_ingress_tail_rows"]=[dict(tensor=t,offset=int(o),bytes=int(b),ms=float(m))
        for t,o,b,m in re.findall(r"roots ingress tail prepared: tensor=(\S+) offset=(\d+) bytes=(\d+) ms=([\d.]+)",text)]
    report["startup_ingress_ring_tail_rows"]=[dict(tensor=t,bytes=int(b))
        for t,b in re.findall(r"roots ingress ring tail: tensor=(\S+) bytes=(\d+)",text)]
    report["startup_ingress_ring_tail_bytes"]=sum(r["bytes"] for r in report["startup_ingress_ring_tail_rows"])
    report["startup_ingress_tail_rejections"]=re.findall(r"roots ingress tail rejected: ([^\r\n]+)",text)
    report["startup_ingress_logits_fallbacks"]=re.findall(r"roots ingress logits fallback: ([^\r\n]+)",text)
    report["startup_ingress_logits_prepared"]=bool(a.startup_ingress_logits and report["startup_ingress_logits_rows"])
    report["startup_ingress_logits_overlapped"]=bool(report["startup_ingress_logits_prepared"] and
        any(r["dispatch_ms"]<r["ingress_end_ms"] for r in report["startup_ingress_logits_rows"]))
    if (a.startup_prewarm and not report["startup_prewarm_observed"]) or (a.startup_plan_cache and not report["startup_plan_cache_observed"]):
        report["fast_observed"]=False
    report["startup_model_phase_rows"]=[{"phase":phase,"ms":float(ms)} for phase,ms in
        re.findall(r"WDS Vulkan model phase: phase=(\S+) ms=([\d.]+)",text)]
    # Each gguf phase begins a separate model-load attempt. Do not
    # subtract ingress-local timestamps from launch-relative timestamps.
    passes=[]
    for row in report["startup_model_phase_rows"]:
        if row["phase"]=="gguf" or not passes: passes.append([])
        passes[-1].append(row)
    report["startup_model_passes"]=[
        dict(phases=rows,total_ms=sum(row["ms"] for row in rows),
             vocab_ms=sum(row["ms"] for row in rows if row["phase"]=="vocab"))
        for rows in passes]
    report["startup_pre_final_model_phase_ms"]=sum(row["total_ms"] for row in report["startup_model_passes"][:-1])
    report["startup_tensor_phase_ms"]=[float(ms) for ms in
        re.findall(r"WDS Vulkan NVMe model_phase: tensor_phase_ms=([\d.]+)",text)]
    report["startup_stage_rows"]=re.findall(r"roots startup stage: ([^\r\n]+)",text)
    report["host_storage_rows"]=re.findall(r"roots host storage: ([^\r\n]+)",text)
    report["load_order_rows"]=re.findall(r"roots startup order: ([^\r\n]+)",text)
    report["fine_range_plan_rows"]=[dict(original=int(a),split=int(b)) for a,b in
        re.findall(r"roots fine range plan: original=(\d+) split=(\d+)",text)]
    report["startup_rank_visible_rows"]=[
        dict(rank=int(rank),ranges=int(n),pending=int(pending),elapsed_ms=float(ms),graph_ready=int(ready))
        for rank,n,pending,ms,ready in re.findall(
            r"roots startup rank visible: rank=(\d+) ranges=(\d+) pending=(\d+) elapsed_ms=([\d.]+) graph_ready=([01])",text)]
    report["fine_range_plan_observed"]=bool(report["fine_range_plan_rows"]) and all(
        r["split"]>=r["original"] for r in report["fine_range_plan_rows"])
    if a.load_order=="layer-fine" and not report["fine_range_plan_observed"]:
        report["fast_observed"]=False
        report["fine_range_plan_warning"]="Requested fine range plan not qualified."
    report["shared_storage_requested"]=a.shared_storage
    report["raw_tensor_visibility_rows"]=[
        dict(tracked=int(n),visible=int(v),tail_blocked=int(t),pending_at_first=int(pending),
             first_ms=float(first),last_ms=float(last),graph_ready=int(graph))
        for n,v,t,pending,first,last,graph in re.findall(
            r"roots raw tensor visibility: tracked=(\d+) visible=(\d+) tail_blocked=(\d+) pending_at_first=(\d+) first_ms=([\d.]+) last_ms=([\d.]+) graph_ready=([01])",text)]
    report["raw_tensor_visibility_observed"]=bool(report["raw_tensor_visibility_rows"]) and all(
        r["tracked"]==r["visible"]+r["tail_blocked"] for r in report["raw_tensor_visibility_rows"])
    if a.early_range_acquire and a.load_order=="layer-fine" and not report["raw_tensor_visibility_observed"]:
        report["fast_observed"]=False
        report["raw_tensor_visibility_warning"]="Fine plan did not qualify raw tensor range coverage."
    report["early_embedding_requested"]=a.early_embedding
    report["early_embedding_rows"]=[
        dict(token=int(token),elements=int(elements),pending_at_submit=int(pending),
             start_ms=float(start),end_ms=float(end),ingress_end_ms=float(ingress),
             overlap=bool(int(overlap)),retired_before_end=bool(int(retired)),match=bool(int(match)),reused=bool(int(reused)))
        for token,elements,pending,start,end,ingress,overlap,retired,match,reused in re.findall(
            r"roots early embedding graph: token=(\d+) elements=(\d+) pending_at_submit=(\d+) start_ms=([\d.]+) end_ms=([\d.]+) ingress_end_ms=([\d.]+) overlap=([01]) retired_before_end=([01]) match=([01]) reused=([01])",text)]
    report["early_embedding_observed"]=any(r["retired_before_end"] and r["match"] and r["elements"]>0
        for r in report["early_embedding_rows"])
    if a.early_embedding and not report["early_embedding_observed"]:
        report["fast_observed"]=False
        report["early_embedding_warning"]="Actual embedding execution before ingress completion not qualified."
    report["early_prompt_admission_rows"]=[
        dict(arch=arch,active=bool(int(active)),tokens=int(n),reason=reason)
        for arch,active,n,reason in re.findall(
            r"roots early prompt admission: arch=(\S+) active=([01]) tokens=(\d+) reason=(\S+)",text)]
    report["early_prompt_graph_admission_rows"]=[
        dict(arch=arch,tokens=int(n),eligible=bool(int(eligible)),selected=bool(int(selected)))
        for arch,n,eligible,selected in re.findall(
            r"roots early prompt graph admission: arch=(\S+) tokens=(\d+) eligible=([01]) selected=([01])",text)]
    report["early_prompt_reuse_requested"]=a.early_prompt_reuse
    report["early_prompt_prepared_rows"]=[dict(tokens=int(n),elements=int(e)) for n,e in
        re.findall(r"roots early prompt prepared: tokens=(\d+) elements=(\d+)",text)]
    report["early_prompt_reused_rows"]=[dict(tokens=int(n),elements=int(e)) for n,e in
        re.findall(r"roots early prompt reused: tokens=(\d+) elements=(\d+)",text)]
    report["early_prompt_reuse_observed"]=bool(report.get("request_completed",False) and report["early_embedding_observed"] and
        any(row in report["early_prompt_prepared_rows"] for row in report["early_prompt_reused_rows"]))
    if a.early_prompt_reuse and not report["early_prompt_reuse_observed"]:
        report["fast_observed"]=False
        report["early_prompt_reuse_warning"]="Exact prompt embedding input reuse not qualified."
    report["early_qkv_requested"]=a.early_qkv
    report["early_qkv_admission_rows"]=[dict(host_weights=int(w),tokens=int(n)) for w,n in
        re.findall(r"roots early QKV admission: host_weights=(\d+) tokens=(\d+)",text)]
    report["early_qkv_rows"]=[
        dict(tokens=int(n),elements=int(e),pending_at_submit=int(p),start_ms=float(start),end_ms=float(end),
             ingress_end_ms=float(ingress),overlap=bool(int(overlap)),retired_before_end=bool(int(retired)),
             match=bool(int(match)),reused=bool(int(reused)))
        for n,e,p,start,end,ingress,overlap,retired,match,reused in re.findall(
            r"roots early QKV graph: tokens=(\d+) elements=(\d+) pending_at_submit=(\d+) start_ms=([\d.]+) end_ms=([\d.]+) ingress_end_ms=([\d.]+) overlap=([01]) retired_before_end=([01]) match=([01]) reused=([01])",text)]
    report["early_qkv_observed"]=any(r["retired_before_end"] and r["match"] and r["elements"]>0 for r in report["early_qkv_rows"])
    if a.early_qkv and not report["early_qkv_observed"]:
        report["fast_observed"]=False
        report["early_qkv_warning"]="First-layer QKV execution before ingress completion not qualified."
    report["early_qkv_prepared_rows"]=[dict(tokens=int(n),elements=int(e)) for n,e in
        re.findall(r"roots early QKV prepared: tokens=(\d+) elements=(\d+)",text)]
    report["early_qkv_published_rows"]=[dict(tokens=int(n),weights=int(w),elements=int(e)) for n,w,e in
        re.findall(r"roots early QKV published: tokens=(\d+) weights=(\d+) elements=(\d+)",text)]
    report["early_qkv_graph_admission_rows"]=[
        dict(tokens=int(n),selected=bool(int(sel)),reason=reason,q=int(q),k=int(k),v=int(v),
             expected_q=int(eq),expected_kv=int(ekv))
        for n,sel,reason,q,k,v,eq,ekv in re.findall(
            r"roots early QKV graph admission: tokens=(\d+) selected=([01]) reason=(\S+) q=(\d+) k=(\d+) v=(\d+) expected_q=(\d+) expected_kv=(\d+)",text)]
    report["early_qkv_reuse_requested"]=a.early_qkv_reuse
    report["early_qkv_reused_rows"]=[dict(tokens=int(n),elements=int(e)) for n,e in
        re.findall(r"roots early QKV reused: tokens=(\d+) elements=(\d+)",text)]
    report["early_qkv_reuse_observed"]=bool(report.get("request_completed",False) and report["early_prompt_reuse_observed"] and
        any(r["retired_before_end"] and r["match"] and r["elements"]>0 and
            dict(tokens=r["tokens"],elements=r["elements"]) in report["early_qkv_reused_rows"]
            for r in report["early_qkv_rows"]))
    if a.early_qkv_reuse and not report["early_qkv_reuse_observed"]:
        report["fast_observed"]=False
        report["early_qkv_reuse_warning"]="Actual layer-zero QKV input reuse not qualified."
    report["early_layer_requested"]=a.early_layer
    report["early_layer_admission_rows"]=[dict(host_weights=int(w),tokens=int(n)) for w,n in
        re.findall(r"roots early layer admission: host_weights=(\d+) tokens=(\d+)",text)]
    report["early_layer_unsupported_rows"]=re.findall(r"roots early layer unsupported: ([^\r\n]+)",text)
    report["early_layer_config_rows"]=re.findall(r"roots early layer config: ([^\r\n]+)",text)
    report["early_layer_missing_host_weights"]=re.findall(r"roots early layer missing host weight: ([^\r\n]+)",text)
    report["early_layer_failure_rows"]=re.findall(r"roots early layer probe failed: ([^\r\n]+)",text)
    report["early_layer_rows"]=[
        dict(tokens=int(n),elements=int(e),pending_at_submit=int(p),start_ms=float(start),end_ms=float(end),
             ingress_end_ms=float(ingress),overlap=bool(int(overlap)),retired_before_end=bool(int(retired)),
             match=bool(int(match)),reused=bool(int(reused)))
        for n,e,p,start,end,ingress,overlap,retired,match,reused in re.findall(
            r"roots early layer graph: tokens=(\d+) elements=(\d+) pending_at_submit=(\d+) start_ms=([\d.]+) end_ms=([\d.]+) ingress_end_ms=([\d.]+) overlap=([01]) retired_before_end=([01]) match=([01]) reused=([01])",text)]
    report["early_layer_observed"]=any(r["retired_before_end"] and r["match"] and r["elements"]>0 for r in report["early_layer_rows"])
    if a.early_layer and not report["early_layer_observed"]:
        report["fast_observed"]=False
        report["early_layer_warning"]="Full dense layer-zero CPU prefill probe not qualified."
    report["early_layer_compare_requested"]=a.early_layer_compare
    report["early_layer_compare_rows"]=[
        dict(tokens=int(n),elements=int(e),exact=int(x),nonfinite=int(f),max_abs=float(m),rel_l2=float(r))
        for n,e,x,f,m,r in re.findall(r"roots early layer live compare: tokens=(\d+) elements=(\d+) exact=(\d+) nonfinite=(\d+) max_abs=([\d.eE+-]+) rel_l2=([\d.eE+-]+)",text)]
    report["early_layer_compare_observed"]=bool(report.get("request_completed") and any(
        row["nonfinite"]==0 and row["elements"]>0 for row in report["early_layer_compare_rows"]))
    report["early_layer_compare_unavailable"]=re.findall(r"roots early layer live compare unavailable: ([^\r\n]+)",text)
    if a.early_layer_compare and not report["early_layer_compare_observed"]:
        report["fast_observed"]=False
        report["early_layer_compare_warning"]="No finite live layer output comparison qualified."
    report["early_layer_reuse_requested"]=a.early_layer_reuse
    report["early_layer_reuse_admission_rows"]=[
        dict(tokens=int(n),selected=bool(int(sel)),reason=reason)
        for n,sel,reason in re.findall(r"roots early layer reuse admission: tokens=(\d+) selected=([01]) reason=(\S+)",text)]
    report["early_layer_reused_rows"]=[
        dict(tokens=int(n),elements=int(e)) for n,e in
        re.findall(r"roots early layer reused: tokens=(\d+) elements=(\d+) kv=ordinary attention=ordinary",text)]
    report["early_layer_reuse_observed"]=bool(report.get("request_completed") and report["early_qkv_reuse_observed"] and any(
        row["match"] and row["retired_before_end"] and
        dict(tokens=row["tokens"],elements=row["elements"]) in report["early_layer_reused_rows"]
        for row in report["early_layer_rows"]))
    if a.early_layer_reuse and not report["early_layer_reuse_observed"]:
        report["fast_observed"]=False
        report["early_layer_reuse_warning"]="Validated layer boundary was not consumed by the live graph."
    report["early_chain_trace_requested"]=a.early_layer_chain_trace
    report["early_chain_trace_rows"]=[
        dict(tensor=t,elements=int(e),exact=int(x),nonfinite=int(f),exact_rows=int(r),first_bad=int(b),max_abs=float(m),rel_l2=float(l))
        for t,e,x,f,r,b,m,l in re.findall(r"roots early chain trace: tensor=(\S+) elements=(\d+) exact=(\d+) nonfinite=(\d+) exact_rows=(\d+) first_bad=(\d+) max_abs=([\d.eE+-]+) rel_l2=([\d.eE+-]+)",text)]
    report["early_attention_geometry_rows"]=re.findall(r"roots early attention geometry: ([^\r\n]+)",text)
    report["live_attention_geometry_rows"]=re.findall(r"roots live attention geometry: ([^\r\n]+)",text)
    report["early_chain_mask_rows"]=[
        dict(tokens=int(n),kv=int(k),visible=int(v),mismatches=int(m),first_bad=int(b))
        for n,k,v,m,b in re.findall(r"roots early chain mask: tokens=(\d+) kv=(\d+) visible=(\d+) mismatches=(\d+) first_bad=(\d+)",text)]
    report["early_chain_trace_unavailable"]=re.findall(r"roots early chain trace unavailable: ([^\r\n]+)",text)
    report["early_chain_requested"]=a.early_layer_chain
    report["early_chain_admitted"]=[dict(layers=int(l),tokens=int(n)) for l,n in
        re.findall(r"roots early chain admission: layers=(\d+) tokens=(\d+)",text)]
    report["early_chain_stop_rows"]=re.findall(r"roots early chain stop: ([^\r\n]+)",text)
    report["early_chain_failures"]=re.findall(r"roots early chain failure: ([^\r\n]+)",text)
    report["early_chain_retained"]=[int(x) for x in re.findall(r"roots early chain retained: layers=(\d+)",text)]
    report["early_chain_rows"]=[
        dict(layer=int(l),tokens=int(n),elements=int(e),pending_at_submit=int(p),start_ms=float(s),end_ms=float(t),
             ingress_end_ms=float(i),retired=bool(int(r)))
        for l,n,e,p,s,t,i,r in re.findall(r"roots early chain graph: layer=(\d+) tokens=(\d+) elements=(\d+) pending_at_submit=(\d+) start_ms=([\d.]+) end_ms=([\d.]+) ingress_end_ms=([\d.]+) retired=([01])",text)]
    report["early_chain_compare_rows"]=[
        dict(layer=int(l),tokens=int(n),elements=int(e),exact=int(x),nonfinite=int(f),max_abs=float(m),rel_l2=float(r))
        for l,n,e,x,f,m,r in re.findall(r"roots early chain live compare: layer=(\d+) tokens=(\d+) elements=(\d+) exact=(\d+) nonfinite=(\d+) max_abs=([\d.eE+-]+) rel_l2=([\d.eE+-]+)",text)]
    report["early_chain_exact_layers"]=0
    if report.get("request_completed") and any(x["elements"]>0 and x["exact"]==x["elements"] and x["nonfinite"]==0 for x in report["early_layer_compare_rows"]):
        report["early_chain_exact_layers"]=1
        for row in sorted(report["early_chain_compare_rows"],key=lambda x:x["layer"]):
            if row["layer"]!=report["early_chain_exact_layers"] or row["nonfinite"] or row["exact"]!=row["elements"] or not row["elements"]: break
            if not any(x["layer"]==row["layer"] and x["retired"] for x in report["early_chain_rows"]): break
            report["early_chain_exact_layers"]+=1
    report["early_chain_observed"]=report["early_chain_exact_layers"]>1
    if a.early_layer_chain and not a.early_layer_chain_reuse and not report["early_chain_observed"]:
        report["fast_observed"]=False
        report["early_chain_warning"]="No additional contiguous exact live-equivalent layer retired during ingress."
    report["early_prefix_publication_rows"]=re.findall(r"roots early prefix published: ([^\r\n]+)",text)
    report["early_prefix_layer_zero_kv_rows"]=re.findall(r"roots early prefix layer zero KV: ([^\r\n]+)",text)
    report["early_prefix_graph_entry_rows"]=re.findall(r"roots early prefix graph entry: ([^\r\n]+)",text)
    report["early_prefix_dispatch_rows"]=re.findall(r"roots early prefix dispatch: ([^\r\n]+)",text)
    report["early_prefix_admission_rows"]=re.findall(r"roots early prefix admission: ([^\r\n]+)",text)
    report["early_prefix_lookup_rows"]=re.findall(r"roots early prefix lookup: ([^\r\n]+)",text)
    report["early_prefix_parameter_rows"]=re.findall(r"roots early prefix parameter: ([^\r\n]+)",text)
    report["early_prefix_fresh_rejections"]=re.findall(r"roots early prefix fresh reject: ([^\r\n]+)",text)
    report["early_gpu_layer_requested"]=a.early_gpu_layer
    report["early_gpu_layer_admissions"]=re.findall(r"roots early GPU layer admission: ([^\r\n]+)",text)
    report["early_gpu_layer_rejections"]=re.findall(r"roots early GPU layer rejected: ([^\r\n]+)",text)
    report["early_gpu_layer_failures"]=re.findall(r"roots early GPU layer failure: ([^\r\n]+)",text)
    report["early_gpu_layer_rows"]=[
        dict(layer=int(l),tokens=int(n),elements=int(e),pending_at_submit=int(p),dispatch_ms=float(d),start_ms=float(s),
             end_ms=float(t),finish_ms=float(f),ingress_end_ms=float(i),retired=bool(int(r)))
        for l,n,e,p,d,s,t,f,i,r in re.findall(r"roots early GPU layer graph: layer=(\d+) tokens=(\d+) elements=(\d+) pending_at_submit=(\d+) dispatch_ms=([\d.]+) start_ms=([\d.]+) end_ms=([\d.]+) finish_ms=([\d.]+) ingress_end_ms=([\d.]+) retired=([01])",text)]
    report["early_gpu_layer_compare_rows"]=[row for row in report["early_chain_compare_rows"] if
        any(g["layer"]==row["layer"] and g["retired"] and g["elements"]==row["elements"] for g in report["early_gpu_layer_rows"])]
    report["early_gpu_layer_observed"]=bool(report.get("request_completed") and any(
        row["elements"]>0 and row["exact"]==row["elements"] and row["nonfinite"]==0
        for row in report["early_gpu_layer_compare_rows"]))
    report["early_gpu_chain_requested"]=a.early_gpu_chain
    report["early_gpu_chain_admitted"]=[
        dict(first=int(f),layers=int(n)) for f,n in re.findall(r"roots early GPU chain admitted: first=(\d+) layers=(\d+)",text)]
    report["early_gpu_chain_retained"]=[int(n) for n in re.findall(r"roots early GPU chain retained: layers=(\d+)",text)]
    report["early_gpu_chain_exact_layers"]=0
    # Only count the exact contiguous GPU prefix following the qualified CPU prefix.
    next_layer=report["early_chain_exact_layers"]
    for g in report["early_gpu_layer_rows"]:
        if g["layer"]!=next_layer or not g["retired"] or not g["elements"]: break
        if not any(c["layer"]==next_layer and c["tokens"]==g["tokens"] and c["elements"]==g["elements"] and
                   c["exact"]==c["elements"] and c["nonfinite"]==0 and c["max_abs"]==0 and c["rel_l2"]==0
                   for c in report["early_gpu_layer_compare_rows"]): break
        report["early_gpu_chain_exact_layers"]+=1
        next_layer+=1
    report["early_total_exact_layers"]=next_layer
    report["early_gpu_chain_observed"]=bool(report.get("request_completed") and report["early_gpu_chain_exact_layers"]>1)
    if a.early_gpu_chain and not a.early_gpu_chain_reuse and not report["early_gpu_chain_observed"]:
        report["fast_observed"]=False
        report["early_gpu_chain_warning"]="Multiple contiguous GPU layers did not retire and match exactly."
    if a.early_gpu_layer and not a.early_gpu_chain_reuse and not report["early_gpu_layer_observed"]:
        report["fast_observed"]=False
        report["early_gpu_layer_warning"]="First GPU layer did not retire and match the live graph exactly."
    report["early_prefix_reuse_requested"]=a.early_layer_chain_reuse
    report["early_prefix_reused_rows"]=[
        dict(layer=int(l),tokens=int(n),elements=int(e),kv_elements=int(k))
        for l,n,e,k in re.findall(r"roots early prefix reused: layer=(\d+) tokens=(\d+) elements=(\d+) kv_elements=(\d+)",text)]
    prefix=report["early_prefix_reused_rows"]
    report["early_prefix_reused_layers"]=len(prefix)
    report["early_prefix_reuse_observed"]=bool(report.get("request_completed") and report["early_layer_observed"] and
        len(prefix)>1 and [r["layer"] for r in prefix]==list(range(len(prefix))) and
        all(r["elements"]>0 and r["kv_elements"]>0 and
            (r["layer"]==0 or any(x["layer"]==r["layer"] and x["retired"] and
                x["tokens"]==r["tokens"] and x["elements"]==r["elements"]
                for x in report["early_chain_rows"]+report["early_gpu_layer_rows"]))
            for r in prefix))
    report["early_gpu_chain_reuse_requested"]=a.early_gpu_chain_reuse
    report["early_gpu_prefix_reused_layers"]=sum(
        any(g["layer"]==row["layer"] and g["retired"] and g["tokens"]==row["tokens"] and
            g["elements"]==row["elements"] for g in report["early_gpu_layer_rows"])
        for row in prefix)
    report["early_gpu_prefix_reuse_observed"]=bool(report["early_prefix_reuse_observed"] and
        report["early_gpu_prefix_reused_layers"]>0)
    report["early_gpu_fused_requested"]=a.early_gpu_fused
    report["early_gpu_fused_rows"]=[
        dict(layer=int(l),qkv_readback_elided=int(r),qkv_upload_elided=int(u),input_upload_elided=int(x))
        for l,r,u,x in re.findall(r"roots early GPU fused: layer=(\d+) qkv_readback_elided=(\d+) qkv_upload_elided=(\d+) input_upload_elided=(\d+)",text)]
    fused_retired=[r for r in report["early_gpu_fused_rows"] if any(
        g["layer"]==r["layer"] and g["retired"] for g in report["early_gpu_layer_rows"])]
    report["early_gpu_fused_elided_bytes"]=sum(r["qkv_readback_elided"]+r["qkv_upload_elided"]+
        r["input_upload_elided"] for r in fused_retired)
    report["early_gpu_fused_observed"]=bool(fused_retired and
        (report["early_gpu_prefix_reuse_observed"] if a.early_gpu_chain_reuse else report["early_gpu_chain_observed"]) and
        len(fused_retired)==(report["early_gpu_prefix_reused_layers"] if a.early_gpu_chain_reuse else report["early_gpu_chain_exact_layers"]))
    if a.early_gpu_fused and not report["early_gpu_fused_observed"]:
        report["fast_observed"]=False
        report["early_gpu_fused_warning"]="Merged GPU graph did not qualify across the retired GPU prefix."
    report["early_gpu_resident_requested"]=a.early_gpu_resident
    report["early_gpu_resident_rows"]=[
        dict(layer=int(l),aliased=bool(int(a)),upload_elided=int(u),diagnostic_readback=int(r))
        for l,a,u,r in re.findall(r"roots early GPU resident: layer=(\d+) aliased=([01]) upload_elided=(\d+) diagnostic_readback=(\d+)",text)]
    resident=[r for r in report["early_gpu_resident_rows"] if any(
        g["layer"]==r["layer"] and g["retired"] for g in report["early_gpu_layer_rows"])]
    report["early_gpu_resident_upload_elided_bytes"]=sum(r["upload_elided"] for r in resident)
    report["early_gpu_resident_diagnostic_readback_bytes"]=sum(r["diagnostic_readback"] for r in resident)
    report["early_gpu_resident_aliases"]=sum(r["aliased"] for r in resident)
    report["early_defer_activation_requested"]=a.early_defer_activation
    deferred={int(l):int(b) for l,b in re.findall(r"roots early activation deferred: layer=(\d+) bytes=(\d+)",text)}
    report["early_activation_deferred_bytes"]=sum(deferred.values())
    report["early_activation_materialized_bytes"]=sum(map(int,re.findall(r"roots early activation materialized: bytes=(\d+)",text)))
    report["early_final_activation_alias_rows"]=[dict(bytes=int(b),backend_reused=bool(int(r))) for b,r in
        re.findall(r"roots early final activation alias: bytes=(\d+) backend_reused=([01])",text)]
    report["early_defer_activation_observed"]=bool(resident and len(deferred)==len(resident) and
        all(r["diagnostic_readback"]==0 and deferred.get(r["layer"],0)>0 for r in resident) and
        report["early_final_activation_alias_rows"] and
        all(r["backend_reused"] for r in report["early_final_activation_alias_rows"]) and
        (not a.early_first_logits_reuse or report["early_activation_materialized_bytes"]==0))
    if a.early_defer_activation and not report["early_defer_activation_observed"]:report["fast_observed"]=False
    report["early_gpu_resident_observed"]=bool(report["early_gpu_fused_observed"] and len(resident)>1 and
        [r["layer"] for r in resident]==[r["layer"] for r in fused_retired] and
        all(r["aliased"]==(i>0) and r["upload_elided"]==((r["diagnostic_readback"] or deferred.get(r["layer"],0)) if i>0 else 0)
            and (r["diagnostic_readback"]>0 or deferred.get(r["layer"],0)>0) for i,r in enumerate(resident)))
    if a.early_gpu_resident and not report["early_gpu_resident_observed"]:
        report["fast_observed"]=False
        report["early_gpu_resident_warning"]="Contiguous GPU-local activation aliases not qualified."
    report["early_first_logits_requested"]=a.early_first_logits
    report["early_first_logits_reuse_requested"]=a.early_first_logits_reuse
    report["early_first_logits_prepared_rows"]=[
        dict(layer=int(l),tokens=int(n),vocab=int(v),kv_elements=int(k),graph_ms=float(g),stage_ms=float(s),ready_ms=float(r))
        for l,n,v,k,g,s,r in re.findall(r"roots early first logits prepared: layer=(\d+) tokens=(\d+) vocab=(\d+) kv_elements=(\d+) graph_ms=([\d.]+) stage_ms=([\d.]+) ready_ms=([\d.]+)",text)]
    report["early_first_logits_compare_rows"]=[
        dict(vocab=int(v),exact=int(e),nonfinite=int(b),max_abs=float(m),early_top=int(t),live_top=int(u))
        for v,e,b,m,t,u in re.findall(r"roots early first logits compare: vocab=(\d+) exact=(\d+) nonfinite=(\d+) max_abs=([\deE+.-]+) early_top=(\d+) live_top=(\d+)",text)]
    report["early_first_logits_reused_rows"]=[
        dict(layer=int(l),tokens=int(n),vocab=int(v),kv_elements=int(k))
        for l,n,v,k in re.findall(r"roots early first logits reused: layer=(\d+) tokens=(\d+) vocab=(\d+) kv_elements=(\d+)",text)]
    report["early_first_logits_rejections"]=re.findall(r"roots early first logits rejected: ([^\r\n]+)",text)
    prepared=report["early_first_logits_prepared_rows"]
    compared=report["early_first_logits_compare_rows"]
    reused=report["early_first_logits_reused_rows"]
    report["early_first_logits_compare_observed"]=bool(prepared and compared and
        all(r["vocab"]==prepared[-1]["vocab"]==r["exact"] and r["nonfinite"]==0 and r["max_abs"]==0 and
            r["early_top"]==r["live_top"] for r in compared))
    report["early_first_logits_reuse_observed"]=bool(prepared and reused and report["request_completed"] and
        all(all(r[k]==prepared[-1][k] for k in ("layer","tokens","vocab","kv_elements")) for r in reused))
    report["startup_ingress_logits_observed"]=bool(report["startup_ingress_logits_prepared"] and report["early_first_logits_reuse_observed"])
    if a.early_first_logits and not (report["early_first_logits_reuse_observed"] if a.early_first_logits_reuse else report["early_first_logits_compare_observed"]):
        report["fast_observed"]=False
        report["early_first_logits_warning"]="Storage-completion logits were not exactly qualified or consumed."
    report["early_gpu_worker_requested"]=a.early_gpu_worker
    report["early_gpu_worker_rows"]=[dict(queued=int(q),finished=int(f)) for q,f in
        re.findall(r"roots early GPU worker: queued=(\d+) finished=(\d+)",text)]
    report["early_gpu_worker_observed"]=bool("roots early GPU worker ingress: independent=1" in text and
        report["early_gpu_worker_rows"] and all(r["queued"]==r["finished"]>0 for r in report["early_gpu_worker_rows"]) and
        any(r["retired"] for r in report["early_gpu_layer_rows"]))
    report["early_kv_resident_requested"]=a.early_kv_resident
    report["early_kv_resident_prepared_bytes"]=sum(map(int,re.findall(r"roots early KV resident prepared: bytes=(\d+)",text)))
    report["early_kv_resident_installed_rows"]=[dict(layer=int(l),bytes=int(b),device=bool(int(d))) for l,b,d in
        re.findall(r"roots early KV resident installed: layer=(\d+) bytes=(\d+) device=([01])",text)]
    kr=report["early_kv_resident_installed_rows"]
    report["early_kv_resident_device_bytes"]=sum(r["bytes"] for r in kr if r["device"])
    expected_gpu=report["early_gpu_prefix_reused_layers"]+int(report["early_first_logits_reuse_observed"])
    report["early_kv_resident_observed"]=bool(kr and len(kr)==expected_gpu and all(r["device"] for r in kr) and
        report["early_kv_resident_prepared_bytes"]>=report["early_kv_resident_device_bytes"]>0)
    for requested,observed in ((a.early_gpu_worker,report["early_gpu_worker_observed"]),
        (a.early_kv_resident,report["early_kv_resident_observed"]),
        (a.early_token_delivery,report.get("early_token_delivery_observed",False))):
        if requested and not observed:report["fast_observed"]=False
    report["early_prefix_compact_requested"]=a.early_prefix_compact
    report["early_prefix_compact_rows"]=[
        dict(layer=int(l),activation_bytes=int(a),kv_bytes=int(k),boundary=bool(int(b)))
        for l,a,k,b in re.findall(r"roots early prefix compact: layer=(\d+) activation_bytes=(\d+) kv_bytes=(\d+) boundary=([01])",text)]
    compact=report["early_prefix_compact_rows"]
    report["early_prefix_activation_upload_bytes"]=sum(row["activation_bytes"] for row in compact) if compact else None
    report["early_prefix_kv_logical_bytes"]=sum(row["kv_bytes"] for row in compact) if compact else None
    device_prefix=sum(r["bytes"] for r in kr if r["device"] and r["layer"] in {p["layer"] for p in compact})
    report["early_prefix_kv_upload_bytes"]=report["early_prefix_kv_logical_bytes"]-device_prefix if compact else None
    report["early_prefix_compact_observed"]=bool(report["early_gpu_prefix_reuse_observed"] and compact and
        [r["layer"] for r in compact]==[r["layer"] for r in prefix] and
        all(r["kv_bytes"]==p["kv_elements"]*4 and
            r["boundary"]==(i==len(compact)-1 and not report["early_first_logits_reuse_observed"]) and
            r["activation_bytes"]==(p["elements"]*4 if r["boundary"] else 0)
            for i,(r,p) in enumerate(zip(compact,prefix))))
    if a.early_prefix_compact and not report["early_prefix_compact_observed"]:
        report["fast_observed"]=False
        report["early_prefix_compact_warning"]="Single final boundary and complete KV uploads were not observed."
    if a.early_gpu_chain_reuse and not report["early_gpu_prefix_reuse_observed"]:
        report["fast_observed"]=False
        report["early_gpu_prefix_warning"]="No retired GPU layer was consumed by the request graph."
    if a.early_layer_chain_reuse and not report["early_prefix_reuse_observed"]:
        report["fast_observed"]=False
        if not report["early_prefix_graph_entry_rows"]:
            report["early_prefix_warning"]="Architecture consumer entry not observed; check compiled Mistral3 source and loaded llama DLL."
        elif not report["early_prefix_dispatch_rows"]:
            report["early_prefix_warning"]="Actual request graph dispatch not observed."
        else:
            report["early_prefix_warning"]="Contiguous early prefix reuse not observed; inspect admission and lookup rows."
    report["early_range_acquire_requested"]=a.early_range_acquire
    report["range_dependency_rows"]=[dict(zip(("host_visible","gpu_retired","compute_visible","early_graph"),map(int,row))) for row in
        re.findall(r"roots range dependencies: host_visible=(\d+) gpu_retired=(\d+) compute_visible=(\d+) early_graph=([01])",text)]
    report["early_range_acquire_rows"]=[
        dict(acquired=int(n),pending_at_first=int(pending),first_compute_ms=float(first),
             last_compute_ms=float(last),handoff_ms=float(handoff),early_graph=int(graph))
        for n,pending,first,last,handoff,graph in re.findall(
            r"roots early range acquire: acquired=(\d+) pending_at_first=(\d+) first_compute_ms=([\d.]+) last_compute_ms=([\d.]+) handoff_ms=([\d.]+) early_graph=([01])",text)]
    report["range_dependencies_observed"]=bool(report["range_dependency_rows"]) and all(
        r["host_visible"]+r["gpu_retired"]==r["compute_visible"] for r in report["range_dependency_rows"])
    report["graph_pipe_publication_rows"]=[dict(zip(("visible","gpu","host","complete"),map(int,row))) for row in
        re.findall(r"roots graph pipe publication: visible=(\d+) gpu=(\d+) host=(\d+) complete=([01])",text)]
    gate_rows=report["graph_pipe_publication_rows"]
    report["graph_pipe_publication_observed"]=bool(gate_rows and len(gate_rows)==len(report["range_dependency_rows"]) and all(
        g["complete"]==1 and g["visible"]==g["gpu"]+g["host"]==d["compute_visible"] and
        g["gpu"]==d["gpu_retired"] and g["host"]==d["host_visible"] for g,d in zip(gate_rows,report["range_dependency_rows"])))
    if a.require_graph_pipe and not report["graph_pipe_publication_observed"]:
        report["fast_observed"]=False
        report["graph_pipe_warning"]="Shared graph gate publication missing or inconsistent; inspect rebuilt engine log."
    report["early_range_acquire_observed"]=bool(report["early_range_acquire_rows"]) and report["range_dependencies_observed"] and all(
        r["acquired"]>0 for r in report["early_range_acquire_rows"])
    report["early_range_pending_observed"]=any(r["pending_at_first"]>0 for r in report["early_range_acquire_rows"])
    report["early_async_acquire_requested"]=a.early_async_acquire
    report["early_async_acquire_rows"]=[
        dict(events=int(e),acquired=int(a),batches=int(b),max_batch=int(m),peak_backlog=int(q),
             worker_wait_ms=float(w),drain_ms=float(d))
        for e,a,b,m,q,w,d in re.findall(
            r"roots async range acquire: events=(\d+) acquired=(\d+) batches=(\d+) max_batch=(\d+) peak_backlog=(\d+) worker_wait_ms=([\d.]+) drain_ms=([\d.]+)",text)]
    report["early_async_acquire_observed"]=bool(report["early_async_acquire_rows"] and
        report["early_range_acquire_observed"] and report["early_range_pending_observed"] and
        report["early_gpu_worker_observed"] and
        len(report["early_async_acquire_rows"])==len(report["range_dependency_rows"]) and
        all(r["events"]==dep["compute_visible"] and r["acquired"]==dep["gpu_retired"] and
            0<r["batches"]<=r["acquired"] and 0<r["max_batch"]<=r["acquired"] and r["peak_backlog"]>0
            for r,dep in zip(report["early_async_acquire_rows"],report["range_dependency_rows"])))
    if a.early_async_acquire and not report["early_async_acquire_observed"]:
        report["fast_observed"]=False
        report["early_async_acquire_warning"]="Independent range publication did not qualify."
    if a.early_range_acquire and not report["early_range_acquire_observed"]:
        report["fast_observed"]=False
        report["early_range_acquire_warning"]="Requested range-level compute acquisition was not qualified."
    report["shared_storage_rows"]=re.findall(r"roots shared storage: ([^\r\n]+)",text)
    report["shared_readiness_timing_rows"]=re.findall(r"roots shared readiness timing: ([^\r\n]+)",text)
    report["shared_storage_fallback_rows"]=re.findall(r"roots shared storage fallback: ([^\r\n]+)",text)
    report["tensor_readiness_rows"]=[dict(zip(("tracked","ready","shared"),map(int,row))) for row in
        re.findall(r"roots tensor readiness: tracked=(\d+) ready=(\d+) shared=([01])",text)]
    report["direct_host_ingress_requested"]=a.direct_host_ingress
    report["host_ingress_route_rows"]=[dict(direct=int(d),raw_direct=int(r),staged=int(s),copy_ms=float(c)) for d,r,s,c in
        re.findall(r"roots host ingress route: direct=(\d+) raw_direct=(\d+) staged=(\d+) copy_ms=([\d.]+)",text)]
    report["host_ingress_direct_bytes"]=sum(r["direct"] for r in report["host_ingress_route_rows"])
    report["host_ingress_raw_direct_bytes"]=sum(r["raw_direct"] for r in report["host_ingress_route_rows"])
    report["host_ingress_staged_bytes"]=sum(r["staged"] for r in report["host_ingress_route_rows"])
    report["host_ingress_copy_ms"]=sum(r["copy_ms"] for r in report["host_ingress_route_rows"])
    report["direct_host_ingress_observed"]=bool(report["host_ingress_direct_bytes"]>0 and
        report["host_ingress_direct_bytes"]+report["host_ingress_staged_bytes"]==report.get("striped_host_bytes"))
    report["early_cpu_threads_requested"]=a.early_cpu_threads
    report["early_cpu_threads_rows"]=[dict(graph=g,threads=int(n)) for g,n in
        re.findall(r"roots early CPU threads: graph=(qkv|layer) threads=(\d+)",text)]
    report["early_cpu_threads_observed"]=bool(a.early_cpu_threads and report["early_cpu_threads_rows"] and
        all(r["threads"]==a.early_cpu_threads for r in report["early_cpu_threads_rows"]))
    if a.early_cpu_threads and not report["early_cpu_threads_observed"]:
        report["fast_observed"]=False
        report["early_cpu_threads_warning"]="Requested early CPU thread configuration not observed."
    report["host_copy_workers_requested"]=a.host_copy_workers
    report["async_host_copy_rows"]=[dict(workers=int(w),jobs=int(j),bytes=int(b),peak=int(p),copy_sum_ms=float(c),wait_ms=float(t))
        for w,j,b,p,c,t in re.findall(r"roots async host copy: workers=(\d+) jobs=(\d+) bytes=(\d+) peak=(\d+) copy_sum_ms=([\d.]+) wait_ms=([\d.]+)",text)]
    report["async_host_copy_bytes"]=sum(r["bytes"] for r in report["async_host_copy_rows"])
    report["async_host_copy_peak"]=max((r["peak"] for r in report["async_host_copy_rows"]),default=0)
    report["async_host_copy_wait_ms"]=sum(r["wait_ms"] for r in report["async_host_copy_rows"])
    report["async_host_copy_observed"]=bool(a.host_copy_workers and report["async_host_copy_rows"] and
        report["async_host_copy_bytes"]==report["host_ingress_staged_bytes"]>0 and
        all(r["workers"]==a.host_copy_workers and r["jobs"]>0 and r["peak"]>0 for r in report["async_host_copy_rows"]))
    if a.host_copy_workers and not report["async_host_copy_observed"]:
        report["fast_observed"]=False
        report["async_host_copy_warning"]="Async host copy did not account for every staged CPU byte."
    report["ordinary_host_staging_requested"]=a.ordinary_host_staging
    report["ordinary_host_staging_rows"]=[dict(slots=int(s),capacity=int(c),bytes=int(b),fallback=int(f),peak=int(p),alloc_ms=float(a),copy_ms=float(m))
        for s,c,b,f,p,a,m in re.findall(r"roots ordinary CPU staging: slots=(\d+) capacity=(\d+) bytes=(\d+) fallback=(\d+) peak=(\d+) alloc_ms=([\d.]+) copy_ms=([\d.]+)",text)]
    report["ordinary_host_staging_bytes"]=sum(r["bytes"] for r in report["ordinary_host_staging_rows"])
    report["ordinary_host_staging_fallback_bytes"]=sum(r["fallback"] for r in report["ordinary_host_staging_rows"])
    report["ordinary_host_staging_capacity"]=max((r["capacity"] for r in report["ordinary_host_staging_rows"]),default=0)
    report["ordinary_host_staging_alloc_ms"]=sum(r["alloc_ms"] for r in report["ordinary_host_staging_rows"])
    report["ordinary_host_staging_observed"]=bool(a.ordinary_host_staging and report["ordinary_host_staging_rows"] and
        report["ordinary_host_staging_bytes"]>0 and
        report["ordinary_host_staging_bytes"]+report["ordinary_host_staging_fallback_bytes"]==report["host_ingress_staged_bytes"] and
        all(0<r["peak"]<=r["slots"]==a.storage_depth-a.gpu_reserved_slots and
            r["capacity"]==r["slots"]*a.storage_chunk_kib*1024 for r in report["ordinary_host_staging_rows"]))
    if a.ordinary_host_staging and not report["ordinary_host_staging_observed"]:
        report["fast_observed"]=False
        report["ordinary_host_staging_warning"]="Ordinary CPU pool was not exercised or accounting did not qualify."
    report["reserve_rank_lookahead_requested"]=a.reserve_rank_lookahead
    report["staging_rank_guard_rows"]=[dict(lookahead=int(w),host_admissions=int(h),gpu_admissions=int(g))
        for w,h,g in re.findall(r"roots staging rank guard: lookahead=(\d+) host_admissions=(\d+) gpu_admissions=(\d+)",text)]
    report["staging_rank_guard_host_admissions"]=sum(r["host_admissions"] for r in report["staging_rank_guard_rows"])
    report["staging_rank_guard_gpu_admissions"]=sum(r["gpu_admissions"] for r in report["staging_rank_guard_rows"])
    report["staging_rank_guard_observed"]=bool(a.reserve_rank_lookahead and report["staging_rank_guard_rows"] and
        report["staging_rank_guard_host_admissions"]>0 and
        all(r["lookahead"]==a.reserve_rank_lookahead for r in report["staging_rank_guard_rows"]))
    if a.reserve_rank_lookahead and not report["staging_rank_guard_observed"]:
        report["fast_observed"]=False
        report["staging_rank_guard_warning"]="Rank guard did not admit an earlier CPU dependency."
    report["gpu_reserved_slots_requested"]=a.gpu_reserved_slots
    report["staging_reservation_rows"]=[dict(depth=int(d),reserved=int(r),host_limit=int(l),host_peak=int(p),gpu_admissions=int(g),host_loans=int(h))
        for d,r,l,p,g,h in re.findall(r"roots staging reservation: depth=(\d+) gpu_reserved=(\d+) host_limit=(\d+) host_peak=(\d+) gpu_admissions=(\d+) host_loans=(\d+)",text)]
    report["staging_reserved_gpu_admissions"]=sum(r["gpu_admissions"] for r in report["staging_reservation_rows"])
    report["staging_host_loans"]=sum(r["host_loans"] for r in report["staging_reservation_rows"])
    report["staging_host_peak"]=max((r["host_peak"] for r in report["staging_reservation_rows"]),default=0)
    report["staging_reservation_observed"]=bool(a.gpu_reserved_slots and report["staging_reservation_rows"] and
        report["staging_reserved_gpu_admissions"]>0 and
        all(r["reserved"]==a.gpu_reserved_slots and r["host_limit"]==r["depth"]-r["reserved"] and
            r["host_peak"]<=r["depth"] and (r["host_peak"]<=r["host_limit"] or r["host_loans"]>0)
            for r in report["staging_reservation_rows"]))
    if a.gpu_reserved_slots and not report["staging_reservation_observed"]:
        report["fast_observed"]=False
        report["staging_reservation_warning"]="GPU reservation was not exercised or slot accounting did not qualify."
    report["storage_rank_window_requested"]=a.storage_rank_window
    report["storage_locality_rows"]=[dict(window=int(w),requests=int(n),moved=int(m)) for w,n,m in
        re.findall(r"roots storage locality: window=(\d+) requests=(\d+) moved=(\d+)",text)]
    report["storage_locality_moved_requests"]=sum(r["moved"] for r in report["storage_locality_rows"])
    report["storage_locality_observed"]=bool(a.storage_rank_window and report["storage_locality_rows"] and
        all(r["window"]==a.storage_rank_window and 0<=r["moved"]<=r["requests"] for r in report["storage_locality_rows"]) and
        report["storage_locality_moved_requests"]>0)
    if a.direct_host_ingress and not report["direct_host_ingress_observed"]:
        report["fast_observed"]=False
        report["direct_host_ingress_warning"]="No direct CPU ingress or incomplete host byte accounting."
    if a.storage_rank_window and not report["storage_locality_observed"]:
        report["fast_observed"]=False
        report["storage_locality_warning"]="No qualified bounded locality plan."
    report["shared_storage_observed"]=bool(report["shared_storage_rows"] and any(
        row["shared"] and row["tracked"]==row["ready"] and row["tracked"]>0 for row in report["tensor_readiness_rows"]))
    if a.shared_storage and not report["shared_storage_observed"]:
        report["fast_observed"]=False
        report["shared_storage_warning"]="Shared publication not qualified; inspect readiness and fallback logs."
    if a.load_order!="file" and not report["load_order_rows"]:
        report["load_order_warning"]="Layer ordering requested but no native ordering telemetry observed."
    if a.vk_op_profile:
        # Keep only complete timing blocks. Last blocks describe late
        # request execution, not necessarily one graph per output token.
        blocks=[]
        block=None
        number=r"[\d.eE+-]+"
        for line in text.splitlines():
            if "Vulkan Timings:" in line:
                block=[]
            elif block is not None:
                total=re.search(r"Total time:\s*("+number+r") us\.",line)
                if total:
                    blocks.append(block)
                    block=None
                    continue
                op=re.search(r"^(.+?):\s*(\d+)\s*x\s*"+number+r"\s*us\s*=\s*("+number+r")\s*us",line.strip())
                if op:
                    block.append((op[1],int(op[2]),float(op[3])))
        tail=blocks[-32:]
        sums={}
        for b in tail:
            for name,count,us in b:
                row=sums.setdefault(name,{"operation":name,"calls":0,"sum_us":0.0})
                row["calls"]+=count
                row["sum_us"]+=us
        report["vk_op_profile_blocks"]=len(blocks)
        report["vk_op_profile_tail_blocks"]=len(tail)
        report["vk_op_profile_top"]=sorted(sums.values(),key=lambda r:r["sum_us"],reverse=True)[:30]
        report["vk_op_profile_note"]="Diagnostic only; summed dispatch timings may overlap, tail blocks are not per-token wall times. Raw server.log retains all blocks."
        if not tail or not sums:
            report["vk_op_profile_warning"]="No complete Vulkan operation timings parsed; inspect server.log."
    report["vk_q6_rows_observed"]=[dict(rows=int(n),default=int(d)) for n,d in
        re.findall(r"roots q6 vector rows: rows=(\d+) default=(\d+)",text)]
    if a.vk_q6_rows and not any(x["rows"]==a.vk_q6_rows for x in report["vk_q6_rows_observed"]):
        report["fast_observed"]=False
        report["vk_q6_rows_warning"]="Requested Q6_K specialization not observed; rebuild patched NVIDIA Vulkan engine."
    report["vk_q6_wg_observed"]=[int(n) for n in re.findall(r"roots q6 vector workgroup: mode=(\d+)",text)]
    expected_wg={"auto":0,"small":1,"large":2,"ffn-large":3}[a.vk_q6_wg]
    if expected_wg and expected_wg not in report["vk_q6_wg_observed"]:
        report["fast_observed"]=False
        report["vk_q6_wg_warning"]="Requested Q6_K workgroup route not observed; rebuild patched NVIDIA Vulkan engine."
    report["vk_q6_direct_scales_configured"]=bool(re.search(r"roots q6 direct scales: enabled=1\b",text))
    if a.vk_q6_direct_scales and not report["vk_q6_direct_scales_configured"]:
        report["fast_observed"]=False
        report["vk_q6_direct_scales_warning"]="Requested direct-scale specialization not configured; rebuild patched shaders and NVIDIA Vulkan engine."
    report["vk_q6_scale_modes_observed"]=[int(n) for n in re.findall(r"roots q6 scale mode: mode=(\d+)",text)]
    report["vk_q6_packed_scales_configured"]=2 in report["vk_q6_scale_modes_observed"]
    if a.vk_q6_packed_scales and not report["vk_q6_packed_scales_configured"]:
        report["fast_observed"]=False
        report["vk_q6_packed_scales_warning"]="Requested packed-scale specialization not configured; rebuild patched NVIDIA Vulkan engine and shaders."
    report["vk_q6_pair_observed"]=bool(re.search(r"roots q6 pair dispatch: observed=1\b",text))
    if a.vk_q6_pair and not report["vk_q6_pair_observed"]:
        report["fast_observed"]=False
        report["vk_q6_pair_warning"]="No eligible paired Q6_K dispatch observed; inspect graph ordering, alignment and engine build."
    report["vk_q6_pair_modes_observed"]=[int(n) for n in re.findall(r"roots q6 pair mode: mode=(\d+)",text)]
    report["vk_q6_pair_specializations"]=[dict(mode=int(m),rows=int(r),scales=int(sc)) for m,r,sc in
        re.findall(r"roots q6 pair specialization: mode=(\d+) rows=(\d+) scales=(\d+)",text)]
    expected_pair_mode=2 if a.vk_q6_register_pair else (1 if a.vk_q6_pair else 0)
    pair_specs=report["vk_q6_pair_specializations"]
    if expected_pair_mode:
        if (not pair_specs or any(row["mode"]!=expected_pair_mode for row in pair_specs) or
                expected_pair_mode not in report["vk_q6_pair_modes_observed"] or
                (expected_pair_mode==2 and any(row["rows"]!=1 or row["scales"]!=1 for row in pair_specs))):
            report["fast_observed"]=False
            report["vk_q6_pair_specialization_warning"]="Host dispatch mode and shader pipeline specialization disagree or were not logged."
    elif pair_specs or report["vk_q6_pair_observed"]:
        report["fast_observed"]=False
        report["vk_q6_pair_specialization_warning"]="Unexpected paired projection route in baseline."
    report["vk_q6_register_pair_observed"]=(report["vk_q6_pair_observed"] and 2 in report["vk_q6_pair_modes_observed"]
        and bool(pair_specs) and all(row["mode"]==2 and row["rows"]==1 and row["scales"]==1 for row in pair_specs))
    if a.vk_q6_register_pair and not report["vk_q6_register_pair_observed"]:
        report["fast_observed"]=False
        report["vk_q6_register_pair_warning"]="Dual-accumulator route not observed; check engine rebuild and eligible graph."
    if a.vk_q6_pair and report["vk_q6_register_pair_observed"]:
        report["fast_observed"]=False
    report["vk_decode_node_budget_rows"]=[dict(nodes=int(n),submits=int(c),max_nodes=int(m)) for n,c,m in
        re.findall(r"roots decode node budget: nodes=(\d+) submits=(\d+) max_nodes=(\d+)",text)]
    budgets=report["vk_decode_node_budget_rows"]
    report["vk_decode_nodes_only_observed"]=bool(budgets and all(
        r["max_nodes"]==a.vk_submit_nodes and r["submits"]>0 for r in budgets))
    if (a.vk_decode_schedule=="nodes-only") != report["vk_decode_nodes_only_observed"]:
        report["fast_observed"]=False
        report["vk_decode_schedule_warning"]="Requested scheduling path not observed or mismatched node budget."
    report["allocation_rows"]=[line.strip() for line in text.splitlines()
        if "model buffer size" in line or "Failed to allocate pinned memory" in line or
           "model buffer" in line.lower() or "offloaded" in line.lower() or
           "offloading" in line.lower() or "compute buffer size" in line.lower() or
           "KV buffer size" in line][:80]
    report["weight_local_allocation_rows"]=[dict(bytes=int(n),device_local=int(d),host_visible=int(h)) for n,d,h in
        re.findall(r"roots scoped weight allocation: bytes=(\d+) device_local=([01]) host_visible=([01])",text)]
    report["weight_local_allocation_bytes"]=sum(row["bytes"] for row in report["weight_local_allocation_rows"])
    report["weight_local_only_observed"]=bool(report["weight_local_allocation_rows"] and
        all(row["device_local"] and not row["host_visible"] for row in report["weight_local_allocation_rows"]) and
        report.get("device_local_observed") and
        report["weight_local_allocation_bytes"]>=report.get("device_local_gpu_bytes",0)>0)
    if a.weight_local_only and not report["weight_local_only_observed"]:
        report["fast_observed"]=False
        report["weight_local_only_warning"]="Scoped weight allocation not qualified; rebuild and inspect actual allocation/publication logs."
    report["offloaded_layer_rows"]=re.findall(r"offloaded\s+(\d+)/(\d+)\s+layers to GPU",text)
    report["cpu_striped_rows"]=re.findall(r"WDS Vulkan RootsMap CPU: ([^\r\n]+)",text)
    report["cpu_striped_bytes"]=sum(int(n) for n in re.findall(r"WDS Vulkan RootsMap CPU: bytes=(\d+)",text))
    if a.striped_cpu and not report["cpu_striped_bytes"]:
        report["cpu_striped_note"]="No plain allocated CPU tensors loaded from stripes; inspect buffer types (Vulkan_Host uses the existing host route)."
    if native and a.gpu_layers!="0" and not a.normal_engine and not report.get("rootsmap_used"):
        report["native_loader_warning"]="Native placement ran without observed striped GPU publication; inspect startup log."
    if a.host_layers and not report["host_stream_observed"]:
        report["diagnostic"]="No async host-weight copy observed. Inspect override, actual buffer and scheduling rows; this does not by itself prove CPU execution."
    report["note"]="Native placement uses llama.cpp ordinary layer execution; no custom repeated FFN weight streaming. CPU/GPU placement must be compared from actual allocation logs. No model readback." if native else "RootsMap GPU startup and optional striped pinned host startup; original GGUF required for metadata. Lookahead and CPU overlap counters count submissions, not measured hardware overlap. Compare tokens and throughput to same-placement baseline. No model readback."
    (folder/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
    print("Report:",folder/"report.json")
    return 0 if report["fast_observed"] and not report.get("error") else 1

if __name__=="__main__":
    raise SystemExit(main())
