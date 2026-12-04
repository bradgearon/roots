#!/usr/bin/env bash
# Actual patched llama-server inference with a pinned tiny GGUF. The local
# broker stands in for Axon; the managed wire tests independently check its
# framing and integrity. No external model server or production model needed.
set -euo pipefail
engine=$(realpath "$1")
model=$(realpath "$2")
tmp=$(mktemp -d)
owner_pid='' worker_pid='' broker_pid=''
cleanup(){
    for pid in "$broker_pid" "$worker_pid" "$owner_pid"; do
        if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; fi
    done
    if [[ ${failed:-1} == 1 ]]; then
        cat "$tmp"/*.log 2>/dev/null || true
    fi
    rm -rf "$tmp"
}
trap cleanup EXIT
mkdir "$tmp/owner" "$tmp/worker"
post(){
    curl -fsS --max-time 120 -H 'Content-Type: application/json' -X POST "http://127.0.0.1:$1/$2" -d "$3"
}
wait_server(){
    for _ in $(seq 1 300); do
        if curl -fsS --max-time 1 "http://127.0.0.1:$1/health" >/dev/null 2>&1; then return; fi
        sleep .1
    done
    echo "Server did not become ready" >&2; return 1
}
gpu_mode=false
if [[ ${3:-} == --gpu ]]; then gpu_mode=true; fi
start(){
    local role="$1" flash=off layers=0
    local -a extra=()
    if $gpu_mode; then
        role="$role-gpu"; flash=on; layers=all
        extra=(--device CUDA0 --split-mode none --main-gpu 0 --fit off --no-warmup)
    fi
    ROOTS_KV_PAGE_MODE="$role" ROOTS_QUEST_PAGES="$2" ROOTS_KV_PAGE_DIR="$4/state-${6:-2}.bin.pages" \
      GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_GRAPH_OPT=0 "$engine" -m "$model" --host 127.0.0.1 --port "$3" \
      -c 512 -np 1 -ngl "$layers" -t 2 --cache-type-k f16 --cache-type-v f16 --flash-attn "$flash" \
      --no-context-shift --cache-reuse 0 --cache-ram 0 --spec-type none "${extra[@]}" \
      --slots --slot-save-path "$4/" --no-webui >"$5" 2>&1 &
    started=$!
}
start owner 0 18349 "$tmp/owner" "$tmp/owner.log"; owner_pid=$started
wait_server 18349
text=$(printf 'Once upon a time, the small fox went to the garden and found a little star. %.0s' $(seq 1 10))
tokens=$(post 18349 tokenize "$(jq -n --arg content "$text" '{content:$content,add_special:true}')"|jq -c '.tokens')
[[ $(jq 'length' <<<"$tokens") -gt 80 && $(jq 'length' <<<"$tokens") -lt 480 ]]
prefill=$(jq -n --argjson prompt "$tokens" '{prompt:$prompt,id_slot:0,n_predict:0,cache_prompt:true,temperature:0,stream:false,seed:731}')
generate=$(jq -n --argjson prompt "$tokens" '{prompt:$prompt,id_slot:0,n_predict:4,cache_prompt:true,temperature:0,stream:false,seed:731,return_tokens:true}')
post 18349 completion "$prefill" >"$tmp/prefill.json"
post 18349 'slots/0?action=save' '{"filename":"state-2.bin"}' >"$tmp/save.json"
[[ -s "$tmp/owner/state-2.bin" && -d "$tmp/owner/state-2.bin.pages" ]]
total=$(find "$tmp/owner/state-2.bin.pages" -name '*.bin' | wc -l)
[[ "$total" -gt 4 ]]
post 18349 completion "$generate" >"$tmp/baseline.json"
[[ $(jq -r '.timings.predicted_n' "$tmp/baseline.json") -gt 0 ]]
for budget in 0 2; do
    rm -rf "$tmp/worker"
    mkdir -p "$tmp/worker/state-2.bin.pages"
    cp "$tmp/owner/state-2.bin" "$tmp/worker/state-2.bin"
    start worker "$budget" 18350 "$tmp/worker" "$tmp/worker-$budget.log"; worker_pid=$started
    wait_server 18350
    (
        shopt -s nullglob
        while kill -0 "$worker_pid" 2>/dev/null; do
            for req in "$tmp/worker/state-2.bin.pages/"*.req "$tmp/worker/state-2.bin.pages/"*.pre; do
                name=$(basename "${req%.*}").bin
                dst="$tmp/worker/state-2.bin.pages/$name"
                cp "$tmp/owner/state-2.bin.pages/$name" "$dst.tmp"
                mv "$dst.tmp" "$dst"
                rm -f "$req"
            done
            sleep .002
        done
    ) &
    broker_pid=$!
    post 18350 'slots/0?action=restore' '{"filename":"state-2.bin"}' >"$tmp/restore-$budget.json"
    initial=$(find "$tmp/worker/state-2.bin.pages" -name '*.bin' | wc -l)
    [[ "$initial" -gt 0 && "$initial" -lt "$total" ]]
    post 18350 completion "$generate" >"$tmp/result-$budget.json"
    final=$(find "$tmp/worker/state-2.bin.pages" -name '*.bin' | wc -l)
    [[ "$final" -gt "$initial" ]]
    [[ $(jq -r '.timings.cache_n' "$tmp/result-$budget.json") -ge $(($(jq length <<<"$tokens")-1)) ]]
    if [[ "$budget" == 0 ]]; then
        diff <(jq -c '.tokens' "$tmp/baseline.json") <(jq -c '.tokens' "$tmp/result-$budget.json")
        diff <(jq -c '.content' "$tmp/baseline.json") <(jq -c '.content' "$tmp/result-$budget.json")
    else
        [[ "$final" -lt "$total" ]]
        grep -q 'roots-quest-v1 active pages=' "$tmp/worker-$budget.log"
    fi
    if $gpu_mode; then grep -q 'roots-kv-cuda-v1 uploads=' "$tmp/worker-$budget.log"; fi
    echo "Native paging gpu=$gpu_mode budget=$budget: initial=$initial final=$final inventory=$total"
    kill "$worker_pid"; wait "$worker_pid" || true; worker_pid=''
    kill "$broker_pid" 2>/dev/null || true; wait "$broker_pid" || true; broker_pid=''
done
# Phone-created Lotus on a single node: one native worker pre-fills,
# exports its numerical pages, restores the same slot, then answers.
# No other process or fake network page traffic is required.
kill "$owner_pid"; wait "$owner_pid" || true; owner_pid=''
rm -rf "$tmp/worker";mkdir "$tmp/worker"
start worker 2 18350 "$tmp/worker" "$tmp/local-paging.log" 1; worker_pid=$started
wait_server 18350
post 18350 completion "$prefill" >"$tmp/local-prefill.json"
post 18350 'slots/0?action=save' '{"filename":"state-1.bin"}' >"$tmp/local-save.json"
[[ -s "$tmp/worker/state-1.bin" && -d "$tmp/worker/state-1.bin.pages" ]]
post 18350 'slots/0?action=restore' '{"filename":"state-1.bin"}' >"$tmp/local-restore.json"
post 18350 completion "$generate" >"$tmp/local-result.json"
[[ $(jq -r '.timings.cache_n' "$tmp/local-result.json") -ge $(($(jq length <<<"$tokens")-1)) ]]
[[ $(jq -r '.timings.predicted_n' "$tmp/local-result.json") -gt 0 ]]
grep -q 'roots-quest-v1 active pages=' "$tmp/local-paging.log"
if $gpu_mode; then grep -q 'roots-kv-cuda-v1 uploads=' "$tmp/local-paging.log"; fi
echo "Single-node native save, restore and selective inference passed (gpu=$gpu_mode)"
failed=0
