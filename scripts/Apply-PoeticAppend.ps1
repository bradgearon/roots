param([Parameter(Mandatory=$true)][string]$Source)
$ErrorActionPreference='Stop'
$Source=(Resolve-Path $Source).Path
$head=git -C $Source rev-parse HEAD
$tag=git -C $Source rev-parse --verify 'refs/tags/b11960^{commit}'
if($LASTEXITCODE -ne 0 -or $head -ne $tag){throw 'Use exactly llama.cpp b11960.'}
$utf8=[Text.UTF8Encoding]::new($false)
function Replace-One([string]$s,[string]$a,[string]$b){
    $s=$s.Replace([string][char]13,'')
    $a=$a.Replace([string][char]13,'')
    $b=$b.Replace([string][char]13,'')
    if([regex]::Matches($s,[regex]::Escape($a)).Count -ne 1){throw "Pinned append adapter anchor mismatch: $a"}
    return $s.Replace($a,$b)
}
function Edit-Source([string]$relative,[string]$marker,[scriptblock]$edit){
    $path=Join-Path $Source $relative
    $s=[IO.File]::ReadAllText($path).Replace([string][char]13,'')
    if(!$s.Contains($marker)){
        $updated=& $edit $s
        if(!$updated.Contains($marker)){throw "Missing append adapter marker: $relative"}
        [IO.File]::WriteAllText($path,$updated,$utf8)
    }
}
Edit-Source 'tools/server/server-task.h' 'roots_append_count' {
    param($s)
    Replace-One $s @'
    task_params   params;
    server_tokens tokens;
'@ @'
    task_params   params;
    server_tokens tokens;
    // Roots native append. The HTTP task carries ONLY new token IDs.
    // Resolve the existing prefix on the scheduler thread.
    int32_t roots_append_count = 0;
    std::string roots_append_tag;
'@
}
Edit-Source 'tools/server/server-context.cpp' 'roots-kv-append-v1' {
    param($s)
    $s=Replace-One $s '#include <cinttypes>' ('#include <cinttypes>'+[char]10+'#include <cstdlib>'+[char]10+'#include <cstdint>')
    $s=Replace-One $s '    bool process_single_task(server_task && task, bool is_yielding) {' @'
    // roots-kv-append-v1: identity tag is a stale-state guard, not a
    // cryptographic authorization mechanism. The private server's API key
    // and the host's SHA-256 checkpoint verification remain authoritative.
    static std::string roots_token_tag(const llama_tokens & tokens) {
        uint64_t h = UINT64_C(14695981039346656037);
        for (auto token : tokens) {
            uint32_t u = static_cast<uint32_t>(token);
            for (int i = 0; i < 4; ++i) {
                h ^= (u >> (i * 8)) & 255u;
                h *= UINT64_C(1099511628211);
            }
        }
        return std::to_string(h);
    }

    bool process_single_task(server_task && task, bool is_yielding) {
'@
    $s=Replace-One $s '                    server_slot * slot = get_available_slot(task);' @'
                    server_slot * slot = task.roots_append_count > 0
                        ? get_slot_by_id(task.id_slot) : get_available_slot(task);
                    if (task.roots_append_count > 0 && slot == nullptr) {
                        send_error(task, "Roots append slot unavailable", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
'@
    $s=Replace-One $s @'
                    if (task.is_parent()) {
                        // try getting free slots for all child tasks
'@ @'
                    if (task.roots_append_count > 0) {
                        // Check the real idle slot after scheduling, before
                        // changing any token or KV state.
                        if (slot->prompt.tokens.has_mtmd || task.tokens.has_mtmd) {
                            send_error(task, "Roots append requires text-only tokens", ERROR_TYPE_INVALID_REQUEST);
                            break;
                        }
                        const auto prefix = slot->prompt.tokens.get_text_tokens();
                        const auto suffix = task.tokens.get_text_tokens();
                        const auto count = task.roots_append_count;
                        const auto memory = llama_get_memory(ctx_tgt);
                        if (slot->prompt.tokens.size() != size_t(count) || prefix.size() != size_t(count) ||
                            roots_token_tag(prefix) != task.roots_append_tag ||
                            (suffix.empty() && task.params.n_predict <= 0) ||
                            params_base.ctx_shift || !task.params.cache_prompt || task.params.n_cache_reuse != 0 ||
                            !task.params.lora.empty() || !params_base.lora_adapters.empty() ||
                            task.params.n_predict < 0 ||
                            size_t(count) + suffix.size() + size_t(task.params.n_predict) >= size_t(slot->n_ctx) ||
                            llama_memory_seq_pos_min(memory, slot->id) != 0 ||
                            llama_memory_seq_pos_max(memory, slot->id) != count - 1) {
                            send_error(task, "Roots append prefix, memory, or context mismatch", ERROR_TYPE_INVALID_REQUEST);
                            break;
                        }
                        task.tokens = slot->prompt.tokens.clone();
                        task.tokens.insert(suffix);
                    }

                    if (task.is_parent()) {
                        // try getting free slots for all child tasks
'@
    $s=Replace-One $s @'
                        slot.stats.n_prompt_cached    = n_past;
'@ @'
                        // An append must never silently fall back to a full
                        // prefill (which can overwrite protected sparse rows).
                        // For generation with an empty suffix, llama.cpp
                        // re-evaluates the final token to obtain logits.
                        if (slot.task->roots_append_count > 0 &&
                            n_past != slot.task->roots_append_count -
                                (slot.task->n_tokens() == slot.task->roots_append_count ? 1 : 0)) {
                            send_error(slot, "Roots append lost its verified cached prefix", ERROR_TYPE_INVALID_REQUEST);
                            slot.release();
                            return;
                        }
                        slot.stats.n_prompt_cached    = n_past;
'@
    $s=Replace-One $s @'
        const auto & prompt = data.at("prompt");
        // TODO: this log can become very long
'@ @'
        const auto & prompt = data.at("prompt");
        const bool roots_append = data.contains("roots_append");
        if (roots_append) {
            const char * enabled = std::getenv("ROOTS_KV_APPEND");
            if (!enabled || std::string(enabled) != "1" ||
                type != SERVER_TASK_TYPE_COMPLETION || res_type != TASK_RESPONSE_TYPE_NONE ||
                params.n_parallel != 1 || ctx_server.mctx != nullptr ||
                !data.at("roots_append").is_object() || !prompt.is_array() || prompt.size() > 4096 ||
                !json_value(data, "cache_prompt", true) || json_value(data, "stream", false) ||
                json_value(data, "id_slot", -1) != 0 ||
                !std::all_of(prompt.begin(), prompt.end(), [](const json & t){return t.is_number_integer() && t.get<int64_t>() >= 0 && t.get<int64_t>() <= INT32_MAX;})) {
                throw std::runtime_error("Roots append requires the private single-slot text API and integer suffix tokens");
            }
        }
        // TODO: this log can become very long
'@
    $s=Replace-One $s @'
        if (res_type != TASK_RESPONSE_TYPE_NONE && ctx_server.mctx != nullptr) {
'@ @'
        if (roots_append) {
            // Do not tokenize the suffix or prepend BOS.
            inputs.emplace_back(prompt.get<llama_tokens>(), false);
        } else if (res_type != TASK_RESPONSE_TYPE_NONE && ctx_server.mctx != nullptr) {
'@
    $s=Replace-One $s @'
            task.id_slot = json_value(data, "id_slot", -1);
            sse_ping_interval = task.params.sse_ping_interval;
'@ @'
            task.id_slot = json_value(data, "id_slot", -1);
            if (roots_append) {
                const auto & append = data.at("roots_append");
                if (!append.at("prefix_tokens").is_number_integer() ||
                    append.at("prefix_tokens").get<int64_t>() <= 0 || append.at("prefix_tokens").get<int64_t>() >= 4096) {
                    throw std::runtime_error("Invalid Roots append prefix length");
                }
                task.roots_append_count = append.at("prefix_tokens").get<int32_t>();
                task.roots_append_tag = append.at("prefix_tag").get<std::string>();
                if (task.roots_append_tag.empty() || task.roots_append_tag.size() > 20 ||
                    !std::all_of(task.roots_append_tag.begin(), task.roots_append_tag.end(), [](char c){return c >= '0' && c <= '9';}) ||
                    task.params.n_cmpl != 1 || task.is_stateless()) {
                    throw std::runtime_error("Invalid Roots append identity or task settings");
                }
            }
            sse_ping_interval = task.params.sse_ping_interval;
'@
    $s=Replace-One $s @'
        { "default_generation_settings", default_generation_settings_for_props },
'@ @'
        { "roots_kv_append_v1", std::getenv("ROOTS_KV_APPEND") != nullptr &&
            std::string(std::getenv("ROOTS_KV_APPEND")) == "1" },
        { "default_generation_settings", default_generation_settings_for_props },
'@
    $s
}
Write-Host 'Applied pinned native suffix-only Roots KV append operation.'
