param([Parameter(Mandatory=$true)][string]$Source)
$ErrorActionPreference='Stop'
$Source=(Resolve-Path $Source).Path
$root=Split-Path $PSScriptRoot -Parent
$head=git -C $Source rev-parse HEAD
$tag=git -C $Source rev-parse --verify 'refs/tags/b11960^{commit}'
if($LASTEXITCODE -ne 0 -or $head -ne $tag){throw 'Use exactly llama.cpp b11960.'}
$utf8=[Text.UTF8Encoding]::new($false)
function Replace-One([string]$s,[string]$a,[string]$b){
    # PowerShell here-strings inherit the script's checkout line endings.
    # Match and insert against LF-normalized upstream source on every platform.
    $s=$s.Replace([string][char]13,'')
    $a=$a.Replace([string][char]13,'')
    $b=$b.Replace([string][char]13,'')
    if([regex]::Matches($s,[regex]::Escape($a)).Count -ne 1){throw "Pinned page adapter anchor mismatch: $a"}
    return $s.Replace($a,$b)
}
function Edit-Source([string]$relative,[string]$marker,[scriptblock]$edit){
    $path=Join-Path $Source $relative
    $s=[IO.File]::ReadAllText($path).Replace([string][char]13,'')
    if(!$s.Contains($marker)){
        if($relative -ne 'src/llama-graph.cpp'){
            git -C $Source diff --quiet HEAD -- $relative
            if($LASTEXITCODE -ne 0){throw "Refusing to modify dirty upstream file $relative"}
        }
        $updated=& $edit $s
        if(!$updated.Contains($marker)){throw "Missing adapter marker: $relative"}
        [IO.File]::WriteAllText($path,$updated,$utf8)
    }
}
Edit-Source 'src/llama-io.h' 'roots_page_path' {
    param($s)
    $s=$s.Replace('    virtual size_t n_bytes() = 0;', '    virtual std::string roots_page_path() const { return {}; }'+[char]10+'    virtual size_t n_bytes() = 0;')
    if([regex]::Matches($s,'virtual std::string roots_page_path').Count -ne 2){throw 'IO interface anchors'}
    $s
}
Edit-Source 'src/llama-context.cpp' '#include "roots-kv-pages.h"' {
    param($s)
    $s=Replace-One $s '#include "llama-context.h"' ('#include "llama-context.h"'+[char]10+'#include "roots-kv-pages.h"')
    foreach($kind in @('write','read')){
        $a="    llama_io_$($kind)_file(llama_file * f) : file(f) {}"
        $b=@"
    llama_io_$($kind)_file(llama_file * f, const char * path = nullptr) : file(f), roots_path(path ? path : "") {}
    std::string roots_page_path() const override {
        return roots_kv_pages::slot_path(roots_path) ? roots_path : std::string{};
    }
private:
    std::string roots_path;
public:
"@
        $s=Replace-One $s $a $b
    }
    $s=Replace-One $s '        llama_io_read_file io(&file);' @'
        if (roots_kv_pages::slot_path(filepath)) roots_kv_pages::reset();
        llama_io_read_file io(&file, filepath);
'@
    $s=Replace-One $s @'
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);
'@ @'
    llama_io_write_file io(&file, filepath);
    state_seq_write_data(io, seq_id, 0);
'@
    $s
}
Edit-Source 'src/llama-kv-cache.cpp' '#include "roots-kv-pages.h"' {
    param($s)
    $s=Replace-One $s '#include "llama-kv-cache.h"' ('#include "llama-kv-cache.h"'+[char]10+'#include "roots-kv-pages.h"')
    $s=Replace-One $s '            const auto idx = sinfo.idxs[s][ii];' @'
            const auto idx = sinfo.idxs[s][ii];
            if (roots_kv_pages::worker()) roots_kv_pages::check_write(idx);
'@
    $s=Replace-One $s '    const uint32_t v_trans = this->v_trans ? 1 : 0;' @'
    const auto roots_slot = io.roots_page_path();
    if (!roots_slot.empty()) {
        roots_kv_pages::require_layout(n_stream == 1 && cr.strm == 0 && this->v_trans &&
            !other && swa_type == LLAMA_SWA_TYPE_NONE && !n_rot_v && !n_rot_k &&
            cells.size() <= 4096 &&
            (model.arch == LLM_ARCH_LLAMA || model.arch == LLM_ARCH_QWEN2 || model.arch == LLM_ARCH_QWEN3));
        llama_pos expected = 0;
        for (const auto & range : cr.data) {
            for (uint32_t i = range.first; i < range.second; ++i) {
                roots_kv_pages::require_layout(cells.pos_get(i) == expected++);
            }
        }
    }
    const uint32_t v_trans = this->v_trans ? 1 : 0;
'@
    $s=Replace-One $s '            // For each row, we get the element values of each cell' @'
            if (!roots_slot.empty()) {
                roots_kv_pages::require_layout(v->type == GGML_TYPE_F16 && il < 256);
                const uint32_t marker = roots_kv_pages::magic;
                io.write(&marker, sizeof(marker));
                roots_kv_pages::export_layer(roots_slot, il, v, n_embd_v_gqa, kv_size, cr.data);
                continue;
            }
            // For each row, we get the element values of each cell
'@
    $s=Replace-One $s '    // batch the scatter reads per contiguous run of destination indices' @'
    const auto roots_slot = io.roots_page_path();
    if (!roots_slot.empty()) {
        roots_kv_pages::require_layout(n_stream == 1 && strm == 0 && this->v_trans &&
            !other && swa_type == LLAMA_SWA_TYPE_NONE && !n_rot_v && !n_rot_k &&
            cells.size() <= 4096 && sinfo.n_stream() == 1 &&
            sinfo.idxs[0].size() == cell_count &&
            (model.arch == LLM_ARCH_LLAMA || model.arch == LLM_ARCH_QWEN2 || model.arch == LLM_ARCH_QWEN3));
        for (uint32_t i = 0; i < cell_count; ++i) {
            roots_kv_pages::require_layout(cells.pos_get(sinfo.idxs[0][i]) == llama_pos(i));
        }
    }
    // batch the scatter reads per contiguous run of destination indices
'@
    $s=Replace-One $s @'
            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                for (const auto & r : runs) {
'@ @'
            if (!roots_slot.empty()) {
                uint32_t marker = 0;
                io.read(&marker, sizeof(marker));
                roots_kv_pages::require_layout(marker == roots_kv_pages::magic && v->type == GGML_TYPE_F16 && il < 256);
                roots_kv_pages::import_layer(roots_slot, il, v, n_embd_v_gqa, cells.size(), sinfo.idxs[0]);
                continue;
            }
            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                for (const auto & r : runs) {
'@
    $s
}
Edit-Source 'src/llama-graph.cpp' '#include "roots-kv-pages.h"' {
    param($s)
    if(!$s.Contains('#include "roots-quest-ggml.h"')){throw 'Apply Quest adapter first.'}
    $s=Replace-One $s '#include "roots-quest-ggml.h"' ('#include "roots-quest-ggml.h"'+[char]10+'#include "roots-kv-pages.h"')
    $s=Replace-One $s '    const bool use_flash_attn = cparams.flash_attn && kq_b == nullptr;' @'
    const bool use_flash_attn = cparams.flash_attn && kq_b == nullptr;
    if (roots_kv_pages::worker() && roots_kv_pages::has(il)) {
        roots_kv_pages::require_layout(!use_flash_attn && v_trans && v->type == GGML_TYPE_F16 && n_stream == 1 &&
            kq_b == nullptr && sinks == nullptr && v_mla == nullptr && n_kv_max == 0);
    }
'@
    $s=Replace-One $s '        ggml_tensor * kqv = ggml_mul_mat(ctx0, v, kq);' @'
        // Keep the graph node even before the first restore: cached graph
        // shapes must not bypass the dynamically installed page registry.
        if (roots_kv_pages::worker() && v_trans && v->type == GGML_TYPE_F16 && n_stream == 1 &&
                (arch == LLM_ARCH_LLAMA || arch == LLM_ARCH_QWEN2 || arch == LLM_ARCH_QWEN3)) {
            auto * resident = ggml_cont(ctx0, v);
            ggml_tensor * inputs[] = { resident, kq };
            auto * hydrated = ggml_custom_4d(ctx0, GGML_TYPE_F16,
                resident->ne[0], resident->ne[1], resident->ne[2], resident->ne[3],
                inputs, 2, roots_kv_pages::value_node, 1,
                reinterpret_cast<void *>(static_cast<uintptr_t>(il)));
            ggml_backend_sched_set_tensor_backend(sched, hydrated, backend_cpu);
            cb(hydrated, "roots_paged_v", il);
            v = hydrated;
        }
        ggml_tensor * kqv = ggml_mul_mat(ctx0, v, kq);
'@
    $s
}
Copy-Item (Join-Path $root 'native/lotus-quest/roots-kv-pages.h') (Join-Path $Source 'src/roots-kv-pages.h') -Force
Write-Host 'Applied pinned native Roots V-page adapter.'
