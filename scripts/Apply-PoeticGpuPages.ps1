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
    if([regex]::Matches($s,[regex]::Escape($a)).Count -ne 1){throw "Pinned GPU page adapter anchor mismatch: $a"}
    return $s.Replace($a,$b)
}
function Edit-Source([string]$relative,[string]$marker,[scriptblock]$edit){
    $path=Join-Path $Source $relative
    $s=[IO.File]::ReadAllText($path).Replace([string][char]13,'')
    if(!$s.Contains($marker)){
        $updated=& $edit $s
        if(!$updated.Contains($marker)){throw "Missing adapter marker: $relative"}
        [IO.File]::WriteAllText($path,$updated,$utf8)
    }
}
Edit-Source 'src/llama-kv-cache.cpp' '#include "roots-paired-pages.h"' {
    param($s)
    $s=Replace-One $s '#include "roots-kv-pages.h"' ('#include "roots-kv-pages.h"'+[char]10+'#include "roots-paired-pages.h"')
    $s=Replace-One $s 'n_stream == 1 && cr.strm == 0 && this->v_trans &&' 'n_stream == 1 && cr.strm == 0 && this->v_trans != roots_paired_pages::gpu_mode() &&'
    $s=Replace-One $s 'n_stream == 1 && strm == 0 && this->v_trans &&' 'n_stream == 1 && strm == 0 && this->v_trans != roots_paired_pages::gpu_mode() &&'
    $s=Replace-One $s '    // Iterate and write all the keys first, each row is a cell' @'
    if (!roots_slot.empty() && roots_paired_pages::gpu_mode()) {
        for (const auto & layer : layers) {
            const auto il = layer.il;
            roots_paired_pages::export_layer(io, roots_slot, il, layer.k_stream[cr.strm], layer.v_stream[cr.strm],
                hparams.n_embd_k_gqa(il), hparams.n_embd_v_gqa(il), cr.data);
        }
        return;
    }
    // Iterate and write all the keys first, each row is a cell
'@
    $s=Replace-One $s '    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block' @'
    if (!roots_slot.empty() && roots_paired_pages::gpu_mode()) {
        for (const auto & layer : layers) {
            const auto il = layer.il;
            roots_paired_pages::import_layer(io, roots_slot, il, layer.k_stream[strm], layer.v_stream[strm],
                hparams.n_embd_k_gqa(il), hparams.n_embd_v_gqa(il), cells.size(), sinfo.idxs[0]);
        }
        return true;
    }
    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
'@
    $s
}
Edit-Source 'src/llama-graph.cpp' '#include "roots-paired-pages.h"' {
    param($s)
    $s=Replace-One $s '#include "roots-kv-pages.h"' ('#include "roots-kv-pages.h"'+[char]10+'#include "roots-paired-pages.h"')
    $s=Replace-One $s '    if (roots_kv_pages::worker() && roots_kv_pages::has(il)) {' '    if (roots_kv_pages::cpu_worker() && roots_kv_pages::has(il)) {'
    $s=Replace-One $s '        if (roots_kv_pages::worker() && v_trans && v->type == GGML_TYPE_F16 && n_stream == 1 &&' '        if (roots_kv_pages::cpu_worker() && v_trans && v->type == GGML_TYPE_F16 && n_stream == 1 &&'
    $s=Replace-One $s '    const bool use_flash_attn = cparams.flash_attn && kq_b == nullptr;' @'
    const bool use_flash_attn = cparams.flash_attn && kq_b == nullptr;
    if (roots_paired_pages::gpu_worker()) {
        roots_kv_pages::require_layout(use_flash_attn && !v_trans && n_stream == 1 &&
            kq_b == nullptr && sinks == nullptr && v_mla == nullptr && n_kv_max == 0 &&
            hparams.f_max_alibi_bias == 0.0f && !hparams.attn_soft_cap && kq_mask &&
            k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 &&
            (arch == LLM_ARCH_LLAMA || arch == LLM_ARCH_QWEN2 || arch == LLM_ARCH_QWEN3));
        uint32_t scale_bits = 0;
        std::memcpy(&scale_bits, &kq_scale, sizeof(scale_bits));
        ggml_tensor * inputs[] = {q, k, v, kq_mask};
        auto * sparse = ggml_custom_4d(ctx0, GGML_TYPE_F32,
            v->ne[0], q->ne[2], q->ne[1], 1, inputs, 4,
            roots_paired_pages::cpu_forbidden, 1,
            reinterpret_cast<void *>(static_cast<uintptr_t>(scale_bits)));
        cb(sparse, "roots_cuda_kv", il);
        // Select a backend that supports the custom CUDA op, never execute
        // it on the CPU or reconstruct a dense K/V temporary.
        bool assigned = false;
        for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
            auto backend = ggml_backend_sched_get_backend(sched, i);
            if (backend != backend_cpu && ggml_backend_supports_op(backend, sparse)) {
                ggml_backend_sched_set_tensor_backend(sched, sparse, backend);
                assigned = true;
                break;
            }
        }
        roots_kv_pages::require_layout(assigned);
        cur = ggml_reshape_2d(ctx0, sparse, sparse->ne[0]*sparse->ne[1], sparse->ne[2]);
        ggml_build_forward_expand(gf, cur);
        return cur;
    }
'@
    $s
}
Edit-Source 'ggml/src/ggml-cuda/ggml-cuda.cu' '#include "ggml-cuda/roots-kv-cuda.cuh"' {
    param($s)
    $s=Replace-One $s '#include "ggml-cuda/common.cuh"' ('#include "ggml-cuda/common.cuh"'+[char]10+'#include "ggml-cuda/roots-kv-cuda.cuh"')
    $s=Replace-One $s @'
static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    switch (dst->op) {
'@ @'
static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    if (roots_cuda_kv::is_op(dst)) {
        roots_cuda_kv::run(ctx, dst);
        return true;
    }
    switch (dst->op) {
'@
    $s=Replace-One $s @'
    switch (op->op) {
        case GGML_OP_UNARY:
'@ @'
    if (roots_cuda_kv::is_op(op)) return roots_cuda_kv::supports(op);
    switch (op->op) {
        case GGML_OP_UNARY:
'@
    $s
}
Copy-Item (Join-Path $root 'native/lotus-quest/roots-paired-pages.h') (Join-Path $Source 'src/roots-paired-pages.h') -Force
Copy-Item (Join-Path $root 'native/lotus-quest/roots-kv-cuda.cuh') (Join-Path $Source 'ggml/src/ggml-cuda/roots-kv-cuda.cuh') -Force
Write-Host 'Applied pinned native paired K/V and CUDA sparse attention adapter.'
