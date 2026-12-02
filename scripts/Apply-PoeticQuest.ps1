param([Parameter(Mandatory=$true)][string]$Source)
$ErrorActionPreference='Stop'
$Source=(Resolve-Path $Source).Path
$root=Split-Path $PSScriptRoot -Parent
$head=git -C $Source rev-parse HEAD
if($LASTEXITCODE -ne 0){throw 'Source must be a git checkout.'}
$tag=git -C $Source rev-parse --verify 'refs/tags/b11960^{commit}'
if($LASTEXITCODE -ne 0 -or $head -ne $tag){throw 'Use exactly the llama.cpp b11960 tag.'}
$graph=Join-Path $Source 'src/llama-graph.cpp'
$original=[IO.File]::ReadAllText($graph)
$marker='#include "roots-quest-ggml.h"'
if(!$original.Contains($marker)){
    git -C $Source diff --quiet HEAD -- src/llama-graph.cpp
    if($LASTEXITCODE -ne 0){throw 'Refusing to patch an already modified attention graph.'}
    $include='#include "llama-graph.h"'
    $anchor='        kq = ggml_soft_max_ext(ctx0, kq, kq_mask, kq_scale, hparams.f_max_alibi_bias);'
    if([regex]::Matches($original,[regex]::Escape($include)).Count -ne 1 -or
       [regex]::Matches($original,[regex]::Escape($anchor)).Count -ne 1){throw 'Pinned attention anchors do not match.'}
    $patch=@'
        // Roots Quest reference: actual per-head Q/K extrema, causal pages.
        // One-token causal decode only, no unsupported bias or MLA path.
        // The dense KQ/V matmuls remain; this is a correctness experiment,
        // not a fused sparse CUDA kernel or a memory-bandwidth claim.
        bool roots_quest_applied = false;
        if (roots_quest::configured_budget() && cparams.causal_attn &&
                q->ne[1] == 1 && n_stream == 1 && kq_mask &&
                kq_b == nullptr && sinks == nullptr && v_mla == nullptr &&
                n_kv_max == 0 && hparams.f_max_alibi_bias == 0.0f &&
                kq_mask->ne[0] == k->ne[1] && kq_mask->ne[2] == 1 && kq_mask->ne[3] == 1 &&
                q->ne[0] == k->ne[0] && k->ne[2] > 0 && q->ne[2] % k->ne[2] == 0 &&
                q->ne[0] <= 4096 && k->ne[1] <= 4096) {
            ggml_tensor * inputs[] = {
                ggml_cont(ctx0, ggml_cast(ctx0, q, GGML_TYPE_F32)),
                ggml_cont(ctx0, ggml_cast(ctx0, k, GGML_TYPE_F32)),
                ggml_cont(ctx0, ggml_cast(ctx0, kq_mask, GGML_TYPE_F32)),
            };
            auto * selected = ggml_custom_4d(ctx0, GGML_TYPE_F32,
                k->ne[1], 1, q->ne[2], 1, inputs, 3, roots_quest::mask_node, 1, nullptr);
            ggml_backend_sched_set_tensor_backend(sched, selected, backend_cpu);
            cb(selected, "roots_quest_mask", il);
            kq_mask = selected;
            roots_quest_applied = true;
        }
        kq = ggml_soft_max_ext(ctx0, kq, kq_mask, kq_scale, hparams.f_max_alibi_bias);
        if (roots_quest_applied) {
            ggml_backend_sched_set_tensor_backend(sched, kq, backend_cpu);
        }
'@
    $patched=$original.Replace($include,$include+[Environment]::NewLine+$marker).Replace($anchor,$patch)
    [IO.File]::WriteAllText($graph,$patched,[Text.UTF8Encoding]::new($false))
}
foreach($name in @('roots-quest.h','roots-quest-ggml.h')){
    Copy-Item (Join-Path $root "native/lotus-quest/$name") (Join-Path $Source "src/$name") -Force
}
Write-Host 'Applied pinned Roots Quest reference attention adapter.'
