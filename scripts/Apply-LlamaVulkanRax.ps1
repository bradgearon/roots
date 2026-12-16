param([Parameter(Mandatory=$true)][string]$SourceDir)
$ErrorActionPreference='Stop'
$source=(Resolve-Path $SourceDir).Path
if ((git -C $source rev-parse HEAD) -ne '8642541b255bfb5dc39cd351a178be09013a55d6' -or $LASTEXITCODE -ne 0){throw 'RAX Vulkan graph requires pinned b11960'}
$root=Split-Path $PSScriptRoot -Parent
$native=Join-Path $root 'native/rax-vulkan-math'
$vk=Join-Path $source 'ggml/src/ggml-vulkan'
$utf8=[Text.UTF8Encoding]::new($false)
function Write-Changed([string]$path,[string]$value){
    if(!(Test-Path -LiteralPath $path) -or [IO.File]::ReadAllText($path) -ne $value){[IO.File]::WriteAllText($path,$value,$utf8)}
}
function One([string]$s,[string]$a,[string]$b){
    $s=$s.Replace([string][char]13,'')
    $a=$a.Replace([string][char]13,'')
    $b=$b.Replace([string][char]13,'')
    if([regex]::Matches($s,[regex]::Escape($a)).Count -ne 1){throw "RAX Vulkan anchor mismatch: $a"}
    return $s.Replace($a,$b)
}
function Update([string]$path,[string]$marker,[scriptblock]$edit){
    $s=[IO.File]::ReadAllText($path).Replace([string][char]13,'')
    if(!$s.Contains($marker)){ $s=& $edit $s; if(!$s.Contains($marker)){throw "Missing marker $marker"}; Write-Changed $path $s }
}
$shaders=Join-Path $vk 'vulkan-shaders'
$projection=[IO.File]::ReadAllText((Join-Path $root 'native/rax-reference/shaders/rax-projection.comp')).Replace([string][char]13,'')
Write-Changed (Join-Path $shaders 'roots_rax_projection.comp') $projection
Write-Changed (Join-Path $shaders 'roots_rax_scalar.comp') ([IO.File]::ReadAllText((Join-Path $native 'scalar.comp')))
$mesh=[IO.File]::ReadAllText((Join-Path $native 'mesh-grouped.comp')).Replace([string][char]13,'')
$mesh=One $mesh 'uint kfmt;uint vfmt;uint krow;uint vrow;uint has_sink;float scale;float softcap;' 'uint kfmt;uint vfmt;uint krow;uint vrow;uint has_sink;float scale;float softcap;uint qhead;uint khead;uint vhead;uint mhead;'
$mesh=One $mesh '(h%p.mh)*p.tokens+t' '(h%p.mh)*p.mhead+t'
$mesh=One $mesh '(first_head+j)*p.dk+d' '(first_head+j)*p.qhead+d'
$mesh=One $mesh '(kv*p.tokens+begin+i)*(p.krow/4u)' 'kv*p.khead+(begin+i)*(p.krow/4u)'
$mesh=One $mesh '(kv*p.tokens+begin+i)*(p.vrow/4u)' 'kv*p.vhead+(begin+i)*(p.vrow/4u)'
Write-Changed (Join-Path $shaders 'roots_rax_mesh.comp') $mesh
$merge=[IO.File]::ReadAllText((Join-Path $native 'merge-parallel.comp')).Replace([string][char]13,'')
$merge=One $merge 'uint kfmt;uint vfmt;uint krow;uint vrow;uint has_sink;float scale;float softcap;' 'uint kfmt;uint vfmt;uint krow;uint vrow;uint has_sink;float scale;float softcap;uint qhead;uint khead;uint vhead;uint mhead;'
Write-Changed (Join-Path $shaders 'roots_rax_merge.comp') $merge
Write-Changed (Join-Path $vk 'roots-rax-live-graph.inc') ([IO.File]::ReadAllText((Join-Path $native 'roots-rax-live-graph.inc')))
Update (Join-Path $shaders 'vulkan-shaders-gen.cpp') 'ROOTS_RAX_GRAPH_SHADERS_V1' {
    param($s)
    One $s 'void process_shaders() {' @'
void process_shaders() {
    // ROOTS_RAX_GRAPH_SHADERS_V1
    string_to_spv("roots_rax_projection","roots_rax_projection.comp",{{"ROOTS_RAX_SUBGROUP","1"},{"ROOTS_RAX_Q6_REUSE","1"}});
    string_to_spv("roots_rax_scalar","roots_rax_scalar.comp",{});
    string_to_spv("roots_rax_mesh","roots_rax_mesh.comp",{});
    string_to_spv("roots_rax_merge","roots_rax_merge.comp",{});
'@
}
Update (Join-Path $vk 'ggml-vulkan-types.h') 'ROOTS_RAX_GRAPH_TYPES_V1' {
    param($s)
    $s=One $s 'struct vk_device_struct {' @'
struct vk_device_struct {
    // ROOTS_RAX_GRAPH_TYPES_V1
    vk_pipeline roots_rax_projection,roots_rax_scalar,roots_rax_mesh,roots_rax_merge;
'@
    One $s 'struct ggml_backend_vk_context {' @'
struct ggml_backend_vk_context {
    uint64_t roots_rax_projection_nodes=0,roots_rax_scalar_nodes=0,roots_rax_mesh_nodes=0,roots_rax_mesh_segments=0;
    uint64_t roots_rax_stock_coopmat2_nodes=0;
'@
}
Update (Join-Path $vk 'ggml-vulkan.cpp') 'ROOTS_RAX_GRAPH_DISPATCH_V1' {
    param($s)
    $s=One $s '    // FA scalar has two SPIR-V modules (MMQ vs non-MMQ); FA cm1 has one. K/V' @'
    // ROOTS_RAX_GRAPH_DISPATCH_V1: these pipeline slots participate in
    // the existing device compile/retirement lifecycle.
    if(device->subgroup_size==32&&device->subgroup_basic&&device->subgroup_arithmetic&&
       device->properties.limits.maxComputeWorkGroupInvocations>=128&&
       device->properties.limits.maxComputeWorkGroupSize[0]>=128){
        ggml_vk_create_pipeline(device,device->roots_rax_projection,"roots_rax_projection",roots_rax_projection_len,roots_rax_projection_data,"main",3,32,{2,1,1},{14u,1u},1,false,true,32);
        ggml_vk_create_pipeline(device,device->roots_rax_scalar,"roots_rax_scalar",roots_rax_scalar_len,roots_rax_scalar_data,"main",2,12,{1,1,1},{},1,false,true,32);
        if(device->properties.limits.maxComputeSharedMemorySize>=16*1024){
            ggml_vk_create_pipeline(device,device->roots_rax_mesh,"roots_rax_mesh",roots_rax_mesh_len,roots_rax_mesh_data,"main",7,76,{1,1,1},{},1,false,true,32);
            ggml_vk_create_pipeline(device,device->roots_rax_merge,"roots_rax_merge",roots_rax_merge_len,roots_rax_merge_data,"main",7,76,{1,1,1},{},1,false,true,32);
        }
    }
    // FA scalar has two SPIR-V modules (MMQ vs non-MMQ); FA cm1 has one. K/V
'@
    $s=One $s 'bool ggml_vk_build_graph(ggml_backend_vk_context * ctx,' @'
bool ggml_backend_buffer_is_vk(ggml_backend_buffer_t buffer);
#include "roots-rax-live-graph.inc"
bool ggml_vk_build_graph(ggml_backend_vk_context * ctx,
'@
    $s=One $s '        ggml_vk_rms_norm(ctx, compute_ctx, cgraph, node_idx, (float *)node->op_params);' @'
        if(!roots_vk_live_scalar(ctx,compute_ctx,node))
            ggml_vk_rms_norm(ctx, compute_ctx, cgraph, node_idx, (float *)node->op_params);
'@
    # Keep any existing BAR paired-Q6 fusion on the fallback branch.
    $next=if($s.Contains("// ROOTS_Q6_PAIR_DISPATCH_V1")){"        if (ctx->num_additional_fused_ops == 1 &&"}else{"        ggml_vk_mul_mat(ctx, compute_ctx, cgraph, node_idx);"}
    $anchor="    case GGML_OP_MUL_MAT:`n"+$next
    $replacement="    case GGML_OP_MUL_MAT:`n        if(roots_vk_live_projection(ctx,compute_ctx,node))break;`n"+$next
    $s=One $s $anchor $replacement
    $s=One $s '        ggml_vk_flash_attn(ctx, compute_ctx, src0, src1, src2, src3, node->src[4], node);' @'
        if(!roots_vk_live_mesh(ctx,compute_ctx,node))
            ggml_vk_flash_attn(ctx, compute_ctx, src0, src1, src2, src3, node->src[4], node);
'@
    $s=One $s '    tuning_params = get_fa_tuning_params(ctx->device, HSK, HSV, N, KV, k_type_eff, v_type_eff, f32acc);' @'
    tuning_params = get_fa_tuning_params(ctx->device, HSK, HSV, N, KV, k_type_eff, v_type_eff, f32acc);
    if(tuning_params.path==FA_COOPMAT2)++ctx->roots_rax_stock_coopmat2_nodes;
'@
    One $s 'void ggml_vk_cleanup(ggml_backend_vk_context * ctx) {' @'
void ggml_vk_cleanup(ggml_backend_vk_context * ctx) {
    if(ctx->roots_rax_projection_nodes||ctx->roots_rax_scalar_nodes||ctx->roots_rax_mesh_nodes||
       (std::getenv("ROOTS_VK_RAX_TRACE")&&ctx->roots_rax_stock_coopmat2_nodes)){
        GGML_LOG_INFO("rax_vk_live_graph projection=%llu scalar=%llu mesh=%llu segments=%llu stock_coopmat2=%llu\n",
            (unsigned long long)ctx->roots_rax_projection_nodes,(unsigned long long)ctx->roots_rax_scalar_nodes,
            (unsigned long long)ctx->roots_rax_mesh_nodes,(unsigned long long)ctx->roots_rax_mesh_segments,
            (unsigned long long)ctx->roots_rax_stock_coopmat2_nodes);
    }
'@
}
# V2: add independent memo pipelines and record owner.
$memo=One $projection 'layout(set=0,binding=2,std430) writeonly buffer Y { float y[]; };' @'
layout(set=0,binding=2,std430) writeonly buffer Y { float y[]; };
layout(set=0,binding=3,std430) buffer Memo { uint memo[]; };
'@
$memo=One $memo '    if(row>=p.rows)return;' @'
    if(row>=p.rows)return;
    uint memo_base=4u+memo[0]*(1u+p.cols+p.rows)+1u+p.cols;
    if(memo[1]!=0u){
        if(subgroupElect())y[p.yb+row]=uintBitsToFloat(memo[memo_base+row]);
        return;
    }
'@
$memo=One $memo @'
    if(subgroupElect())for(uint t=0u;t<TILE;++t)if(tok+t<p.tokens)
        y[p.yb+(tok+t)*p.rows+row]=v[t];
'@ @'
    if(subgroupElect())for(uint t=0u;t<TILE;++t)if(tok+t<p.tokens){
        y[p.yb+(tok+t)*p.rows+row]=v[t];
        memo[memo_base+row]=floatBitsToUint(v[t]);
    }
'@
Write-Changed (Join-Path $shaders 'roots_rax_memo_projection.comp') $memo
Write-Changed (Join-Path $shaders 'roots_rax_memo_check.comp') ([IO.File]::ReadAllText((Join-Path $native 'memo-check.comp')))
Write-Changed (Join-Path $vk 'roots-rax-live-memo.inc') ([IO.File]::ReadAllText((Join-Path $native 'roots-rax-live-memo.inc')))
$sha=[IO.File]::ReadAllText((Join-Path $root 'native/rax-reference/portable-sha256.h'))
$sha=$sha.Replace('std::rotr(', 'roots_rotr32(').Replace('namespace roots::mobile {',"namespace roots::mobile {`ninline uint32_t roots_rotr32(uint32_t x,unsigned n){return (x>>n)|(x<<(32-n));}")
Write-Changed (Join-Path $vk 'roots-rax-memo-sha256.h') $sha
Update (Join-Path $shaders 'vulkan-shaders-gen.cpp') 'ROOTS_RAX_MEMO_SHADERS_V2' {
    param($s)
    One $s '    // ROOTS_RAX_GRAPH_SHADERS_V1' @'
    // ROOTS_RAX_MEMO_SHADERS_V2
    string_to_spv("roots_rax_memo_check","roots_rax_memo_check.comp",{});
    string_to_spv("roots_rax_memo_projection","roots_rax_memo_projection.comp",{{"ROOTS_RAX_SUBGROUP","1"},{"ROOTS_RAX_Q6_REUSE","1"}});
    // ROOTS_RAX_GRAPH_SHADERS_V1
'@
}
Update (Join-Path $vk 'ggml-vulkan-types.h') 'ROOTS_RAX_MEMO_TYPES_V2' {
    param($s)
    $s=One $s '    vk_pipeline roots_rax_projection,roots_rax_scalar,roots_rax_mesh,roots_rax_merge;' @'
    vk_pipeline roots_rax_projection,roots_rax_scalar,roots_rax_mesh,roots_rax_merge;
    vk_pipeline roots_rax_memo_check,roots_rax_memo_projection;
'@
    One $s '    uint64_t roots_rax_stock_coopmat2_nodes=0;' @'
    uint64_t roots_rax_stock_coopmat2_nodes=0;
    // ROOTS_RAX_MEMO_TYPES_V2
    struct roots_memo_record {
        vk_buffer_ref owner;
        uint64_t offset;
        uint32_t rows,cols;
        vk_buffer data;
        std::string path;
    };
    std::vector<roots_memo_record> roots_rax_memo_records;
    uint64_t roots_rax_memo_restored=0;
'@
}
Update (Join-Path $vk 'ggml-vulkan.cpp') 'ROOTS_RAX_MEMO_PIPELINES_V2' {
    param($s)
    $s=One $s '        ggml_vk_create_pipeline(device,device->roots_rax_projection,"roots_rax_projection",roots_rax_projection_len,roots_rax_projection_data,"main",3,32,{2,1,1},{14u,1u},1,false,true,32);' @'
        // ROOTS_RAX_MEMO_PIPELINES_V2
        ggml_vk_create_pipeline(device,device->roots_rax_memo_check,"roots_rax_memo_check",roots_rax_memo_check_len,roots_rax_memo_check_data,"main",2,8,{1,1,1},{},1,false,true,32);
        ggml_vk_create_pipeline(device,device->roots_rax_memo_projection,"roots_rax_memo_projection",roots_rax_memo_projection_len,roots_rax_memo_projection_data,"main",4,32,{2,1,1},{14u,1u},1,false,true,32);
        ggml_vk_create_pipeline(device,device->roots_rax_projection,"roots_rax_projection",roots_rax_projection_len,roots_rax_projection_data,"main",3,32,{2,1,1},{14u,1u},1,false,true,32);
'@
    $anchor="    // discard any unsubmitted command buffers`n    ctx->compute_ctx.reset();`n    // wait for any pending command buffers to finish`n    ggml_vk_synchronize(ctx);"
    One $s $anchor ($anchor+"`n    roots_vk_memo_retire(ctx);")
}
# V3: reserve independent mesh scratch before graph command recording.
Update (Join-Path $vk 'ggml-vulkan-types.h') 'ROOTS_RAX_MESH_SCRATCH_V3' {
    param($s)
    One $s '    uint64_t roots_rax_memo_restored=0;' @'
    uint64_t roots_rax_memo_restored=0;
    // ROOTS_RAX_MESH_SCRATCH_V3
    vk_buffer roots_rax_mesh_scratch;
    bool roots_rax_mesh_scratch_attempted=false;
    uint64_t roots_rax_mesh_scratch_uses=0,roots_rax_mesh_reuse_barriers=0,roots_rax_mesh_merge_barriers=0;
    double roots_rax_mesh_prepare_us=0;
'@
}
Update (Join-Path $vk 'ggml-vulkan.cpp') 'ROOTS_RAX_MESH_SCRATCH_V3' {
    param($s)
    $s=One $s @'
static ggml_status ggml_backend_vk_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    VK_LOG_DEBUG("ggml_backend_vk_graph_compute(" << cgraph->n_nodes << " nodes)");
    ggml_backend_vk_context * ctx = (ggml_backend_vk_context *)backend->context;
'@ @'
static ggml_status ggml_backend_vk_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    VK_LOG_DEBUG("ggml_backend_vk_graph_compute(" << cgraph->n_nodes << " nodes)");
    ggml_backend_vk_context * ctx = (ggml_backend_vk_context *)backend->context;
    // ROOTS_RAX_MESH_SCRATCH_V3
    roots_vk_prepare_mesh_scratch(ctx,cgraph);
'@
    One $s '    roots_vk_memo_retire(ctx);' @'
    roots_vk_memo_retire(ctx);
    if(ctx->roots_rax_mesh_scratch){
        GGML_LOG_INFO("rax_vk_mesh_schedule scratch_uses=%llu reuse_barriers=%llu merge_barriers=%llu scratch_prepare_us=%.3f mid_graph_reallocations=0\n",
            (unsigned long long)ctx->roots_rax_mesh_scratch_uses,
            (unsigned long long)ctx->roots_rax_mesh_reuse_barriers,
            (unsigned long long)ctx->roots_rax_mesh_merge_barriers,ctx->roots_rax_mesh_prepare_us);
        ggml_vk_destroy_buffer(ctx->roots_rax_mesh_scratch);
    }
'@
}
Write-Host 'RAX Vulkan live graph installed; routes remain opt-in.'
