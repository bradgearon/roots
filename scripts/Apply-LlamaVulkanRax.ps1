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
# V4: optional owned small input updates; count native host fences for
# both stock and RAX, independently of the queue-input experiment.
Write-Changed (Join-Path $vk 'roots-rax-queued-input.inc') ([IO.File]::ReadAllText((Join-Path $native 'roots-rax-queued-input.inc')))
Update (Join-Path $vk 'ggml-vulkan-types.h') 'ROOTS_RAX_QUEUE_INPUT_V4' {
    param($s)
    One $s '    double roots_rax_mesh_prepare_us=0;' @'
    double roots_rax_mesh_prepare_us=0;
    // ROOTS_RAX_QUEUE_INPUT_V4
    uint64_t roots_rax_input_updates=0,roots_rax_input_bytes=0;
    uint64_t roots_rax_input_pending=0,roots_rax_input_pending_bytes=0;
    uint64_t roots_rax_fence_waits=0,roots_rax_fence_wait_us=0;
    uint64_t roots_rax_upload_fallbacks=0,roots_rax_readback_fallbacks=0;
'@
}
Update (Join-Path $vk 'ggml-vulkan.cpp') 'ROOTS_RAX_QUEUE_INPUT_V4' {
    param($s)
    $s=One $s '#include "ggml-vulkan-common.h"' ('#include "ggml-vulkan-common.h"'+[char]10+'#include <chrono>')
    $s=One $s 'void ggml_vk_wait_for_fence(ggml_backend_vk_context * ctx) {' @'
void ggml_vk_wait_for_fence(ggml_backend_vk_context * ctx) {
    // ROOTS_RAX_QUEUE_INPUT_V4
    const auto roots_wait_start=std::chrono::steady_clock::now();
    ++ctx->roots_rax_fence_waits;
'@
    $s=One $s @'
    ctx->device->device.resetFences({ ctx->fence });
}

static bool ggml_vk_strip_decode_vector
'@ @'
    ctx->device->device.resetFences({ ctx->fence });
    ctx->roots_rax_fence_wait_us+=uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now()-roots_wait_start).count());
}

static bool ggml_vk_strip_decode_vector
'@
    $s=One $s 'void ggml_vk_graph_cleanup(ggml_backend_vk_context * ctx) {' @'
void ggml_vk_graph_cleanup(ggml_backend_vk_context * ctx) {
    // This cleanup follows a completed backend synchronization.
    ctx->roots_rax_input_pending=ctx->roots_rax_input_pending_bytes=0;
'@
    $upload=@'
    bool ret = ggml_vk_buffer_write_2d_async(cpy_ctx, buf, dst_offset, data, stride_data, stride_tensor, size, n_copies);

    if (!ret) {
'@
    $s=One $s $upload ($upload+[char]10+'        ++ctx->roots_rax_upload_fallbacks;')
    $download=@'
    bool ret = ggml_vk_buffer_read_2d_async(compute_ctx, buf, src_offset, data, stride_tensor, stride_data, size, n_copies);

    if (!ret) {
'@
    $s=One $s $download ($download+[char]10+'        ++ctx->roots_rax_readback_fallbacks;')
    $s=One $s 'static const struct ggml_backend_reg_i ggml_backend_vk_reg_i = {' @'
#include "roots-rax-queued-input.inc"
static const struct ggml_backend_reg_i ggml_backend_vk_reg_i = {
'@
    $s=One $s '    /* .get_proc_address = */ NULL,' '    /* .get_proc_address = */ roots_vk_reg_get_proc_address,'
    One $s '    roots_vk_memo_retire(ctx);' @'
    roots_vk_memo_retire(ctx);
    if(std::getenv("ROOTS_VK_RAX_TRACE")){
        GGML_LOG_INFO("rax_vk_queue fence_waits=%llu fence_wait_ms=%.3f upload_fallbacks=%llu readback_fallbacks=%llu input_updates=%llu input_bytes=%llu\n",
            (unsigned long long)ctx->roots_rax_fence_waits,ctx->roots_rax_fence_wait_us/1000.0,
            (unsigned long long)ctx->roots_rax_upload_fallbacks,(unsigned long long)ctx->roots_rax_readback_fallbacks,
            (unsigned long long)ctx->roots_rax_input_updates,(unsigned long long)ctx->roots_rax_input_bytes);
    }
'@
}
# Keep the scheduler independent of Vulkan at link time. Query the owner
# backend for an optional extension. Only a single GPU split, one copy,
# and CPU-owned user inputs can use it; otherwise preserve all old waits.
Update (Join-Path $source 'ggml/src/ggml-backend.cpp') 'ROOTS_RAX_QUEUE_INPUT_V4' {
    param($s)
    $s=One $s 'static void ggml_backend_sched_copy_input(ggml_backend_sched_t sched, struct ggml_backend_sched_split * split, struct ggml_tensor * input) {' @'
static bool ggml_roots_queued_inputs(ggml_backend_sched_t sched,struct ggml_backend_sched_split* split){
    // ROOTS_RAX_QUEUE_INPUT_V4
    static const bool enabled=[](){
        const char* v=getenv("ROOTS_VK_RAX_ASYNC_INPUT");return v&&strcmp(v,"1")==0;
    }();
    if(!enabled||sched->n_backends!=2||sched->n_copies!=1||sched->callback_eval||
        ggml_backend_dev_type(ggml_backend_get_device(sched->backends[split->backend_id]))!=GGML_BACKEND_DEVICE_TYPE_GPU)return false;
    int gpu_splits=0;
    for(int i=0;i<sched->n_splits;++i){
        if(sched->splits[i].backend_id==split->backend_id)++gpu_splits;
        else if(i>0)return false; // optional CPU prefix, never interleaved CPU work
    }
    if(gpu_splits!=1)return false;
    // No GPU graph operand may borrow mutable host storage directly.
    // All user inputs must enter through copies owned by the GPU.
    for(int i=0;i<split->graph.n_nodes;++i){
        const auto* n=split->graph.nodes[i];
        for(int j=0;j<GGML_MAX_SRC;++j){
            const auto* t=n->src[j];
            if(t&&t->buffer&&ggml_backend_buffer_is_host(t->buffer)&&
                ggml_backend_buffer_get_usage(t->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS)return false;
        }
    }
    return true;
}
static void ggml_backend_sched_copy_input(ggml_backend_sched_t sched, struct ggml_backend_sched_split * split, struct ggml_tensor * input,bool roots_queue_input) {
'@
    $s=One $s @'
    if (input->flags & GGML_TENSOR_FLAG_INPUT) {
        // inputs from the user must be copied immediately to prevent the user overwriting the data before the copy is done
'@ @'
    if (input->flags & GGML_TENSOR_FLAG_INPUT) {
        if(roots_queue_input&&input_backend&&
           ggml_backend_dev_type(ggml_backend_get_device(input_backend))==GGML_BACKEND_DEVICE_TYPE_CPU){
            using queue_fn=bool(*)(ggml_backend_t,const ggml_tensor*,ggml_tensor*);
            auto* dev=ggml_backend_get_device(split_backend);
            auto* reg=dev?ggml_backend_dev_backend_reg(dev):nullptr;
            auto fn=reg?reinterpret_cast<queue_fn>(ggml_backend_reg_get_proc_address(reg,"roots_vk_queue_input")):nullptr;
            if(fn&&fn(split_backend,input,input_cpy))return;
        }
        // inputs from the user must be copied immediately to prevent the user overwriting the data before the copy is done
'@
    $s=One $s '        // copy the input tensors to the split backend' @'
        const bool roots_queue_input=ggml_roots_queued_inputs(sched,split);
        // copy the input tensors to the split backend
'@
    $s=$s.Replace('ggml_backend_sched_copy_input(sched, split, split->inputs[input_id]);','ggml_backend_sched_copy_input(sched, split, split->inputs[input_id],roots_queue_input);')
    if([regex]::Matches($s,'ggml_backend_sched_copy_input\(sched, split, split->inputs\[input_id\],roots_queue_input\);').Count -ne 2){throw 'scheduler copy anchors'}
    $s
}
Write-Host 'RAX Vulkan live graph installed; routes remain opt-in.'
