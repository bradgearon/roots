# Generate a replacement translation unit, leaving the pinned checkout clean.
set(original "${ROOTS_LLAMA_SOURCE}/ggml/src/ggml-cuda/ggml-cuda.cu")
file(READ "${original}" source)
set(old [=[    ~ggml_backend_cuda_buffer_context() {
        CUDA_CHECK(cudaFree(dev_ptr));
    }]=])
set(new [=[    size_t roots_reserved=0;
    roots_weight_pool* roots_pool=nullptr;
    CUmemGenericAllocationHandle roots_handle{};
    bool roots_mapped=false;
    bool roots_omitted=false;
    roots_kv_vmm_buffer* roots_kv=nullptr;

    ~ggml_backend_cuda_buffer_context() {
        if(roots_kv){
            roots_kv_vmm_release(roots_kv);
        }else if(roots_reserved){
            ggml_cuda_set_device(device);
            if(roots_mapped){
                CU_CHECK(cuMemUnmap(reinterpret_cast<CUdeviceptr>(dev_ptr),roots_reserved));
                if(roots_pool)roots_weight_pool_discard(roots_pool,roots_handle,roots_reserved);
            }
            CU_CHECK(cuMemAddressFree(reinterpret_cast<CUdeviceptr>(dev_ptr),roots_reserved));
        }else{
            CUDA_CHECK(cudaFree(dev_ptr));
        }
    }]=])
string(FIND "${source}" "${old}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "Pinned CUDA buffer destructor changed")
endif()
string(REPLACE "${old}" "${new}" source "${source}")
# Forward declarations must follow CUDA headers, before buffer context.
set(marker "struct ggml_backend_cuda_buffer_context {")
string(FIND "${source}" "${marker}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "Pinned CUDA buffer context changed")
endif()
string(REPLACE "${marker}" "struct roots_weight_pool;\nstatic void roots_weight_pool_discard(roots_weight_pool*, CUmemGenericAllocationHandle, size_t);\nstruct roots_kv_vmm_buffer;\nstatic void roots_kv_vmm_release(roots_kv_vmm_buffer*);\nstatic bool roots_kv_vmm_register(roots_kv_vmm_buffer*, const ggml_tensor*);\nstatic bool roots_kv_vmm_clear(roots_kv_vmm_buffer*, uint8_t);\nstatic ggml_backend_buffer_t roots_kv_vmm_try_alloc(ggml_backend_buffer_type_t,size_t);\n${marker}" source "${source}")
# Native RAX is optional and only intercepts unfused single-node dispatch
# on CUDA0 stream zero. Stock fusion and existing graph capture remain.
set(rax_old [=[static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    switch (dst->op) {]=])
set(rax_new [=[#include "roots-rax-backend-hook.h"
#include "roots-rax-attention.inc"
#include "roots-sampling-top-k.inc"
static thread_local bool roots_batch_active = false;
extern "C" bool roots_rax_batch_set(bool enabled) noexcept {
    const bool old=roots_batch_active;roots_batch_active=enabled;return old;
}
extern "C" bool roots_rax_batch_active() noexcept {return roots_batch_active;}
static thread_local roots_rax_backend_hook* roots_rax_current = nullptr;
static thread_local roots_bridge_backend_hook* roots_bridge_current = nullptr;
static thread_local bool roots_bridge_serial = false;
extern "C" roots_bridge_backend_hook* roots_bridge_backend_set(roots_bridge_backend_hook* next) noexcept {
    auto* old = roots_bridge_current;
    roots_bridge_current = next;
    roots_bridge_serial = false;
    return old;
}
extern "C" roots_rax_backend_hook* roots_rax_backend_set(roots_rax_backend_hook* next) noexcept {
    auto* old = roots_rax_current;
    roots_rax_current = next;
    return old;
}
static bool roots_cuda_compute_forward_impl(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst);
static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    auto* observer = roots_bridge_current;
    const bool observe = observer && roots_bridge_serial &&
        ctx.device == 0 && ctx.curr_stream_no == 0;
    if (observe) observer->before(observer->user, ggml_backend_cuda_buffer_type(ctx.device), dst, ctx.stream());
    const bool ok = roots_cuda_compute_forward_impl(ctx, dst);
    if (observe) observer->after(observer->user, dst, ctx.stream(), ok);
    return ok;
}
static bool roots_cuda_compute_forward_impl(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (dst->op == GGML_OP_TOP_K && roots_sampling_cuda::submit(ctx,dst)) return true;
#endif
    if (roots_rax_attention_enabled() && dst->op == GGML_OP_FLASH_ATTN_EXT) {
        if (roots_rax_attention_submit(ctx, dst)) return true;
    }
    if (roots_rax_current && ctx.device == 0 && ctx.curr_stream_no == 0 && (dst->op == GGML_OP_MUL_MAT || dst->op == GGML_OP_MUL_MAT_ID)) {
        const int rc = roots_rax_current->submit(roots_rax_current->user,
            ggml_backend_cuda_buffer_type(ctx.device), dst, ctx.stream());
        if (rc == 2) {
            if (!roots_rax_current->after_shadow) return false;
            ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
            return roots_rax_current->after_shadow(roots_rax_current->user, dst, ctx.stream());
        }
        if (rc != 0) return rc > 0;
    }
    switch (dst->op) {]=])
string(FIND "${source}" "${rax_old}" rax_found)
if(rax_found EQUAL -1)
  message(FATAL_ERROR "Pinned CUDA forward dispatch anchor changed")
endif()
string(REPLACE "${rax_old}" "${rax_new}" source "${source}")
# Every node, including a skipped or fused node, invalidates the
# previous native scratch provenance unless explicitly renewed.
set(rax_node_old [=[                prev_i = i;

                if (ggml_cuda_is_view_or_noop(node)) {]=])
set(rax_node_new [=[                roots_bridge_serial = !is_concurrent_event_active && cuda_ctx->curr_stream_no == 0;
                if (roots_rax_current && cuda_ctx->device == 0 && roots_rax_current->begin_node) {
                    roots_rax_current->begin_node(roots_rax_current->user, node,
                        !is_concurrent_event_active && cuda_ctx->curr_stream_no == 0,
                        i > 0 && i == prev_i + 1);
                }
                prev_i = i;

                if (ggml_cuda_is_view_or_noop(node)) {]=])
string(FIND "${source}" "${rax_node_old}" rax_node_found)
if(rax_node_found EQUAL -1)
  message(FATAL_ERROR "Pinned CUDA node ordering anchor changed")
endif()
string(REPLACE "${rax_node_old}" "${rax_node_new}" source "${source}")
set(rax_loop_old [=[            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
#ifdef USE_CUDA_GRAPH]=])
set(rax_loop_new [=[            int roots_pair_last = -1;
            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
#ifdef USE_CUDA_GRAPH]=])
string(FIND "${source}" "${rax_loop_old}" rax_loop_found)
if(rax_loop_found EQUAL -1)
  message(FATAL_ERROR "Pinned CUDA graph node loop changed")
endif()
string(REPLACE "${rax_loop_old}" "${rax_loop_new}" source "${source}")
set(rax_fuse_old [=[                int nodes_to_skip = ggml_cuda_try_fuse(cuda_ctx, cgraph, i);]=])
set(rax_fuse_new [=[#ifdef ROOTS_PRISM_NATIVE
                // Do not claim nodes while an observer, native RAX replacement,
                // or concurrent-stream event could depend on per-node dispatch.
                if (!roots_rax_current && !roots_bridge_current &&
                    !is_concurrent_event_active && stream_ctx.concurrent_events.empty() &&
                    cuda_ctx->curr_stream_no == 0) {
                    const int roots_prism_skip = roots_prism_try_group(*cuda_ctx,
                        cgraph->nodes+i,cgraph->n_nodes-i);
                    if (roots_prism_skip > 0) { i += roots_prism_skip; continue; }
                }
#endif
                // Native QKV materializes all producer outputs. The
                // subsequent graph keeps original norm, RoPE, KV update
                // and attention consumers and their stream dependencies.
                if (i > roots_pair_last && roots_rax_current && roots_rax_current->claim_qkv &&
                    cuda_ctx->device == 0 && cuda_ctx->curr_stream_no == 0 && !is_concurrent_event_active &&
                    stream_ctx.concurrent_events.empty() &&
                    node->op == GGML_OP_MUL_MAT && i + 1 < cgraph->n_nodes) {
                    const int consumed=roots_rax_current->claim_qkv(roots_rax_current->user,
                        ggml_backend_cuda_buffer_type(cuda_ctx->device), cgraph->nodes+i,
                        cgraph->n_nodes-i,cuda_ctx->stream());
                    GGML_ASSERT(consumed>=0);
                    if (consumed>=2) { i += consumed-1; continue; }
                }
                bool roots_pair_shadow = false;
                if (i > roots_pair_last && roots_rax_current && roots_rax_current->claim_pair &&
                    cuda_ctx->device == 0 && cuda_ctx->curr_stream_no == 0 && !is_concurrent_event_active &&
                    i + 2 < cgraph->n_nodes && node->op == GGML_OP_MUL_MAT &&
                    cgraph->nodes[i+1]->op == GGML_OP_MUL_MAT && cgraph->nodes[i+2]->op == GGML_OP_GLU &&
                    ggml_cuda_can_fuse(cgraph, i, {GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU}, {})) {
                    const int claim = roots_rax_current->claim_pair(roots_rax_current->user, ggml_backend_cuda_buffer_type(cuda_ctx->device),
                        node, cgraph->nodes[i+1], cgraph->nodes[i+2], cuda_ctx->stream());
                    if (claim == 2) { i += 2; continue; }
                    if (claim == 1) roots_pair_last = i + 1;
                    roots_pair_shadow = claim == 3;
                }
                int nodes_to_skip = (i <= roots_pair_last || roots_batch_active) ? 0 : ggml_cuda_try_fuse(cuda_ctx, cgraph, i);
                if (roots_pair_shadow && roots_rax_current->after_pair_shadow) {
                    roots_rax_current->after_pair_shadow(roots_rax_current->user, cgraph->nodes[i+2],
                        nodes_to_skip, cuda_ctx->stream());
                }]=])
string(FIND "${source}" "${rax_fuse_old}" rax_fuse_found)
if(rax_fuse_found EQUAL -1)
  message(FATAL_ERROR "Pinned CUDA fusion dispatch changed")
endif()
string(REPLACE "${rax_fuse_old}" "${rax_fuse_new}" source "${source}")
# Existing graph instances may contain the generic kernels. At a safe
# graph boundary, reset warmup for every graph in this backend context.
# The subsequent normal warmup recaptures qualified executable dispatch.
set(rax_graph_old [=[    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    if (graph->is_enabled()) {
        const bool graph_compatible = ggml_cuda_graph_check_compability(cgraph);]=])
set(rax_graph_new [=[    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    const bool bridge_direct = roots_bridge_current && cuda_ctx->device == 0;
    const bool rax_direct = bridge_direct || (roots_rax_current && cuda_ctx->device == 0 &&
        roots_rax_current->needs_direct && roots_rax_current->needs_direct(roots_rax_current->user));
    if (rax_direct) {
        for (auto & item : cuda_ctx->cuda_graphs) item.second->warmup_complete = false;
    }
    const bool mesh_memo_direct = roots_mesh_memo.records && roots_mesh_memo.enabled &&
        roots_mesh_memo.device == cuda_ctx->device;
    if (!rax_direct && !mesh_memo_direct && graph->is_enabled()) {
        const bool graph_compatible = ggml_cuda_graph_check_compability(cgraph);]=])
string(FIND "${source}" "${rax_graph_old}" rax_graph_found)
if(rax_graph_found EQUAL -1)
  message(FATAL_ERROR "Pinned CUDA graph compute anchor changed")
endif()
string(REPLACE "${rax_graph_old}" "${rax_graph_new}" source "${source}")

# The thread-local opt-in is scoped to llama_kv_cache's own allocation.
# Ordinary CUDA buffers never enter this physical backing path.
set(kv_alloc_old [=[    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);]=])
set(kv_alloc_new [=[    if (auto * kv = roots_kv_vmm_try_alloc(buft, size)) return kv;
    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);]=])
set(kv_init_old [=[    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {]=])
set(kv_init_new [=[    if (ctx->roots_kv) {
        return roots_kv_vmm_register(ctx->roots_kv, tensor) ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {]=])
set(kv_clear_old [=[    CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));]=])
set(kv_clear_new [=[    if (roots_kv_vmm_clear(ctx->roots_kv, value)) return;
    CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));]=])
foreach(anchor IN ITEMS kv_alloc kv_init kv_clear)
  string(FIND "${source}" "${${anchor}_old}" found)
  if(found EQUAL -1)
    message(FATAL_ERROR "Pinned CUDA KV VMM anchor changed: ${anchor}")
  endif()
  string(REPLACE "${${anchor}_old}" "${${anchor}_new}" source "${source}")
endforeach()
string(APPEND source "\n#include <new>\n#include \"roots-weight-vmm.inc\"\n#include \"roots-kv-vmm.inc\"\n")
include("${CMAKE_CURRENT_LIST_DIR}/cuda-generated-dependencies.cmake")
roots_cuda_generated_dependency_stamp(source
  "${CMAKE_CURRENT_LIST_DIR}/roots-weight-vmm.inc"
  "${CMAKE_CURRENT_LIST_DIR}/roots-kv-vmm.inc"
  "${CMAKE_CURRENT_LIST_DIR}/roots-kv-vmm.h"
  "${CMAKE_CURRENT_LIST_DIR}/roots-rax-backend-hook.h"
  "${CMAKE_CURRENT_LIST_DIR}/roots-rax-attention.inc"
  "${CMAKE_CURRENT_LIST_DIR}/roots-sampling-top-k.inc"
  "${CMAKE_CURRENT_LIST_DIR}/roots-rax-attention-hook.h"
  "${CMAKE_CURRENT_LIST_DIR}/../rax-reference/kv-row-directory.h"
  "${CMAKE_CURRENT_LIST_DIR}/../rax-reference/attention-evaluation.h"
  "${CMAKE_CURRENT_LIST_DIR}/../rax-reference/attention-evaluation.cuh"
  "${CMAKE_CURRENT_LIST_DIR}/../rax-reference/kv-mesh.cuh"
  "${CMAKE_CURRENT_LIST_DIR}/../rax-reference/kv-mesh-tma.cuh"
  "${CMAKE_CURRENT_LIST_DIR}/../rax-reference/kv-mesh-memo.cuh"
  "${CMAKE_CURRENT_LIST_DIR}/../rax-reference/kv-mesh-memo-record.h")
set(generated "${CMAKE_CURRENT_BINARY_DIR}/roots-weight-ggml-cuda.cu")
file(WRITE "${generated}.tmp" "${source}")
configure_file("${generated}.tmp" "${generated}" COPYONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${original}")
set_source_files_properties("${original}" TARGET_DIRECTORY ggml-cuda PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(ggml-cuda PRIVATE "${generated}")
# The generated CUDA backend includes the same CCCL TMA headers as the
# standalone mesh qualification. Apply the host flag to CUDA sources.
if(MSVC AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
  target_compile_options(ggml-cuda PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>")
endif()
target_include_directories(ggml-cuda PRIVATE "${ROOTS_LLAMA_SOURCE}/ggml/src/ggml-cuda" "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_definitions(roots-llama PRIVATE ROOTS_LLAMA_WEIGHT_VMM=1)

include("${CMAKE_CURRENT_LIST_DIR}/stock-memo.cmake")
