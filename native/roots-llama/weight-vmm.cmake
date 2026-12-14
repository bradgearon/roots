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

    ~ggml_backend_cuda_buffer_context() {
        if(roots_reserved){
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
string(REPLACE "${marker}" "struct roots_weight_pool;\nstatic void roots_weight_pool_discard(roots_weight_pool*, CUmemGenericAllocationHandle, size_t);\n${marker}" source "${source}")
# Native RAX is optional and only intercepts unfused single-node dispatch
# on CUDA0 stream zero. Stock fusion and existing graph capture remain.
set(rax_old [=[static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    switch (dst->op) {]=])
set(rax_new [=[#include "roots-rax-backend-hook.h"
static thread_local roots_rax_backend_hook* roots_rax_current = nullptr;
extern "C" roots_rax_backend_hook* roots_rax_backend_set(roots_rax_backend_hook* next) noexcept {
    auto* old = roots_rax_current;
    roots_rax_current = next;
    return old;
}
static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    if (roots_rax_current && ctx.device == 0 && ctx.curr_stream_no == 0 && dst->op == GGML_OP_MUL_MAT) {
        const int rc = roots_rax_current->submit(roots_rax_current->user,
            ggml_backend_cuda_buffer_type(ctx.device), dst, ctx.stream());
        if (rc != 0) return rc > 0;
    }
    switch (dst->op) {]=])
string(FIND "${source}" "${rax_old}" rax_found)
if(rax_found EQUAL -1)
  message(FATAL_ERROR "Pinned CUDA forward dispatch anchor changed")
endif()
string(REPLACE "${rax_old}" "${rax_new}" source "${source}")
string(APPEND source "\n#include <new>\n#include \"roots-weight-vmm.inc\"\n")
set(generated "${CMAKE_CURRENT_BINARY_DIR}/roots-weight-ggml-cuda.cu")
file(WRITE "${generated}.tmp" "${source}")
configure_file("${generated}.tmp" "${generated}" COPYONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${original}")
set_source_files_properties("${original}" TARGET_DIRECTORY ggml-cuda PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(ggml-cuda PRIVATE "${generated}")
target_include_directories(ggml-cuda PRIVATE "${ROOTS_LLAMA_SOURCE}/ggml/src/ggml-cuda" "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_definitions(roots-llama PRIVATE ROOTS_LLAMA_WEIGHT_VMM=1)
