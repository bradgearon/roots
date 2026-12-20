# Optional Roots-owned packed ternary backend on the same pinned engine.
# Never edit the user's upstream checkout. Stage its tracked files in the
# build tree, then apply narrowly anchored changes to the pinned source.
if(NOT ROOTS_LLAMA_CUDA OR NOT ROOTS_LLAMA_VMM OR NOT ROOTS_LLAMA_LIVE_GRAPH)
  message(FATAL_ERROR "ROOTS_LLAMA_PRISM_NATIVE requires CUDA, VMM and live graph")
endif()
set(prism_clean_source "${ROOTS_LLAMA_SOURCE}")
set(prism_stage "${CMAKE_CURRENT_BINARY_DIR}/roots-prism-upstream")
if(NOT EXISTS "${prism_stage}/.roots-source-${upstream}")
  file(MAKE_DIRECTORY "${prism_stage}")
  execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${prism_clean_source}" archive --format=tar
    -o "${CMAKE_CURRENT_BINARY_DIR}/roots-prism-upstream.tar" "${upstream}"
    RESULT_VARIABLE prism_archive_status)
  if(NOT prism_archive_status EQUAL 0)
    message(FATAL_ERROR "Could not stage pinned GGML source for Roots Prism adapter")
  endif()
  file(ARCHIVE_EXTRACT INPUT "${CMAKE_CURRENT_BINARY_DIR}/roots-prism-upstream.tar" DESTINATION "${prism_stage}")
  file(REMOVE "${CMAKE_CURRENT_BINARY_DIR}/roots-prism-upstream.tar")
  file(WRITE "${prism_stage}/.roots-source-${upstream}" "${upstream}\n")
endif()

function(prism_replace var old new)
  string(FIND "${${var}}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "Roots Prism adapter anchor changed: ${old}")
  endif()
  string(REPLACE "${old}" "${new}" patched "${${var}}")
  set(${var} "${patched}" PARENT_SCOPE)
endfunction()
function(prism_publish rel content)
  set(dst "${prism_stage}/${rel}")
  file(WRITE "${dst}.roots-tmp" "${content}")
  configure_file("${dst}.roots-tmp" "${dst}" COPYONLY)
  file(REMOVE "${dst}.roots-tmp")
endfunction()

# Keep on-disk type IDs intact. Unknown/reserved IDs remain invalid:
# their zero-block traits cause GGUF to reject them.
file(READ "${prism_clean_source}/ggml/include/ggml.h" h)
prism_replace(h "        GGML_TYPE_COUNT   = 43," [=[        GGML_TYPE_ROOTS_PQ2_0 = 142,
        GGML_TYPE_ROOTS_PTQ1_0 = 143,
        GGML_TYPE_COUNT = 144,]=])
prism_publish("ggml/include/ggml.h" "${h}")

configure_file("${CMAKE_CURRENT_LIST_DIR}/roots-prism-weights.h"
  "${prism_stage}/ggml/src/roots-prism-weights.h" COPYONLY)
file(READ "${prism_clean_source}/ggml/src/ggml.c" c)
prism_replace(c [=[static const struct ggml_type_traits type_traits[GGML_TYPE_COUNT] = {]=]
[=[#include "roots-prism-weights.h"
static const struct ggml_type_traits type_traits[GGML_TYPE_COUNT] = {
    [GGML_TYPE_ROOTS_PQ2_0] = {
        .type_name = "pq2_0", .blck_size = 128, .type_size = 34,
        .is_quantized = true, .to_float = roots_pq2_to_float,
    },
    [GGML_TYPE_ROOTS_PTQ1_0] = {
        .type_name = "ptq1_0", .blck_size = 128, .type_size = 28,
        .is_quantized = true, .to_float = roots_ptq1_to_float,
    },]=])
prism_publish("ggml/src/ggml.c" "${c}")

file(READ "${prism_clean_source}/ggml/src/ggml-cpu/ggml-cpu.c" cpu)
prism_replace(cpu [=[static const struct ggml_type_traits_cpu type_traits_cpu[GGML_TYPE_COUNT] = {]=]
[=[#include "../roots-prism-weights.h"
static const struct ggml_type_traits_cpu type_traits_cpu[GGML_TYPE_COUNT] = {
    [GGML_TYPE_ROOTS_PQ2_0] = {
        .vec_dot = roots_pq2_dot, .vec_dot_type = GGML_TYPE_F32, .nrows = 1,
    },
    [GGML_TYPE_ROOTS_PTQ1_0] = {
        .vec_dot = roots_ptq1_dot, .vec_dot_type = GGML_TYPE_F32, .nrows = 1,
    },]=])
prism_publish("ggml/src/ggml-cpu/ggml-cpu.c" "${cpu}")

file(READ "${prism_clean_source}/ggml/src/ggml-cpu/ops.cpp" ops)
prism_replace(ops [=[void ggml_compute_forward_get_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {]=]
[=[void ggml_compute_forward_get_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_ROOTS_PQ2_0:
        case GGML_TYPE_ROOTS_PTQ1_0:]=])
prism_publish("ggml/src/ggml-cpu/ops.cpp" "${ops}")

file(READ "${prism_clean_source}/ggml/src/ggml-quants.c" quants)
prism_replace(quants [=[bool ggml_validate_row_data(enum ggml_type type, const void * data, size_t nbytes) {]=]
[=[bool ggml_validate_row_data(enum ggml_type type, const void * data, size_t nbytes) {
    if (type == GGML_TYPE_ROOTS_PTQ1_0 || type == GGML_TYPE_ROOTS_PQ2_0) {
        const size_t bytes = type == GGML_TYPE_ROOTS_PTQ1_0 ? 28 : 34;
        const size_t scale = type == GGML_TYPE_ROOTS_PTQ1_0 ? 26 : 0;
        if (nbytes % bytes) return false;
        const uint8_t * p = (const uint8_t *) data;
        for (size_t i = 0; i < nbytes; i += bytes) {
            if ((p[i+scale+1] & 0x7c) == 0x7c) return false;
        }
        return true;
    }]=])
prism_publish("ggml/src/ggml-quants.c" "${quants}")

# The existing Roots VMM generator consumes this source next. Do not
# disturb its graph hooks, stock attention, or memory allocation anchors.
file(READ "${prism_clean_source}/ggml/src/ggml-cuda/ggml-cuda.cu" cuda)
prism_replace(cuda [=[static bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {]=]
[=[static bool roots_prism_type(enum ggml_type t) {
    return t == GGML_TYPE_ROOTS_PTQ1_0 || t == GGML_TYPE_ROOTS_PQ2_0;
}
static bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    if (roots_prism_type(tensor->src[0]->type)) return false;]=])
prism_replace(cuda [=[static void ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {]=]
[=[int roots_prism_try_group(ggml_backend_cuda_context&,ggml_tensor* const*,int);
bool roots_prism_matrix_shape(const ggml_tensor*,const ggml_tensor*,const ggml_tensor*);
bool roots_prism_mul_mat(ggml_backend_cuda_context&,const ggml_tensor*,const ggml_tensor*,ggml_tensor*);
bool roots_prism_rows_shape(const ggml_tensor*);
bool roots_prism_get_rows(ggml_backend_cuda_context&,ggml_tensor*);
static void ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (roots_prism_type(src0->type)) {
        GGML_ASSERT(roots_prism_mul_mat(ctx,src0,src1,dst));
        return;
    }]=])
prism_replace(cuda [=[        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);]=]
[=[        case GGML_OP_GET_ROWS:
            if (roots_prism_type(dst->src[0]->type)) {
                GGML_ASSERT(roots_prism_get_rows(ctx,dst));
                break;
            }
            ggml_cuda_op_get_rows(ctx, dst);]=])
prism_replace(cuda [=[                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (a->nb[0] != ggml_element_size(a)]=]
[=[                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (roots_prism_type(a->type))
                    return op->op == GGML_OP_MUL_MAT && roots_prism_matrix_shape(a,b,op);
                if (a->nb[0] != ggml_element_size(a)]=])
prism_replace(cuda [=[        case GGML_OP_GET_ROWS:
            {
                switch (op->src[0]->type) {]=]
[=[        case GGML_OP_GET_ROWS:
            {
                if (roots_prism_type(op->src[0]->type)) return roots_prism_rows_shape(op);
                switch (op->src[0]->type) {]=])
prism_replace(cuda [=[static int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {]=]
[=[static int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const auto* roots_node=cgraph->nodes[i];
    if (roots_node->src[0] && roots_prism_type(roots_node->src[0]->type)) return 0;]=])
prism_publish("ggml/src/ggml-cuda/ggml-cuda.cu" "${cuda}")

# For native Prism only, avoid unsupported dense replacement and GPU
# fusion routes. A separate RAX cache wraps this exact kernel arithmetic.
set(ROOTS_LLAMA_SOURCE "${prism_stage}")
add_compile_definitions(ROOTS_PRISM_NATIVE=1)
message(STATUS "Roots Prism adapter: native packed types 142/143 on pinned engine ${upstream}")
