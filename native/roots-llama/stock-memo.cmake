# Generate the pinned stock MMVQ translation unit without editing upstream.
set(stock_original "${ROOTS_LLAMA_SOURCE}/ggml/src/ggml-cuda/mmvq.cu")
file(READ "${stock_original}" stock_source)
set(stock_old_0 [=[#include "vecdotq.cuh"]=])
set(stock_new_0 [=[#include "vecdotq.cuh"
#include "roots-stock-memo.inc"]=])
string(FIND "${stock_source}" "${stock_old_0}" stock_found)
if(stock_found EQUAL -1)
  message(FATAL_ERROR "Pinned stock MMVQ memo anchor 0 changed")
endif()
string(REPLACE "${stock_old_0}" "${stock_new_0}" stock_source "${stock_source}")

set(stock_old_1 [=[template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false>
__launch_bounds__]=])
set(stock_new_1 [=[template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false, bool roots_guarded = false>
__launch_bounds__]=])
string(FIND "${stock_source}" "${stock_old_1}" stock_found)
if(stock_found EQUAL -1)
  message(FATAL_ERROR "Pinned stock MMVQ memo anchor 1 changed")
endif()
string(REPLACE "${stock_old_1}" "${stock_new_1}" stock_source "${stock_source}")

set(stock_old_2 [=[        const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;]=])
set(stock_new_2 [=[        const uint32_t ids_stride, const uint32_t* roots_memo_state) {
    // Uniform per CTA, ordered by the same CUDA stream. The unguarded
    // specialization retains the original arithmetic.
    if constexpr (roots_guarded) {
        if (roots_memo_state[0]) return;
    }
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;]=])
string(FIND "${stock_source}" "${stock_old_2}" stock_found)
if(stock_found EQUAL -1)
  message(FATAL_ERROR "Pinned stock MMVQ memo anchor 2 changed")
endif()
string(REPLACE "${stock_old_2}" "${stock_new_2}" stock_source "${stock_source}")

set(stock_old_3 [=[                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");]=])
set(stock_new_3 [=[                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, static_cast<const uint32_t*>(nullptr));
            return;
        }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");]=])
string(FIND "${stock_source}" "${stock_old_3}" stock_found)
if(stock_found EQUAL -1)
  message(FATAL_ERROR "Pinned stock MMVQ memo anchor 3 changed")
endif()
string(REPLACE "${stock_old_3}" "${stock_new_3}" stock_source "${stock_source}")

set(stock_old_4 [=[    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters>, launch_params,
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);]=])
set(stock_new_4 [=[    if constexpr (type == GGML_TYPE_Q6_K && c_ncols_dst == 1) {
        if (roots_stock_memo_state) {
            GGML_ASSERT(!ids && !has_fusion);
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters, true>, launch_params,
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, roots_stock_memo_state);
            return;
        }
    }
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters>, launch_params,
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, static_cast<const uint32_t*>(nullptr));]=])
string(FIND "${stock_source}" "${stock_old_4}" stock_found)
if(stock_found EQUAL -1)
  message(FATAL_ERROR "Pinned stock MMVQ memo anchor 4 changed")
endif()
string(REPLACE "${stock_old_4}" "${stock_new_4}" stock_source "${stock_source}")

set(stock_old_5 [=[    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1]=])
set(stock_new_5 [=[    // Only the direct, unfused, immutable Q6_K single-vector path.
    // Lookup, original stock kernel, and save are one ordered stream.
    const auto roots_binding = roots_stock_memo_begin(ctx, src0, src1, ids, dst, fusion != nullptr);
    roots_stock_memo_scope roots_scope(roots_binding.view.state);
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1]=])
string(FIND "${stock_source}" "${stock_old_5}" stock_found)
if(stock_found EQUAL -1)
  message(FATAL_ERROR "Pinned stock MMVQ memo anchor 5 changed")
endif()
string(REPLACE "${stock_old_5}" "${stock_new_5}" stock_source "${stock_source}")

set(stock_old_6 [=[        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
}

void ggml_cuda_op_mul_mat_vec_q(]=])
set(stock_new_6 [=[        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
    roots_stock_memo_finish(roots_binding, src1, dst, stream);
}

void ggml_cuda_op_mul_mat_vec_q(]=])
string(FIND "${stock_source}" "${stock_old_6}" stock_found)
if(stock_found EQUAL -1)
  message(FATAL_ERROR "Pinned stock MMVQ memo anchor 6 changed")
endif()
string(REPLACE "${stock_old_6}" "${stock_new_6}" stock_source "${stock_source}")
if(ROOTS_LLAMA_PRISM_NATIVE)
  string(APPEND stock_source "\n#include \"roots-prism-cuda.inc\"\n")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_LIST_DIR}/roots-prism-cuda.inc")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/cuda-generated-dependencies.cmake")
roots_cuda_generated_dependency_stamp(stock_source
  "${CMAKE_CURRENT_LIST_DIR}/roots-stock-memo.inc"
  "${CMAKE_CURRENT_LIST_DIR}/roots-stock-memo-hook.h"
  "${CMAKE_CURRENT_LIST_DIR}/roots-prism-cuda.inc"
  "${CMAKE_CURRENT_LIST_DIR}/../rax-reference/generic-operation-memo.cuh"
  "${CMAKE_CURRENT_LIST_DIR}/../rax-reference/generic-operation-memo.h"
  "${CMAKE_CURRENT_LIST_DIR}/../rax-reference/operation-memo-layout.h")
set(stock_generated "${CMAKE_CURRENT_BINARY_DIR}/roots-stock-mmvq.cu")
file(WRITE "${stock_generated}.tmp" "${stock_source}")
configure_file("${stock_generated}.tmp" "${stock_generated}" COPYONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${stock_original}")
set_source_files_properties("${stock_original}" TARGET_DIRECTORY ggml-cuda PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(ggml-cuda PRIVATE "${stock_generated}")
