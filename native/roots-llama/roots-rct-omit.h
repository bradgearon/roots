#pragma once
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>
inline constexpr int32_t ROOTS_RCT_OMITTED=1<<28;
// ops 1/2 are the existing dense matmul/lookup mask; ops 4 is
// reserved for explicitly declared rank-three routed packed weights.
struct roots_rct_weight_spec {uint64_t rows,cols,bytes;int type;unsigned ops;uint64_t experts=1;};
struct roots_rct_load_range {uint64_t offset,bytes;};
struct roots_rct_deferred_tensor {ggml_tensor* tensor;uint64_t offset,bytes;};
struct roots_rct_omit_state {
    std::map<std::string,roots_rct_weight_spec> weights;
    uint64_t omitted_bytes=0,reserved_bytes=0,skipped_bytes=0,allocations=0,skipped=0;
    const unsigned char* verified_base=nullptr;
    uint64_t verified_bytes=0,verified_read_bytes=0,verified_read_calls=0;
    void* verified_user=nullptr;
    void (*verified_read)(void*,void*,uint64_t,size_t)=nullptr;
    void (*prepare_ranges)(void*,const roots_rct_load_range*,size_t)=nullptr;
    void (*upload_direct)(void*,ggml_backend_t,ggml_tensor*,uint64_t,size_t)=nullptr;
    uint64_t direct_upload_bytes=0;
    // Opt-in: model allocation publishes immutable tensor destinations,
    // while an external worker owns all verified payload reads and uploads.
    bool defer_weights=false;
    std::vector<roots_rct_deferred_tensor> deferred;
    unsigned upload_depth=8;
    uint64_t upload_bytes=8ull*1024*1024;
};
inline bool roots_rct_omitted(const ggml_tensor* t) noexcept {
    while(t){if(t->flags&ROOTS_RCT_OMITTED)return true;t=t->view_src;}return false;
}
extern "C" roots_rct_omit_state* roots_rct_omit_set(roots_rct_omit_state*) noexcept;
extern "C" roots_rct_omit_state* roots_rct_omit_current() noexcept;
extern "C" ggml_backend_buffer_t roots_cuda_rct_reserve(ggml_backend_buffer_type_t,size_t);
extern "C" size_t roots_cuda_weight_vmm_backed(ggml_backend_buffer_t);
extern "C" size_t roots_cuda_weight_vmm_size(ggml_backend_buffer_type_t,size_t);
