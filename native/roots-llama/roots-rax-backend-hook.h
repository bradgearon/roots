#pragma once
#include "ggml.h"
#include "ggml-backend.h"
#include <cuda_runtime_api.h>

// Optional native projection adapter called from the pinned CUDA node
// evaluator after stock fusion has had first refusal. A callback must
// be capture-safe and own all referenced device allocations until the
// CUDA backend/context and its captured graphs have been retired.
struct roots_rax_backend_hook {
    void* user;
    int (*submit)(void*,ggml_backend_buffer_type_t,ggml_tensor*,cudaStream_t) noexcept;
    // At a graph boundary, allow direct execution for new executable qualification.
    bool (*needs_direct)(void*) noexcept=nullptr;
    // Diagnostic only: submit returns 2 after writing a disjoint shadow.
    // Execute the original stock projection, then compare on the same stream.
    bool (*after_shadow)(void*,ggml_tensor*,cudaStream_t) noexcept=nullptr;
    void (*begin_node)(void*,ggml_tensor*,bool,bool) noexcept=nullptr;
    // 1: separate native projections; 2: native fused group; 3: shadow
    // group, run stock fusion and report the real authoritative output.
    int (*claim_pair)(void*,ggml_backend_buffer_type_t,ggml_tensor*,ggml_tensor*,ggml_tensor*,cudaStream_t) noexcept=nullptr;
    void (*after_pair_shadow)(void*,ggml_tensor*,int,cudaStream_t) noexcept=nullptr;
    // Consecutive Q/K/V producers, each output remains graph-visible.
    // Return consumed node count, zero for stock, -1 on launch failure.
    int (*claim_qkv)(void*,ggml_backend_buffer_type_t,ggml_tensor* const*,int,cudaStream_t) noexcept=nullptr;
};
extern "C" roots_rax_backend_hook* roots_rax_backend_set(roots_rax_backend_hook*) noexcept;


// Read-only observer of actual unfused CUDA node dispatch. Never claims
// operations or changes scheduler window boundaries.
struct roots_bridge_backend_hook {
    void* user;
    void (*before)(void*,ggml_backend_buffer_type_t,ggml_tensor*,cudaStream_t) noexcept;
    void (*after)(void*,ggml_tensor*,cudaStream_t,bool) noexcept;
};
extern "C" roots_bridge_backend_hook* roots_bridge_backend_set(roots_bridge_backend_hook*) noexcept;

extern "C" bool roots_rax_batch_set(bool enabled) noexcept;
extern "C" bool roots_rax_batch_active() noexcept;
struct roots_rax_batch_scope {
    bool previous;
    explicit roots_rax_batch_scope(bool enabled):previous(roots_rax_batch_set(enabled)){}
    ~roots_rax_batch_scope(){roots_rax_batch_set(previous);}
    roots_rax_batch_scope(const roots_rax_batch_scope&)=delete;
};
