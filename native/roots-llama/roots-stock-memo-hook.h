#pragma once
#include "ggml.h"
#include "ggml-backend.h"
#include "../rax-reference/generic-operation-memo.h"
#include <cuda_runtime_api.h>
// Separate from the replacement-projection hook. Every miss executes
// the original stock MMVQ kernel. Bindings remain valid through graph retirement.
// A session-local exact integer memo for selected 128-weight K blocks.
// The immutable tensor owner supplies separate storage for every tensor.
struct roots_prism_partial_view {
    uint32_t* keys=nullptr;       // [blocks][slots][32] packed Q8 words
    uint32_t* valid=nullptr;      // [blocks][slots]
    uint32_t* state=nullptr;      // [blocks][2]: slot, hit
    int16_t* dots=nullptr;        // [blocks][slots][rows][4]
    uint64_t* counters=nullptr;   // lookups, hits
    const uint32_t* enabled=nullptr;
    unsigned blocks=0,slots=0,rows=0;
};
struct roots_stock_memo_binding {
    roots::rax2::generic_memo::View view{};
    unsigned id=0,op=0;
    roots_prism_partial_view partial{};
};
struct roots_stock_memo_hook {
    void* user=nullptr;
    roots_stock_memo_binding (*bind)(void*,const ggml_tensor*,cudaStream_t) noexcept=nullptr;
};
extern "C" roots_stock_memo_hook* roots_stock_memo_set(roots_stock_memo_hook*) noexcept;
inline constexpr unsigned roots_stock_q6_operation=0x53513631u; // SQ61, stock arithmetic ABI
inline constexpr unsigned roots_stock_ptq_operation=0x50543131u; // PT11, Roots packed kernel ABI
inline constexpr unsigned roots_stock_pq_operation=0x50513231u; // PQ21, Roots packed kernel ABI
inline bool roots_stock_prism_type(ggml_type t) noexcept {
    return unsigned(t)==142||unsigned(t)==143;
}
inline bool roots_stock_memo_type(ggml_type t) noexcept {
    return t==GGML_TYPE_Q6_K||roots_stock_prism_type(t);
}
inline unsigned roots_stock_memo_operation(ggml_type t) noexcept {
    return unsigned(t)==143?roots_stock_ptq_operation:unsigned(t)==142?roots_stock_pq_operation:roots_stock_q6_operation;
}
