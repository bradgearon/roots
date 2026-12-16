#pragma once
#include "ggml.h"
#include "ggml-backend.h"
#include "../rax-reference/generic-operation-memo.h"
#include <cuda_runtime_api.h>
// Separate from the replacement-projection hook. Every miss executes
// the original stock MMVQ kernel. Bindings remain valid through graph retirement.
struct roots_stock_memo_binding {
    roots::rax2::generic_memo::View view{};
    unsigned id=0;
};
struct roots_stock_memo_hook {
    void* user=nullptr;
    roots_stock_memo_binding (*bind)(void*,const ggml_tensor*,cudaStream_t) noexcept=nullptr;
};
extern "C" roots_stock_memo_hook* roots_stock_memo_set(roots_stock_memo_hook*) noexcept;
inline constexpr unsigned roots_stock_q6_operation=0x53513631u; // SQ61, stock arithmetic ABI
