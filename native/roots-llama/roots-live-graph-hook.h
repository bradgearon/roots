#pragma once
#include "ggml.h"
#include "ggml-backend.h"
// Private pinned adapter ABI. Callbacks are noexcept and return failure;
// no exceptions cross GGML. The owner keeps the hook alive for a decode.
struct roots_live_graph_hook {
    void* user;
    bool (*check)(void*,ggml_backend_t,ggml_tensor* const*,int,ggml_tensor* const*,int) noexcept;
    int (*window)(void*,ggml_backend_t,ggml_tensor* const*,int) noexcept;
    bool (*prepare)(void*,ggml_backend_t,ggml_tensor* const*,int) noexcept;
    int (*dispatch)(void*,ggml_backend_t,ggml_tensor* const*,int) noexcept; // -1 fail,0 stock,1 native
    bool ordered_only; // native-only graph, no paging, all dispatch uses backend stream
    // Optional diagnostic: called after the stock window is submitted and
    // before another window/split can reuse its buffers. Observer owns any
    // synchronization. Existing hooks leave this null.
    bool (*after_stock)(void*,ggml_backend_t,ggml_tensor* const*,int) noexcept = nullptr;
};
extern "C" roots_live_graph_hook* roots_live_graph_set(roots_live_graph_hook*) noexcept;

// Independent startup-only publication gate. The decoder's existing native
// compressed dispatch remains responsible for omitted weights.
struct roots_stream_graph_hook {
    void* user;
    bool (*wait_input)(void*,const ggml_tensor*) noexcept;
    int (*limit)(void*,ggml_tensor* const*,int) noexcept;
    bool (*completed)(void*,ggml_backend_t,ggml_tensor* const*,int) noexcept;
};
extern "C" roots_stream_graph_hook* roots_stream_graph_set(roots_stream_graph_hook*) noexcept;
