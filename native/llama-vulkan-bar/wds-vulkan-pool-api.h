#pragma once
#include "llama.h"
#include <stdint.h>

// Explicit same-thread, same-process allocation reuse session. The caller
// MUST stop all users of the model, synchronize and destroy every context
// before freeing its model, and end the pool before unloading the backend.
// No live tensors, reusable model identity, KV state or file handles are cached.
// Idle allocation contents are stale; reuse only within one trusted process.
// This API is present in the patched Windows Vulkan engine only.
struct llama_wds_vulkan_pool_stats {
    uint64_t hits, misses, reused_bytes, fresh_bytes;
    uint64_t retained_bytes, peak_retained_bytes, evicted_bytes;
    uint64_t returned_buffers;
};
extern "C" {
LLAMA_API int llama_wds_vulkan_pool_begin(uint64_t max_retained_bytes);
// Explicit-mode entry point; the original environment-based API remains.
LLAMA_API int llama_wds_vulkan_pool_begin_for_mode(uint64_t max_retained_bytes, enum llama_load_mode mode);
// Canonical unbranded API. Older exported functions remain compatibility aliases.
typedef struct llama_wds_vulkan_pool_stats llama_vulkan_pool_stats;
LLAMA_API int llama_vulkan_pool_begin(uint64_t max_retained_bytes, enum llama_load_mode mode);
LLAMA_API int llama_vulkan_pool_get_stats(llama_vulkan_pool_stats * out);
LLAMA_API void llama_vulkan_pool_trim();
LLAMA_API void llama_vulkan_pool_end();
LLAMA_API int llama_wds_vulkan_pool_get_stats(struct llama_wds_vulkan_pool_stats * out);
LLAMA_API void llama_wds_vulkan_pool_trim();
LLAMA_API void llama_wds_vulkan_pool_end();
}
