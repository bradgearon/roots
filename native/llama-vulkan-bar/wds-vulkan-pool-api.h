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
// Optional exclusive startup reservation using exact buffer capacities
// from a prior layout report. CSV decimal bytes, no model file contents.
// Requires an empty pool and GPU publication cache; 1 success, 0 failure.
LLAMA_API int llama_wds_vulkan_pool_prepare(const char * device_name,const char * buffer_bytes_csv);
LLAMA_API int llama_wds_vulkan_pool_get_stats(struct llama_wds_vulkan_pool_stats * out);
LLAMA_API void llama_wds_vulkan_pool_trim();
LLAMA_API void llama_wds_vulkan_pool_end();
}
