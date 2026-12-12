#pragma once
#include <cstddef>
#include <chrono>
#include <memory>
#include <vector>
#include "ggml-cpp.h"
#include "llama.h"
#include <unordered_map>
struct llama_file;
struct llama_model_loader;
// Read envelope metadata belongs to this load only. Owner is the actual
// GGML buffer, never a cached address from an earlier process.
struct wds_nvme_extent {
    size_t sector=0, file_start=0, reserved=0, valid=0, prefix=0, gpu_start=0;
    ggml_backend_buffer_t owner=nullptr;
};
// Per-load, same-thread index. Do not alter llama_model_loader's layout.
// Scoped around load_tensors, which performs allocation and synchronous IO.
struct wds_sector_scope {
    std::unordered_map<const ggml_tensor *,wds_nvme_extent> extents;
    wds_sector_scope * previous=nullptr;
    std::chrono::steady_clock::time_point started;
    wds_sector_scope();
    ~wds_sector_scope();
    wds_sector_scope(const wds_sector_scope &)=delete;
    wds_sector_scope & operator=(const wds_sector_scope &)=delete;
};
void wds_vulkan_trace(const char * stage);
bool wds_vulkan_bar_allocate(llama_model_loader &,ggml_context *,ggml_backend_buffer_type_t,std::vector<ggml_backend_buffer_ptr> &);
// Per-model policy; nesting restores the previous policy on failure too.
struct wds_vulkan_load_scope {
    explicit wds_vulkan_load_scope(llama_load_mode mode) noexcept;
    ~wds_vulkan_load_scope();
    wds_vulkan_load_scope(const wds_vulkan_load_scope &)=delete;
    wds_vulkan_load_scope & operator=(const wds_vulkan_load_scope &)=delete;
private:
    int previous;
};
// Scoped settings used only by the explicit native mode. No global env writes.
struct vulkan_nvme_options_scope {
    explicit vulkan_nvme_options_scope(llama_nvme_load_params options) noexcept;
    ~vulkan_nvme_options_scope();
    vulkan_nvme_options_scope(const vulkan_nvme_options_scope &)=delete;
    vulkan_nvme_options_scope & operator=(const vulkan_nvme_options_scope &)=delete;
private:
    llama_nvme_load_params previous;
};
bool wds_vulkan_bar_enabled();
uint64_t wds_vulkan_pool_session();
void wds_vulkan_pool_recycle(uint64_t session,ggml_backend_buffer_ptr & buffer) noexcept;
void wds_vulkan_pool_trim_unused(uint64_t session) noexcept;
class wds_vulkan_bar_loader {
public:
    wds_vulkan_bar_loader();
    ~wds_vulkan_bar_loader();
    wds_vulkan_bar_loader(const wds_vulkan_bar_loader &) = delete;
    wds_vulkan_bar_loader & operator=(const wds_vulkan_bar_loader &) = delete;
    // Schedule only already-owned mapped weights. No IO survives a call
    // to flush(); the caller retains the model buffers and source mappings.
    bool enqueue(const llama_file &, size_t offset, ggml_tensor *, size_t bytes, const void * reference, size_t & completed);
    size_t flush();
    void context(bool mmap,bool mlock,bool check);
    void rejected_by_hook();
private:
    struct impl;
    std::unique_ptr<impl> p;
};
