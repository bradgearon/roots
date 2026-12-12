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
struct llama_nvme_extent {
    size_t sector=0, file_start=0, reserved=0, valid=0, prefix=0, gpu_start=0;
    ggml_backend_buffer_t owner=nullptr;
};
// Per-load, same-thread index. Do not alter llama_model_loader's layout.
// Scoped around load_tensors, which performs allocation and synchronous IO.
struct llama_nvme_sector_scope {
    std::unordered_map<const ggml_tensor *,llama_nvme_extent> extents;
    llama_nvme_sector_scope * previous=nullptr;
    std::chrono::steady_clock::time_point started;
    llama_nvme_sector_scope();
    ~llama_nvme_sector_scope();
    llama_nvme_sector_scope(const llama_nvme_sector_scope &)=delete;
    llama_nvme_sector_scope & operator=(const llama_nvme_sector_scope &)=delete;
};
void llama_vulkan_nvme_trace(const char * stage);
bool llama_vulkan_nvme_allocate(llama_model_loader &,ggml_context *,ggml_backend_buffer_type_t,std::vector<ggml_backend_buffer_ptr> &);
// Per-model policy; nesting restores the previous policy on failure too.
struct llama_vulkan_nvme_load_scope {
    explicit llama_vulkan_nvme_load_scope(llama_load_mode mode) noexcept;
    ~llama_vulkan_nvme_load_scope();
    llama_vulkan_nvme_load_scope(const llama_vulkan_nvme_load_scope &)=delete;
    llama_vulkan_nvme_load_scope & operator=(const llama_vulkan_nvme_load_scope &)=delete;
private:
    bool previous;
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
bool llama_vulkan_nvme_enabled();
class llama_vulkan_nvme_loader {
public:
    llama_vulkan_nvme_loader();
    ~llama_vulkan_nvme_loader();
    llama_vulkan_nvme_loader(const llama_vulkan_nvme_loader &) = delete;
    llama_vulkan_nvme_loader & operator=(const llama_vulkan_nvme_loader &) = delete;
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
