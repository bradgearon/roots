#pragma once
#include <cstddef>
#include <memory>
#include <vector>
#include "ggml-cpp.h"
struct llama_file;
struct llama_model_loader;
// Read envelope metadata belongs to this load only. Owner is the actual
// GGML buffer, never a cached address from an earlier process.
struct wds_nvme_extent {
    size_t sector=0, file_start=0, reserved=0, valid=0, prefix=0, gpu_start=0;
    ggml_backend_buffer_t owner=nullptr;
};
bool wds_vulkan_bar_allocate(llama_model_loader &,ggml_context *,ggml_backend_buffer_type_t,std::vector<ggml_backend_buffer_ptr> &);
bool wds_vulkan_bar_enabled();
class wds_vulkan_bar_loader {
public:
    wds_vulkan_bar_loader();
    ~wds_vulkan_bar_loader();
    wds_vulkan_bar_loader(const wds_vulkan_bar_loader &) = delete;
    wds_vulkan_bar_loader & operator=(const wds_vulkan_bar_loader &) = delete;
    // Schedule only already-owned mapped weights. No IO survives a call
    // to flush(); the caller retains the model buffers and source mappings.
    bool enqueue(const llama_file &, size_t offset, ggml_tensor *, size_t bytes, const void * reference, size_t & completed, const wds_nvme_extent * extent=nullptr);
    size_t flush();
    void context(bool mmap,bool mlock,bool check);
    void rejected_by_hook();
private:
    struct impl;
    std::unique_ptr<impl> p;
};
