#pragma once
#include <cstddef>
#include <memory>
struct llama_file;
struct ggml_tensor;
bool wds_vulkan_bar_enabled();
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
