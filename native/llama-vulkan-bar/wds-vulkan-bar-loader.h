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
    bool load(const llama_file &, size_t offset, ggml_tensor *, size_t bytes, const void * reference);
private:
    struct impl;
    std::unique_ptr<impl> p;
};
