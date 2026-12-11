#pragma once
#include <cstddef>
#include <memory>
#include <vector>
#include "ggml-backend.h"

struct ggml_tensor;
struct llama_file;

// Load-time only: DirectStorage -> shared D3D12 resource -> CUDA device copy.
// One bounded staging allocation per active loader context; no change to GGML tensor ABI.
class wds_directstorage_loader {
public:
    wds_directstorage_loader();
    ~wds_directstorage_loader();
    wds_directstorage_loader(const wds_directstorage_loader &) = delete;
    wds_directstorage_loader & operator=(const wds_directstorage_loader &) = delete;
    bool load(const llama_file & file, size_t offset, ggml_tensor * tensor, size_t bytes, const void * reference = nullptr);
private:
    struct impl;
    std::unique_ptr<impl> p;
};

// Thread-scoped permission for the default CUDA allocator, only around actual
// model weight allocation. KV, graph workspaces and sizing probes are excluded.
class wds_directstorage_weight_scope {
public:
    wds_directstorage_weight_scope(ggml_backend_dev_t device, ggml_backend_buffer_type_t type,
        const std::vector<std::unique_ptr<llama_file>> & files, bool eligible);
    ~wds_directstorage_weight_scope();
    wds_directstorage_weight_scope(const wds_directstorage_weight_scope &) = delete;
    wds_directstorage_weight_scope & operator=(const wds_directstorage_weight_scope &) = delete;
private:
    using setter = bool (*)(bool);
    setter set = nullptr;
    bool previous = false;
};
