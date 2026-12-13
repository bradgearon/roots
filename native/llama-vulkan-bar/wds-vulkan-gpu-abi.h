#pragma once
#include <cstddef>
#include <cstdint>
// Private matching-build ABI. No Vulkan handles or STL ownership cross DLLs.
// Destinations are backend-owned mapped weight ranges, never storage targets.
struct wds_vk_gpu_range { void * owner; std::uint64_t file_offset; std::size_t buffer_offset,bytes; };
struct wds_vk_gpu_stats {
    std::uint64_t completed=0,requests=0,submissions=0;
    std::size_t peak_pending=0,capacity=0,peak_pending_bytes=0;
    double ingress_ms=0;
};

// Versioned mixed ingress ABI: old GPU-only ABI remains unchanged.
// All destinations are already owned by the caller and live through return.
struct wds_vk_host_range { void * destination; std::uint64_t file_offset; std::size_t bytes; std::uint64_t priority; };
struct wds_vk_mixed_stats {
    std::uint64_t host_bytes=0,host_unbuffered=0,host_buffered=0,host_requests=0;
    std::uint64_t ranges_published=0;
};

// v2 observer receives original input ID (GPU first, then host), only after
// compute visibility for GPU or completion of the host copy. Synchronous,
// caller-owned lifetime; false aborts load. No exceptions across the ABI.
using wds_vk_range_visible = bool (*)(void *,std::size_t) noexcept;
