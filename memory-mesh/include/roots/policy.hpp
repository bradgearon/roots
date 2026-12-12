#pragma once
#include <cstdint>
#include <stdexcept>
namespace roots::memory {
inline constexpr std::uint64_t MiB = 1024ull * 1024;
struct policy {
    std::uint64_t ram_mib = 1024; // advisory until residency manager exists
    std::uint64_t gpu_mib = 2048; // advisory until GPU provider exists
    std::uint64_t arena_mib = 4096; // hard cap per arena
    std::uint64_t max_transfer_kib = 2048; // advisory for future transfers
    void validate() const {
        if (ram_mib < 16 || ram_mib > 1048576 || gpu_mib > 1048576 ||
            arena_mib < 1 || arena_mib > 1048576 || max_transfer_kib < 4 ||
            max_transfer_kib > 65536 || (max_transfer_kib & (max_transfer_kib-1)))
            throw std::invalid_argument("Invalid memory policy: check limits and power-of-two transfer size");
    }
};
enum class provider_kind { system_ram, file_backed, vulkan, cuda, remote };
struct provider_capabilities {
    provider_kind kind;
    bool cpu_pointer;
    bool gpu_native;
    bool explicit_migration;
};
// Recommendation only; no claim that the OS uses this page-in size.
inline std::uint64_t recommended_transfer_kib(const policy& p, unsigned contiguous_pages) {
    p.validate();
    std::uint64_t result = 4;
    while (result < p.max_transfer_kib && result * 2 <= std::uint64_t(contiguous_pages) * 4) result *= 2;
    return result;
}
}
