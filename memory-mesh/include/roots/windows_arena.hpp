#pragma once
#include "roots/policy.hpp"
#include <windows.h>
#include <filesystem>
#include <cstddef>
namespace roots::memory {
// A scratch file mapping; Windows owns page faults, writeback and CPU residency.
// The arena is move-disabled and must outlive every pointer into it.
class file_arena {
    HANDLE file_ = INVALID_HANDLE_VALUE;
    HANDLE section_ = nullptr;
    void* view_ = nullptr;
    std::size_t size_ = 0;
    void cleanup() noexcept;
public:
    file_arena(const std::filesystem::path& directory, std::size_t bytes, const policy& p);
    ~file_arena() { cleanup(); }
    file_arena(const file_arena&) = delete;
    file_arena& operator=(const file_arena&) = delete;
    std::byte* data() noexcept { return static_cast<std::byte*>(view_); }
    std::size_t size() const noexcept { return size_; }
    static constexpr provider_capabilities capabilities{provider_kind::file_backed,true,false,false};
    void flush(); // explicit writeback, not eviction
};
}
