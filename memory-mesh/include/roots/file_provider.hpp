#pragma once
#include "roots/mesh.hpp"
#include "roots/windows_arena.hpp"
namespace roots::memory {
// Storage-backed CPU mapping; Windows manages the resident pages.
// Not raw storage DMA or pinned RAM; mapped_write is for trusted staging.
class mapped_file_allocation final : public allocation {
    file_arena arena_;
public:
    mapped_file_allocation(const std::filesystem::path& dir,bytes n,const policy& p):arena_(dir,host_size(n),p){}
    void read(bytes o,void* dst,std::size_t n) override {
        check_range(arena_.size(),o,n);if(n)std::memcpy(dst,arena_.data()+host_size(o),n);
    }
    void write(bytes o,const void* src,std::size_t n) override {
        check_range(arena_.size(),o,n);if(n)std::memcpy(arena_.data()+host_size(o),src,n);
    }
    void* mapped_write(bytes o,bytes n) override {
        check_range(arena_.size(),o,n);return arena_.data()+host_size(o);
    }
};
class mapped_file_provider final : public provider {
    std::filesystem::path directory_;
    policy policy_;
public:
    mapped_file_provider(std::filesystem::path dir,policy p):directory_(std::move(dir)),policy_(p){policy_.validate();}
    address_space space() const noexcept override {return address_space::storage_extent;}
    std::unique_ptr<allocation> allocate(bytes n) override {
        return std::make_unique<mapped_file_allocation>(directory_,n,policy_);
    }
};
}
