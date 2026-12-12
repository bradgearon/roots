#pragma once
// Windows pageable, page-aligned RAM pool. VirtualAlloc commit is lazy;
// neither locked physical pages nor a guarantee of residency. Whole
// blocks are reused by rounded size; no suballocation or external aliases.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include "memory-fabric.h"
namespace roots::memory {
class windows_page_pool final : public provider {
public:
    struct metrics {bytes reserved=0,live=0,cached=0,fresh=0,reused=0,scrubbed=0;};
private:
    struct block {void* ptr;bytes size;};
    struct state {
        std::mutex lock;
        std::vector<block> free;
        bytes limit,cache_limit,page;
        metrics counts{};
        state(bytes max,bytes cached):limit(max),cache_limit(cached) {
            SYSTEM_INFO si{};GetSystemInfo(&si);page=si.dwPageSize;
            if(!page||!limit||cached>limit)throw std::invalid_argument("page pool budget");
        }
        ~state(){for(auto b:free)VirtualFree(b.ptr,0,MEM_RELEASE);}
        bytes round(bytes n) const {
            if(!n||n>UINT64_MAX-(page-1))throw std::length_error("page pool size");
            auto k=(n+page-1)/page*page;host_size(k);return k;
        }
        bytes trim(){
            std::lock_guard<std::mutex> l(lock);return evict_cached();
        }
        bytes evict_cached(){
            bytes freed=0;
            for(auto i=free.begin();i!=free.end();){
                if(VirtualFree(i->ptr,0,MEM_RELEASE)){freed+=i->size;i=free.erase(i);}else ++i;
            }
            counts.cached-=freed;counts.reserved-=freed;return freed;
        }
        block acquire(bytes n){
            const auto k=round(n);
            std::lock_guard<std::mutex> l(lock);
            for(auto i=free.begin();i!=free.end();++i)if(i->size==k){
                auto b=*i;free.erase(i);counts.cached-=k;counts.live+=k;++counts.reused;return b;
            }
            if(k>limit-counts.reserved)evict_cached();
            if(k>limit-counts.reserved)throw std::length_error("page pool capacity");
            auto* p=VirtualAlloc(nullptr,host_size(k),MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE);
            if(!p)throw std::runtime_error("VirtualAlloc failed: "+std::to_string(GetLastError()));
            counts.reserved+=k;counts.live+=k;++counts.fresh;return {p,k};
        }
        void put(block b) noexcept {
            std::lock_guard<std::mutex> l(lock);
            // Clear contents before making this block available to another
            // logical allocation. Charge scrub cost to release, not acquire.
            if(b.size<=cache_limit-counts.cached){
                SecureZeroMemory(b.ptr,host_size(b.size));counts.scrubbed+=b.size;
                try{free.push_back(b);counts.live-=b.size;counts.cached+=b.size;return;}catch(...){}
            }
            if(VirtualFree(b.ptr,0,MEM_RELEASE)){counts.live-=b.size;counts.reserved-=b.size;}
            // A failed free is retained as charged capacity, never reused.
        }
    };
    class page_allocation final : public allocation {
        std::shared_ptr<state> owner_;
        bytes size_;
        block b_;
        unsigned char* ptr(bytes o){return static_cast<unsigned char*>(b_.ptr)+host_size(o);}
    public:
        page_allocation(std::shared_ptr<state> owner,bytes n):owner_(std::move(owner)),size_(n),b_(owner_->acquire(n)){}
        ~page_allocation() override {owner_->put(b_);}
        void* mapped_write(bytes o,bytes n) override {check_range(size_,o,n);return ptr(o);}
        void* direct_host_destination(bytes o,bytes n) override {return mapped_write(o,n);}
        void read(bytes o,void* dst,std::size_t n) override {check_range(size_,o,n);if(n)std::memcpy(dst,ptr(o),n);}
        void write(bytes o,const void* src,std::size_t n) override {check_range(size_,o,n);if(n)std::memcpy(ptr(o),src,n);}
        bool copy_from(allocation& source,bytes so,bytes dst,bytes n) override {
            auto* src=dynamic_cast<page_allocation*>(&source);if(!src)return false;
            check_range(src->size_,so,n);check_range(size_,dst,n);
            if(n)std::memmove(ptr(dst),src->ptr(so),host_size(n));return true;
        }
    };
    std::shared_ptr<state> owner_;
public:
    explicit windows_page_pool(bytes limit,bytes cache_limit):owner_(std::make_shared<state>(limit,cache_limit)){}
    address_space space() const noexcept override{return address_space::system_memory;}
    std::unique_ptr<allocation> allocate(bytes n) override{return std::make_unique<page_allocation>(owner_,n);}
    bytes trim() override{return owner_->trim();}
    metrics stats() const {std::lock_guard<std::mutex> l(owner_->lock);return owner_->counts;}
    bytes page_size() const noexcept{return owner_->page;}
};
}
