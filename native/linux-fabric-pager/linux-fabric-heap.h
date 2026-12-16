#pragma once
#include "../memory-fabric/memory-fabric.h"
#include "linux-fabric-pager.h"
#include <optional>
#include <new>
#include <unordered_map>

namespace roots::memory {
// Opt-in, single-accessor byte-buffer heap. Not a malloc interposer.
// Fabric outlives this heap. CPU pointers must be quiescent during reclaim,
// free and destruction. Backing registrations are exclusively heap-owned.
class linux_fabric_heap {
public:
    enum class placement { automatic, cpu };
    struct options {
        std::string preferred_device;
        size_t preferred_threshold=1024*1024;
        bytes host_cache_budget=64*1024*1024;
        linux_fabric_pager::options pager{};
    };
    struct usage {
        size_t allocations=0, paged_allocations=0;
        bytes requested=0, fabric_backing=0, direct_ram=0, cached_host=0;
    };
    struct reclaim_result {
        bytes before=0, after=0, written=0;
        size_t evicted=0;
    };
private:
    struct block {
        fabric& f;
        size_t requested;
        bytes backing=0;
        std::optional<address> source;
        std::unique_ptr<linux_fabric_pager> pager;
        std::unique_ptr<unsigned char[]> host;
        block(fabric& owner,size_t n):f(owner),requested(n){}
        ~block() noexcept {
            // Free discards the object, not just its cached host pages.
            pager.reset();
            if(source){try{f.release(*source);}catch(...){std::terminate();}}
        }
        // In tracked mode the returned address is a read-only view/identity.
        unsigned char* data(){return pager?const_cast<unsigned char*>(pager->data()):host.get();}
    };
    fabric& f_;
    options opt_;
    size_t page_;
    std::unordered_map<unsigned char*,std::unique_ptr<block>> blocks_;
    size_t rounded(size_t n) const {
        if(n>std::numeric_limits<size_t>::max()-(page_-1))throw std::length_error("heap size overflow");
        return (n+page_-1)/page_*page_;
    }
public:
    explicit linux_fabric_heap(fabric& f,options opt):f_(f),opt_(std::move(opt)),page_(0){
        const long p=sysconf(_SC_PAGESIZE);
        if(p<=0)throw std::runtime_error("page size unavailable");
        page_=static_cast<size_t>(p);
        if(!opt_.pager.max_block||opt_.pager.max_block%page_)
            throw std::invalid_argument("heap requires page-aligned pager options");
    }
    linux_fabric_heap(const linux_fabric_heap&)=delete;
    linux_fabric_heap& operator=(const linux_fabric_heap&)=delete;
    // Zero-initialized byte allocation. Small/CPU-hinted allocations and
    // preferred-device budget overflow use direct system RAM. Unexpected
    // provider errors are propagated rather than silently hidden.
    unsigned char* allocate(size_t n,placement where=placement::automatic){
        if(!n)throw std::invalid_argument("zero heap allocation");
        auto b=std::make_unique<block>(f_,n);
        if(where==placement::automatic&&!opt_.preferred_device.empty()&&n>=opt_.preferred_threshold){
            const auto cap=rounded(n);
            const auto u=f_.stats(opt_.preferred_device);
            if(cap<=u.budget-u.allocated){
                b->source=f_.allocate(opt_.preferred_device,cap);
                b->backing=cap;
                // Initialize authoritative backing before exposing a pointer.
                std::vector<unsigned char> zero(std::min(cap,size_t(1024*1024)),0);
                for(size_t off=0;off<cap;){
                    const auto k=std::min(zero.size(),cap-off);
                    f_.upload(fabric::offset(*b->source,off),zero.data(),k);off+=k;
                }
                auto po=opt_.pager;po.max_block=std::min(po.max_block,cap);
                b->pager=std::make_unique<linux_fabric_pager>(cap,fabric_page_reader(f_,*b->source),po,fabric_page_writer(f_,*b->source));
            }
        }
        if(!b->pager)b->host=std::make_unique<unsigned char[]>(n);
        auto* ptr=b->data();
        if(!blocks_.emplace(ptr,std::move(b)).second)throw std::logic_error("duplicate heap address");
        return ptr;
    }
    // Tracked paged objects must be modified through this method, not raw
    // stores. Ordinary RAM and legacy untracked mappings retain raw access.
    void write_bytes(unsigned char* ptr,size_t off,const void* src,size_t n){
        auto& b=*blocks_.at(ptr);
        check_range(b.requested,off,n);
        if(!n)return;
        if(!src)throw std::invalid_argument("null write source");
        if(b.pager&&opt_.pager.tracked_writes)b.pager->write_bytes(off,src,n);
        else std::memcpy(ptr+off,src,n);
    }
    bool tracked(const unsigned char* ptr) const {
        return opt_.pager.tracked_writes&&bool(blocks_.at(const_cast<unsigned char*>(ptr))->pager);
    }
    size_t page_size() const noexcept{return page_;}
    void free_quiescent(unsigned char* ptr){
        if(!ptr)return;
        if(!blocks_.erase(ptr))throw std::invalid_argument("unknown heap pointer");
    }
    // Exclusive synchronous native operation. Flush CPU modifications and
    // invalidate the entire host cache before native access. Subsequent CPU
    // loads fault against the updated source. The callback must finish all
    // device work even on failure, must not reenter Fabric or the heap, and
    // must not keep native allocation handles. No CPU pointer accesses during
    // the callback. A throwing callback may have partially modified backing.
    template<class F> size_t with_backing_quiescent(unsigned char* ptr,F&& fn){
        auto& b=*blocks_.at(ptr);
        if(!b.pager||!b.source)throw std::logic_error("no registered backing");
        const size_t written=b.pager->evict_quiescent();
        f_.with_allocation(*b.source,b.requested,std::forward<F>(fn));
        return written;
    }
    // Exclusive native access across multiple distinct paged objects. Validate all
    // pointers before eviction; one Fabric lock avoids nested-lock deadlocks.
    template<class F> size_t with_backings_quiescent(const std::vector<unsigned char*>& ptrs,F&& fn){
        if(ptrs.empty())throw std::invalid_argument("empty backing list");
        std::vector<block*> blocks;
        std::vector<fabric::native_binding> bindings;
        blocks.reserve(ptrs.size());bindings.reserve(ptrs.size());
        for(auto* ptr:ptrs){
            auto& b=*blocks_.at(ptr);
            if(!b.pager||!b.source)throw std::logic_error("no registered backing");
            if(std::find(blocks.begin(),blocks.end(),&b)!=blocks.end())
                throw std::invalid_argument("aliased native objects");
            blocks.push_back(&b);bindings.push_back({*b.source,b.requested,true});
        }
        size_t written=0;
        for(auto* b:blocks)written+=b->pager->evict_quiescent();
        f_.with_allocations(bindings,std::forward<F>(fn));
        return written;
    }
    struct allocation_info {
        size_t requested;
        std::string device;
        address_space space;
        bytes cached_host;
    };
    allocation_info describe(const unsigned char* ptr) const {
        const auto& b=*blocks_.at(const_cast<unsigned char*>(ptr));
        return {b.requested,b.source?b.source->hardware_id:std::string{},
            b.source?b.source->space:address_space::system_memory,
            b.pager?b.pager->host_bytes():0};
    }
    bool is_paged(const unsigned char* ptr) const {
        return bool(blocks_.at(const_cast<unsigned char*>(ptr))->pager);
    }
    usage stats() const {
        usage u;u.allocations=blocks_.size();
        for(const auto& e:blocks_){
            const auto& b=*e.second;u.requested+=b.requested;
            if(b.pager){++u.paged_allocations;u.fabric_backing+=b.backing;u.cached_host+=b.pager->host_bytes();}
            else u.direct_ram+=b.requested;
        }
        return u;
    }
    // Cooperative cache budget: not a hard cap on total RAM or concurrent
    // CPU faults. Evict the largest paged object first at safe points.
    // Direct RAM allocations are not evictable and do not count toward it.
    reclaim_result reclaim_quiescent(){
        reclaim_result out;out.before=stats().cached_host;
        out.after=out.before;
        while(out.after>opt_.host_cache_budget){
            block* victim=nullptr;bytes biggest=0;
            for(auto& e:blocks_)if(e.second->pager){
                auto n=e.second->pager->host_bytes();
                if(n>biggest){biggest=n;victim=e.second.get();}
            }
            if(!victim)break;
            out.written+=victim->pager->evict_quiescent();++out.evicted;
            const auto after=stats().cached_host;
            if(after>=out.after)throw std::runtime_error("heap reclaim made no progress");
            out.after=after;
        }
        return out;
    }
};
}
