#pragma once
#include <limits>
#include <utility>
#include "memory-fabric.h"
namespace roots::memory {
// Opaque mesh-local handle; never a CPU pointer, GPU VA or remote credential.
// Single owning mesh; calls serialize on its mutex. Providers must finish
// synchronous transfers before returning. No automatic page-fault handling.
class mesh {
public:
    struct handle { bytes id=0; };
    struct location { std::string device; bytes length; };
    struct counters { bytes moved=0, migrations=0; };
private:
    struct entry { address backing; bytes length; };
    mutable std::mutex lock_;
    fabric fabric_;
    std::unordered_map<bytes,entry> entries_;
    inline static std::atomic<bytes> next_{1};
    counters stats_{};
    static bytes new_id() {
        auto n=next_.load(std::memory_order_relaxed);
        do {if(n==UINT64_MAX)throw std::overflow_error("mesh handles exhausted");}
        while(!next_.compare_exchange_weak(n,n+1,std::memory_order_relaxed));
        return n;
    }
    entry& get(handle h) {return entries_.at(h.id);}
    const entry& get(handle h) const {return entries_.at(h.id);}
    handle adopt(address a,bytes n) {
        try {auto id=new_id(); entries_.emplace(id,entry{a,n});return {id};}
        catch(...) {fabric_.release(a);throw;}
    }
public:
    explicit mesh(std::size_t staging_bytes=8*1024*1024):fabric_(staging_bytes){}
    void add_device(std::string name,std::shared_ptr<provider> p,bytes budget) {
        std::lock_guard l(lock_);fabric_.add_device(std::move(name),std::move(p),budget);
    }
    handle allocate(const std::string& device,bytes n) {
        std::lock_guard l(lock_);return adopt(fabric_.allocate(device,n),n);
    }
    // Trusted synchronous loader must return an owned, initialized, live base
    // address allocated in this fabric. No callbacks may retain fabric access.
    template<class Loader> handle import(Loader&& load) {
        std::lock_guard l(lock_);auto a=load(fabric_);
        if(a.offset)throw std::invalid_argument("loader must return base address");
        return adopt(a,fabric_.remaining(a));
    }
    void upload(handle h,bytes offset,const void* src,std::size_t n) {
        std::lock_guard l(lock_);auto& e=get(h);check_range(e.length,offset,n);
        fabric_.upload(fabric::offset(e.backing,offset),src,n);
    }
    void download(handle h,bytes offset,void* dst,std::size_t n) {
        std::lock_guard l(lock_);auto& e=get(h);check_range(e.length,offset,n);
        fabric_.download(fabric::offset(e.backing,offset),dst,n);
    }
    // Whole-object migration. Destination must fit while source stays live.
    // replicate rolls back on transfer failure; source and logical handle
    // remain valid. Caller must initialize all bytes before migrating.
    struct migration_metrics {replication_metrics replication;double source_release_ms=0;};
    void migrate(handle h,const std::string& destination,migration_metrics* metrics=nullptr) {
        std::lock_guard l(lock_);auto& e=get(h);
        if(metrics)*metrics={};
        if(e.backing.hardware_id==destination)return;
        auto target=fabric_.replicate(e.backing,destination,e.length,metrics?&metrics->replication:nullptr);
        auto start=std::chrono::steady_clock::now();
        fabric_.release(e.backing);
        if(metrics)metrics->source_release_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        e.backing=std::move(target);
        stats_.moved+=e.length;++stats_.migrations;
    }
    location where(handle h) const {
        std::lock_guard l(lock_);const auto& e=get(h);return {e.backing.hardware_id,e.length};
    }
    usage device_stats(const std::string& name) const {
        std::lock_guard l(lock_);return fabric_.stats(name);
    }
    counters metrics() const {std::lock_guard l(lock_);return stats_;}
    bytes trim(const std::string& name) {std::lock_guard l(lock_);return fabric_.trim(name);}
    void release(handle h) {
        std::lock_guard l(lock_);fabric_.release(get(h).backing);entries_.erase(h.id);
    }
};
}
