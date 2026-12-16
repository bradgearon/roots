#pragma once
#include "../peer-dma/transfer-address.h"
#include <algorithm>
#include <chrono>
#include <limits>
#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#include <utility>

namespace roots::memory {
using peer_dma::address;
using peer_dma::address_space;
using peer_dma::region;
using bytes = std::uint64_t;
inline void check_range(bytes size, bytes offset, bytes n) {
    if (offset > size || n > size-offset) throw std::out_of_range("memory range");
}
inline std::size_t host_size(bytes n) {
    if (n > SIZE_MAX) throw std::length_error("host address space");
    return static_cast<std::size_t>(n);
}
// Providers implement synchronous operations. A failed operation may have
// partially written its destination; callers must not publish such data.
class allocation {
public:
    virtual ~allocation() = default;
    virtual void read(bytes offset, void* dst, std::size_t n) = 0;
    virtual void write(bytes offset, const void* src, std::size_t n) = 0;
    // false means unsupported AND no destination modification. true means
    // completed and visible; providers must implement overlap correctly.
    virtual bool copy_from(allocation&, bytes, bytes, bytes) { return false; }
    // Trusted synchronous ingress only. Never pass a GPU mapping directly to ReadFile.
    virtual void* mapped_write(bytes,bytes) { return nullptr; }
    virtual void finish_mapped_write() noexcept {}
    // Opt-in ordinary CPU destination, never a device mapping. The caller
    // holds the fabric lock; pointer must cover the entire range and remain
    // valid for the synchronous read. Not an OS/DMA registration.
    virtual void* direct_host_destination(bytes,bytes) {return nullptr;}
    // Visit contiguous native subranges in logical byte order. The visitor
    // is synchronous and cannot retain references or reenter the fabric.
    using span_visitor=std::function<void(allocation&,bytes,bytes)>;
    virtual void visit_spans(bytes o,bytes n,const span_visitor& visit) {visit(*this,o,n);}
};
class provider {
public:
    virtual ~provider() = default;
    virtual address_space space() const noexcept = 0;
    virtual std::unique_ptr<allocation> allocate(bytes n) = 0;
    // Return unused cached backing capacity; never invalidate live objects.
    // Dedicated allocations release on destruction and have nothing to trim.
    virtual bytes trim() { return 0; }
};
class ram_allocation final : public allocation {
    // Real uint32_t objects permit typed in-place arithmetic without aliasing
    // byte-vector storage. Preserve the exact logical byte extent for all APIs.
    bytes length_;
    std::vector<uint32_t> data_;
    unsigned char* raw() noexcept {return reinterpret_cast<unsigned char*>(data_.data());}
public:
    explicit ram_allocation(bytes n) : length_(n),data_(host_size(n/4+(n%4!=0))) {}
    // Internal synchronous arithmetic only, while the fabric validates and
    // holds the allocation lock. Never return these pointers through the ABI.
    uint32_t* words(bytes o,bytes n){
        check_range(length_,o,n);
        if(o%4||n%4)throw std::invalid_argument("RAM word alignment");
        return data_.data()+host_size(o/4);
    }
    void* mapped_write(bytes o,bytes n) override {check_range(length_,o,n);return raw()+host_size(o);}
    void* direct_host_destination(bytes o,bytes n) override {return mapped_write(o,n);}
    void read(bytes o, void* p, std::size_t n) override {
        check_range(length_,o,n); if(n) std::memcpy(p,raw()+host_size(o),n);
    }
    void write(bytes o, const void* p, std::size_t n) override {
        check_range(length_,o,n); if(n) std::memcpy(raw()+host_size(o),p,n);
    }
    bool copy_from(allocation& a,bytes src,bytes dst,bytes n) override {
        auto* r=dynamic_cast<ram_allocation*>(&a); if(!r) return false;
        check_range(r->length_,src,n);check_range(length_,dst,n);
        if(n) std::memmove(raw()+host_size(dst),r->raw()+host_size(src),host_size(n));
        return true;
    }
};
class ram_provider final : public provider {
public:
    address_space space() const noexcept override { return address_space::system_memory; }
    std::unique_ptr<allocation> allocate(bytes n) override { return std::make_unique<ram_allocation>(n); }
};
struct usage { bytes budget, allocated; };
struct release_result { bytes logical_released, cached_capacity_trimmed; };
struct transfer_result { bytes moved; bool provider_copy; }; // NOT a peer-DMA claim
struct replication_metrics {double allocation_ms=0,transfer_ms=0;bytes direct_host_bytes=0,staged_bytes=0;bool provider_copy=false;};
class fabric {
    struct device { std::shared_ptr<provider> impl; bytes budget, used=0; };
    struct object { region bounds; std::unique_ptr<allocation> data; };
    // Deliberately synchronous v1: one lock across provider calls, including
    // callbacks. Providers/callbacks must not re-enter this fabric.
    mutable std::mutex mutex_;
    std::unordered_map<std::string,device> devices_;
    std::unordered_map<bytes,object> objects_;
    std::unordered_map<std::string,address> names_;
    std::size_t chunk_;
    inline static std::atomic<bytes> next_{1};
    static bytes id() {
        auto n=next_.load(std::memory_order_relaxed);
        do { if(n==UINT64_MAX) throw std::overflow_error("registration IDs exhausted"); }
        while(!next_.compare_exchange_weak(n,n+1,std::memory_order_relaxed));
        return n;
    }
    object& find(const address& a,bytes n,bool write) {
        auto it=objects_.find(a.registration_id);
        if(it==objects_.end() || !peer_dma::contains(it->second.bounds,a,n,write))
            throw std::out_of_range("invalid or stale address");
        return it->second;
    }
    address allocate_locked(const std::string& hw,bytes n) {
        auto& d=devices_.at(hw);
        if(!n || n>d.budget-d.used) throw std::length_error("device budget");
        region r{hw,d.impl->space(),id(),1,n,true,true};
        address a{hw,r.space,r.registration_id,r.generation,0};
        auto data=d.impl->allocate(n); if(!data) throw std::runtime_error("allocation failed");
        objects_.emplace(r.registration_id,object{std::move(r),std::move(data)});d.used+=n;
        return a;
    }
    void release_locked(const address& a) {
        auto& o=find(a,1,true); if(a.offset) throw std::invalid_argument("release requires base address");
        auto& d=devices_.at(o.bounds.hardware_id);const auto n=o.bounds.length;
        for(auto i=names_.begin();i!=names_.end();) {
            if(i->second.registration_id==a.registration_id) i=names_.erase(i);else ++i;
        }
        objects_.erase(a.registration_id);d.used-=n;
    }
    transfer_result transfer_locked(const address& src,const address& dst,bytes n,replication_metrics* metrics=nullptr) {
        auto& s=find(src,n,false);auto& d=find(dst,n,true);
        if(d.data->copy_from(*s.data,src.offset,dst.offset,n)) {if(metrics)metrics->provider_copy=true;return {n,true};}
        // A separate device-memory source and opt-in ordinary RAM destination
        // have independent backing by provider contract. Do not use this
        // shortcut for same-object or potentially overlapping CPU copies.
        if(&s!=&d && s.bounds.space==address_space::device_memory && d.bounds.space==address_space::system_memory){
            if(auto* ptr=d.data->direct_host_destination(dst.offset,n)){
                s.data->read(src.offset,ptr,host_size(n));d.data->finish_mapped_write();
                if(metrics)metrics->direct_host_bytes=n;
                return {n,false}; // no provider-native copy or peer DMA claim
            }
        }
        if(metrics)metrics->staged_bytes=n;
        std::vector<unsigned char> scratch(host_size(std::min<bytes>(chunk_,n)));
        const bool backward=&s==&d && dst.offset>src.offset && dst.offset-src.offset<n;
        for(bytes done=0;done<n;) {
            const auto k=host_size(std::min<bytes>(scratch.size(),n-done));
            const bytes at=backward?n-done-k:done;
            s.data->read(src.offset+at,scratch.data(),k);d.data->write(dst.offset+at,scratch.data(),k);done+=k;
        }
        return {n,false};
    }
public:
    explicit fabric(std::size_t staging_bytes=8*1024*1024) : chunk_(staging_bytes) {
        if(!chunk_) throw std::invalid_argument("zero staging capacity");
    }
    void add_device(std::string hw,std::shared_ptr<provider> p,bytes budget) {
        std::lock_guard<std::mutex> l(mutex_);
        if(hw.empty() || !p || !budget || !devices_.emplace(std::move(hw),device{std::move(p),budget}).second)
            throw std::invalid_argument("invalid or duplicate device");
    }
    bytes remaining(const address& a) {std::lock_guard<std::mutex> l(mutex_);return find(a,1,false).bounds.length-a.offset;}
    address allocate(const std::string& hw,bytes n) { std::lock_guard<std::mutex> l(mutex_);return allocate_locked(hw,n); }
    void release(const address& a) { std::lock_guard<std::mutex> l(mutex_);release_locked(a); }
    // Release the exact live base address and relinquish empty backing slabs.
    // The counters are payload/cached capacity, not driver residency metrics.
    release_result release_and_trim(const address& a) {
        std::lock_guard<std::mutex> l(mutex_);
        auto& o=find(a,1,true);
        if(a.offset) throw std::invalid_argument("release requires base address");
        const auto n=o.bounds.length;
        auto& d=devices_.at(o.bounds.hardware_id);
        release_locked(a);
        return {n,d.impl->trim()};
    }
    bytes trim(const std::string& hw) {
        std::lock_guard<std::mutex> l(mutex_);return devices_.at(hw).impl->trim();
    }
    usage stats(const std::string& hw) const { std::lock_guard<std::mutex> l(mutex_);const auto& d=devices_.at(hw);return {d.budget,d.used}; }
    static address offset(address a,bytes delta) { if(delta>UINT64_MAX-a.offset) throw std::overflow_error("address offset");a.offset+=delta;return a; }
    void upload(const address& a,const void* src,std::size_t n) {
        if(!src) throw std::invalid_argument("null source");
        std::lock_guard<std::mutex> l(mutex_);find(a,n,true).data->write(a.offset,src,n);
    }
    void download(const address& a,void* dst,std::size_t n) {
        if(!dst) throw std::invalid_argument("null destination");
        std::lock_guard<std::mutex> l(mutex_);find(a,n,false).data->read(a.offset,dst,n);
    }
    transfer_result transfer(const address& src,const address& dst,bytes n) { std::lock_guard<std::mutex> l(mutex_);return transfer_locked(src,dst,n); }
    address replicate(const address& src,const std::string& hw,bytes n,replication_metrics* metrics=nullptr) {
        using clock=std::chrono::steady_clock;
        std::lock_guard<std::mutex> l(mutex_);find(src,n,false);
        if(metrics)*metrics={};
        auto start=clock::now();auto dst=allocate_locked(hw,n);
        if(metrics)metrics->allocation_ms=std::chrono::duration<double,std::milli>(clock::now()-start).count();
        start=clock::now();
        try { transfer_locked(src,dst,n,metrics); } catch(...) { release_locked(dst);throw; }
        if(metrics)metrics->transfer_ms=std::chrono::duration<double,std::milli>(clock::now()-start).count();
        return dst;
    }
    void publish(std::string name,const address& a) {
        std::lock_guard<std::mutex> l(mutex_);find(a,1,false);
        if(name.empty() || !names_.emplace(std::move(name),a).second) throw std::invalid_argument("invalid or duplicate name");
    }
    address resolve(const std::string& name) const { std::lock_guard<std::mutex> l(mutex_);return names_.at(name); }
    // Trusted native adapter only. Callback must finish all native work,
    // including visibility barriers, before return (also on exceptions).
    // Never retain allocation references/handles or re-enter the fabric.
    template<class F> void with_allocation(const address& a,bytes n,F&& f) {
        std::lock_guard<std::mutex> l(mutex_);auto& o=find(a,n,true);f(*o.data,a.offset,n);
    }
    // Validate all regions and hold one lock through a multi-object native operation.
    // The callback must be synchronous, non-reentrant and retain no native handles.
    struct native_binding {address base;bytes length;bool writable;};
    struct native_span {allocation* data;bytes offset,length;};
    // Reuse caller-owned scratch capacity, never cached raw pointers.
    // Resolve every registration under the lock on every invocation.
    template<class F> void with_allocations(const std::vector<native_binding>& bindings,
            std::vector<native_span>& scratch,F&& fn) {
        if(bindings.empty())throw std::invalid_argument("empty native bindings");
        std::lock_guard<std::mutex> l(mutex_);
        scratch.clear();
        struct clear_spans {std::vector<native_span>& spans;~clear_spans(){spans.clear();}} guard{scratch};
        scratch.reserve(bindings.size());
        for(const auto& b:bindings){
            if(!b.length)throw std::invalid_argument("empty native span");
            auto& o=find(b.base,b.length,b.writable);
            scratch.push_back({o.data.get(),b.base.offset,b.length});
        }
        fn(static_cast<const std::vector<native_span>&>(scratch));
    }
    template<class F> void with_allocations(const std::vector<native_binding>& bindings,F&& fn) {
        std::vector<native_span> scratch;
        with_allocations(bindings,scratch,std::forward<F>(fn));
    }
    // Trusted synchronous paired access for native transfer providers.
    template<class F> void with_pair(const address& src,const address& dst,bytes n,F&& f) {
        std::lock_guard<std::mutex> l(mutex_);auto& s=find(src,n,false);auto& d=find(dst,n,true);
        f(*s.data,src.offset,*d.data,dst.offset,n);
    }
    // Read-only ordinary file import. Bounded staging; no raw-device I/O.
    address load_file(const std::string& hw,const std::filesystem::path& path) {
        std::lock_guard<std::mutex> l(mutex_);std::ifstream in(path,std::ios::binary|std::ios::ate);
        const auto end=in.tellg();if(end<=0) throw std::runtime_error("file empty or unavailable");
        const auto n=static_cast<bytes>(end);in.seekg(0);auto a=allocate_locked(hw,n);
        try {
            std::vector<unsigned char> b(host_size(std::min<bytes>({chunk_,n,static_cast<bytes>((std::numeric_limits<std::streamsize>::max)())})));
            for(bytes at=0;at<n;) { const auto k=host_size(std::min<bytes>(b.size(),n-at));
                if(!in.read(reinterpret_cast<char*>(b.data()),static_cast<std::streamsize>(k))) throw std::runtime_error("short file read");
                find(a,n,true).data->write(at,b.data(),k);at+=k; }
        } catch(...) { release_locked(a);throw; }return a;
    }
};
}
