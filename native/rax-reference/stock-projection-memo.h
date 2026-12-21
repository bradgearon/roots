#pragma once
// Experimental stock-compatible Q6_K cache. GPU-local exact records,
// no host branch or per-projection allocation/readback. The model owner
// separately qualifies this route before it may serve user requests.
#include "../roots-llama/roots-stock-memo-hook.h"
#include "gguf.h"
#include "../roots-llama/roots-model-byte-source.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace roots::rax2::stock_memo {
class Cache {
    static void check(cudaError_t c){if(c!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(c));}
    struct Device {
        void* data=nullptr;
        ~Device(){if(data)cudaFree(data);}
        void allocate(std::size_t n){check(cudaMalloc(&data,n));check(cudaMemset(data,0,n));}
        template<class T>T* as()const{return static_cast<T*>(data);}
        Device()=default;Device(const Device&)=delete;
    };
    struct Entry {
        unsigned id=0,nx=0,ny=0;
        std::size_t word_offset=0,slot_offset=0;
        const void* weight=nullptr;
        generic_memo::View view{};
    };
    using Entries=std::map<std::string,Entry,std::less<>>;
    Entries entries_;
    Device records_,dirty_,counters_,state_;
    std::uint32_t* enabled_host_=nullptr;
    std::uint32_t* enabled_device_=nullptr;
    std::size_t bytes_=0,slots_=0,record_bytes_=0;
    unsigned window_=0;
    cudaStream_t stream_=nullptr;
    roots_stock_memo_hook hook_{this,bind};
    roots_stock_memo_hook* previous_=nullptr;
    bool installed_=false;
    static roots_stock_memo_binding bind(void* user,const ggml_tensor* w,cudaStream_t stream)noexcept{
        auto& self=*static_cast<Cache*>(user);
        if(!stream||(self.stream_&&self.stream_!=stream))return {};
        auto i=self.entries_.find(w->name);
        if(i==self.entries_.end())return {};
        auto& e=i->second;
        if(w->ne[0]!=e.nx||w->ne[1]!=e.ny||(e.weight&&e.weight!=w->data))return {};
        e.weight=w->data;self.stream_=stream;
        return {e.view,e.id};
    }
public:
    struct Stats{std::uint64_t lookups=0,hits=0;std::size_t used_bytes=0;};
    static Entries inventory(const char* path){
        // Metadata only; no second weights allocation.
        ggml_context* tensors=nullptr;
        std::unique_ptr<gguf_context,decltype(&gguf_free)> meta(
            roots::model_bytes::metadata(path,gguf_init_params{true,&tensors}),gguf_free);
        std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(tensors,ggml_free);
        if(!meta||!ctx)throw std::runtime_error("stock memo tensor directory");
        Entries entries;
        for(int64_t i=0;i<gguf_get_n_tensors(meta.get());++i){
            const auto* name=gguf_get_tensor_name(meta.get(),i);
            const auto* w=ggml_get_tensor(ctx.get(),name);
            if(!w||w->type!=GGML_TYPE_Q6_K||w->ne[2]!=1||w->ne[3]!=1||
               w->ne[0]<=0||w->ne[1]<=0||i>=0x7fffffff)continue;
            if(!generic_memo::extent(std::size_t(w->ne[0]),std::size_t(w->ne[1])))continue;
            entries.emplace(name,Entry{unsigned(i)+1,unsigned(w->ne[0]),unsigned(w->ne[1])});
        }
        return entries;
    }
    static unsigned plan_window(const Entries& entries,std::uint64_t budget,std::size_t& row_bytes){
        std::size_t words=0;
        for(const auto& kv:entries){
            const auto n=generic_memo::extent(kv.second.nx,kv.second.ny);
            if(!n||words>SIZE_MAX/4-n)return 0;
            words+=n;
        }
        row_bytes=words*4;
        if(entries.empty()||entries.size()>SIZE_MAX/4||row_bytes>SIZE_MAX-entries.size()*4)return 0;
        const auto cap=std::min<std::uint64_t>(budget,64ull*1024*1024);
        const auto per_slot=row_bytes+entries.size()*4;
        return unsigned(std::min<std::uint64_t>(32,cap>28?(cap-28)/per_slot:0));
    }
    static bool has_candidate(const char* path,std::uint64_t budget)noexcept{
        try{
            std::size_t bytes=0;
            return plan_window(inventory(path),budget,bytes)>0;
        }catch(...){return false;}
    }
    Cache(const char* path,std::uint64_t budget):entries_(inventory(path)){
        std::size_t row_bytes=0;
        window_=plan_window(entries_,budget,row_bytes);
        if(!window_)throw std::runtime_error("stock memo budget below one eligible tensor window");
        record_bytes_=row_bytes*window_;slots_=entries_.size()*window_;
        bytes_=record_bytes_+slots_*4+28;
        std::size_t free=0,total=0;check(cudaMemGetInfo(&free,&total));
        if(free<bytes_+256ull*1024*1024)throw std::runtime_error("stock memo GPU headroom");
        try{
            records_.allocate(record_bytes_);dirty_.allocate(slots_*4);counters_.allocate(16);state_.allocate(8);
            check(cudaHostAlloc(reinterpret_cast<void**>(&enabled_host_),4,cudaHostAllocMapped));
            check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&enabled_device_),enabled_host_,0));
            *enabled_host_=0;
            std::size_t at=0,slot=0;
            for(auto& kv:entries_){
                auto& e=kv.second;const auto stride=unsigned(generic_memo::extent(e.nx,e.ny));
                e.word_offset=at;e.slot_offset=slot;
                e.view={records_.as<std::uint32_t>()+at,dirty_.as<std::uint32_t>()+slot,
                    counters_.as<std::uint64_t>(),state_.as<std::uint32_t>(),window_,stride};
                e.view.enabled=enabled_device_;e.view.retain=true;
                at+=std::size_t(stride)*window_;slot+=window_;
            }
            // The first stock graph may run on a nonblocking stream.
            // Finish default-stream initialization before publishing pointers.
            check(cudaDeviceSynchronize());
            previous_=roots_stock_memo_set(&hook_);installed_=true;
        }catch(...){if(enabled_host_)cudaFreeHost(enabled_host_);enabled_host_=nullptr;throw;}
    }
    ~Cache(){if(installed_)roots_stock_memo_set(previous_);if(enabled_host_)cudaFreeHost(enabled_host_);}
    Cache(const Cache&)=delete;Cache& operator=(const Cache&)=delete;
    void reset_stream()noexcept{stream_=nullptr;}
    void set_window(bool on)noexcept{*enabled_host_=on?1u:0u;std::atomic_thread_fence(std::memory_order_seq_cst);}
    unsigned window()const noexcept{return window_;}
    std::size_t tensor_count()const noexcept{return entries_.size();}
    std::size_t bytes()const noexcept{return bytes_;}
    void clear(){
        // Only at a retired token/request boundary. Captured pointers stay stable.
        set_window(false);
        check(cudaMemset(records_.data,0,record_bytes_));
        check(cudaMemset(dirty_.data,0,slots_*4));
        check(cudaMemset(counters_.data,0,16));check(cudaDeviceSynchronize());
    }
    Stats stats(bool occupancy=false)const{
        std::uint64_t counts[2]{};
        check(cudaMemcpy(counts,counters_.data,16,cudaMemcpyDeviceToHost));
        Stats s{counts[0],counts[1],0};
        if(occupancy){
            std::vector<std::uint32_t> dirty(slots_);
            check(cudaMemcpy(dirty.data(),dirty_.data,slots_*4,cudaMemcpyDeviceToHost));
            for(const auto& kv:entries_){
                const auto& e=kv.second;
                for(unsigned i=0;i<window_;++i)if(dirty[e.slot_offset+i])s.used_bytes+=std::size_t(e.view.stride)*4;
            }
        }
        return s;
    }
};
} // namespace roots::rax2::stock_memo
