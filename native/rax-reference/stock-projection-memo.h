#pragma once
// Experimental stock-compatible Q6_K cache. GPU-local exact records,
// no host branch or per-projection allocation/readback. The model owner
// separately qualifies this route before it may serve user requests.
#include "../roots-llama/roots-stock-memo-hook.h"
#include "gguf.h"
#include "projection-archive.h"
#include "operation-memo-layout.h"
#include "../roots-llama/roots-model-byte-source.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <filesystem>
#include <cstring>
#include <iostream>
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
        unsigned id=0,nx=0,ny=0,op=0;
        std::size_t word_offset=0,slot_offset=0;
        const void* weight=nullptr;
        generic_memo::View view{};
        roots_prism_partial_view partial{};
    };
    std::map<std::string,Entry,std::less<>> entries_;
    Device records_,dirty_,counters_,state_,fingerprints_,scores_;
    Device partial_keys_,partial_valid_,partial_state_,partial_dots_,partial_counters_;
    std::size_t partial_bytes_=0,partial_entries_=0;
    bool prism_=false;
    std::filesystem::path archive_dir_;
    std::unique_ptr<persist::ArchiveFile> archive_lock_;
    std::unique_ptr<projection::ProjectionArchive> archive_;
    std::uint64_t restored_=0,queued_=0;
    bool archive_failed_=false;
    std::uint32_t* enabled_host_=nullptr;
    std::uint32_t* enabled_device_=nullptr;
    std::size_t bytes_=0,slots_=0,record_bytes_=0;
    unsigned window_=0;
    cudaStream_t stream_=nullptr;
    roots_stock_memo_hook hook_{this,bind};
    roots_stock_memo_hook* previous_=nullptr;
    bool installed_=false;
    std::filesystem::path slice_path(const Entry& e)const{
        return archive_dir_/(std::to_string(e.id)+"-"+std::to_string(e.view.stride)+".rax");
    }
    static bool valid(const Entry& e,const std::uint32_t* r){
        if(!r[0]||r[1]!=e.id||r[2]!=e.op||r[3]!=e.nx||r[4]!=e.ny)return false;
        unsigned h=0;
        for(unsigned i=0;i<e.nx;++i)h^=operation_memo::mix(r[generic_memo::header_words+i],i);
        h^=operation_memo::mix(e.id,e.nx)^operation_memo::mix(e.op,e.nx+1)^
           operation_memo::mix(e.ny,e.nx+2)^operation_memo::mix(e.nx,e.nx+3);
        return r[0]==(h?h:1);
    }
    static roots_stock_memo_binding bind(void* user,const ggml_tensor* w,cudaStream_t stream)noexcept{
        auto& self=*static_cast<Cache*>(user);
        if(!stream||(self.stream_&&self.stream_!=stream))return {};
        auto i=self.entries_.find(w->name);
        if(i==self.entries_.end())return {};
        auto& e=i->second;
        if(w->ne[0]!=e.nx||w->ne[1]!=e.ny||roots_stock_memo_operation(w->type)!=e.op||
           (e.weight&&e.weight!=w->data))return {};
        e.weight=w->data;self.stream_=stream;
        return {e.view,e.id,e.op,e.partial};
    }
public:
    struct Stats{std::uint64_t lookups=0,hits=0;std::size_t used_bytes=0;};
    Cache(const char* path,std::uint64_t budget,bool prism=false,std::uint64_t partial_budget=0):prism_(prism){
        // Metadata only; no second weights allocation.
        ggml_context* tensors=nullptr;
        std::unique_ptr<gguf_context,decltype(&gguf_free)> meta(
            roots::model_bytes::metadata(path,gguf_init_params{true,&tensors}),gguf_free);
        std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(tensors,ggml_free);
        if(!meta||!ctx)throw std::runtime_error("stock memo tensor directory");
        std::size_t row_words=0;
        for(int64_t i=0;i<gguf_get_n_tensors(meta.get());++i){
            const auto* name=gguf_get_tensor_name(meta.get(),i);
            const auto* w=ggml_get_tensor(ctx.get(),name);
            if(!w||(prism_?!roots_stock_prism_type(w->type):w->type!=GGML_TYPE_Q6_K)||
               (prism_&&std::string_view(name)=="token_embd.weight")||w->ne[2]!=1||w->ne[3]!=1||
               w->ne[0]<=0||w->ne[1]<=0||i>=0x7fffffff)continue;
            const auto words=generic_memo::extent(std::size_t(w->ne[0]),std::size_t(w->ne[1]),
                prism_?generic_memo::max_partition_record_words:generic_memo::max_record_words);
            if(!words||row_words>SIZE_MAX-words)continue;
            if(entries_.emplace(name,Entry{unsigned(i)+1,unsigned(w->ne[0]),unsigned(w->ne[1]),
                roots_stock_memo_operation(w->type)}).second)row_words+=words;
        }
        if(entries_.empty()||row_words>SIZE_MAX/4)throw std::runtime_error("no eligible stock packed projection tensors");
        std::size_t free=0,total=0;check(cudaMemGetInfo(&free,&total));
        constexpr std::size_t reserve=512ull*1024*1024;
        const auto cap=prism_?std::min<std::uint64_t>(budget,free>reserve?free-reserve:0):
            std::min<std::uint64_t>(budget,64ull*1024*1024);
        const auto row_bytes=row_words*4;
        const unsigned directory_bytes=prism_?12:4;
        if(entries_.size()>SIZE_MAX/directory_bytes||row_bytes>SIZE_MAX-entries_.size()*directory_bytes)
            throw std::runtime_error("stock memo extent");
        const auto per_slot=row_bytes+entries_.size()*directory_bytes;
        window_=unsigned(std::min<std::uint64_t>(prism_?UINT32_MAX-1:32,cap>32?(cap-32)/per_slot:0));
        if(!window_)throw std::runtime_error("stock memo budget below one tensor window");
        record_bytes_=row_bytes*window_;slots_=entries_.size()*window_;
        bytes_=record_bytes_+slots_*directory_bytes+(prism_?32:28);
        if(free<bytes_+256ull*1024*1024)throw std::runtime_error("stock memo GPU headroom");
        try{
            records_.allocate(record_bytes_);dirty_.allocate(slots_*4);counters_.allocate(16);state_.allocate(prism_?12:8);
            if(prism_){fingerprints_.allocate(slots_*4);scores_.allocate(slots_*4);}
            check(cudaHostAlloc(reinterpret_cast<void**>(&enabled_host_),4,cudaHostAllocMapped));
            check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&enabled_device_),enabled_host_,0));
            *enabled_host_=0;
            std::size_t at=0,slot=0;
            for(auto& kv:entries_){
                auto& e=kv.second;const auto stride=unsigned(generic_memo::extent(e.nx,e.ny,
                    prism_?generic_memo::max_partition_record_words:generic_memo::max_record_words));
                e.word_offset=at;e.slot_offset=slot;
                e.view={records_.as<std::uint32_t>()+at,dirty_.as<std::uint32_t>()+slot,
                    counters_.as<std::uint64_t>(),state_.as<std::uint32_t>(),window_,stride};
                e.view.enabled=enabled_device_;e.view.retain=true;
                if(prism_){
                    e.view.fingerprints=fingerprints_.as<std::uint32_t>()+slot;
                    e.view.scores=scores_.as<std::uint32_t>()+slot;
                    e.view.device_local=true;e.view.priority_retention=true;e.view.preserve_on_full=true;
                }
                at+=std::size_t(stride)*window_;slot+=window_;
            }
            if(prism_&&partial_budget){
                // Fixed small multi-entry partitions for selected K blocks.
                // Reserve GPU headroom and admit complete tensor slices only.
                std::size_t available=0,total_memory=0;check(cudaMemGetInfo(&available,&total_memory));
                const auto cap_partial=std::min<std::uint64_t>(partial_budget,
                    available>reserve?available-reserve:0);
                constexpr unsigned slots_per_block=4,max_blocks=4;
                std::size_t key_count=0,dot_count=0,block_count=0;
                std::uint64_t used=16;
                for(auto& kv:entries_){
                    auto& e=kv.second;
                    if(e.ny>65536||e.nx<128)continue; // don't spend the budget on the vocabulary matrix
                    const unsigned blocks=std::min(max_blocks,e.nx/128);
                    const std::uint64_t cost=std::uint64_t(blocks)*(
                        slots_per_block*(128+4+std::uint64_t(e.ny)*4*sizeof(int16_t))+8);
                    if(used>cap_partial||cost>cap_partial-used)continue;
                    used+=cost;e.partial.blocks=blocks;e.partial.slots=slots_per_block;e.partial.rows=e.ny;
                    key_count+=std::size_t(blocks)*slots_per_block;
                    dot_count+=std::size_t(blocks)*slots_per_block*e.ny*4;
                    block_count+=blocks;++partial_entries_;
                }
                if(block_count){
                    partial_keys_.allocate(key_count*128);partial_valid_.allocate(key_count*4);
                    partial_state_.allocate(block_count*8);partial_dots_.allocate(dot_count*sizeof(int16_t));
                    partial_counters_.allocate(16);
                    std::size_t k=0,b=0,d=0;
                    for(auto& kv:entries_){
                        auto& p=kv.second.partial;if(!p.blocks)continue;
                        p.keys=partial_keys_.as<uint32_t>()+k*32;
                        p.valid=partial_valid_.as<uint32_t>()+k;
                        p.state=partial_state_.as<uint32_t>()+b*2;
                        p.dots=partial_dots_.as<int16_t>()+d;
                        p.counters=partial_counters_.as<uint64_t>();p.enabled=enabled_device_;
                        k+=std::size_t(p.blocks)*p.slots;b+=p.blocks;
                        d+=std::size_t(p.blocks)*p.slots*p.rows*4;
                    }
                    partial_bytes_=std::size_t(used);
                    std::cerr<<"rax_prism_partial_memo=yes tensors="<<partial_entries_
                        <<" blocks="<<block_count<<" bytes="<<partial_bytes_
                        <<" slots_per_block="<<slots_per_block<<" persistent=no\n";
                }
            }
            // The first stock graph may run on a nonblocking stream.
            // Finish default-stream initialization before publishing pointers.
            check(cudaDeviceSynchronize());
            previous_=roots_stock_memo_set(&hook_);installed_=true;
        }catch(...){if(enabled_host_)cudaFreeHost(enabled_host_);enabled_host_=nullptr;throw;}
    }
    ~Cache(){
        if(installed_)roots_stock_memo_set(previous_);
        if(archive_){checkpoint(true);archive_.reset();}
        archive_lock_.reset();
        if(enabled_host_)cudaFreeHost(enabled_host_);
    }
    Cache(const Cache&)=delete;Cache& operator=(const Cache&)=delete;
    void reset_stream()noexcept{stream_=nullptr;}
    void set_window(bool on)noexcept{*enabled_host_=on?1u:0u;std::atomic_thread_fence(std::memory_order_seq_cst);}
    unsigned window()const noexcept{return window_;}
    bool continuous()const noexcept{return prism_;}
    std::size_t tensor_count()const noexcept{return entries_.size();}
    bool persistent()const noexcept{return archive_&&!archive_failed_;}
    std::uint64_t restored()const noexcept{return restored_;}
    std::uint64_t queued()const noexcept{return queued_;}
    std::uint64_t saved()const noexcept{return archive_?archive_->saved():0;}
    void configure_archive(const std::filesystem::path& root,const std::string& id){
        if(!prism_||archive_)return;
        archive_dir_=root/id;
        try{
            std::filesystem::create_directories(archive_dir_);
            archive_lock_=std::make_unique<persist::ArchiveFile>(archive_dir_/"owner.lock");
            archive_=std::make_unique<projection::ProjectionArchive>(id);
            std::vector<std::uint32_t> directory(slots_,0);
            std::uint64_t outside=0,rejected=0;
            for(const auto& kv:entries_){
                const auto& e=kv.second;const auto stride=e.view.stride;
                const auto bytes=std::size_t(stride)*4;
                std::vector<std::uint32_t> data(std::size_t(window_)*stride,0);
                archive_->restore(slice_path(e),stride,[&](std::uint64_t slot,const auto& record){
                    if(slot>=window_){++outside;return true;}
                    if(record.size()!=bytes){++rejected;return true;}
                    auto* dst=data.data()+std::size_t(slot)*stride;
                    std::memcpy(dst,record.data(),bytes);
                    if(!valid(e,dst)){std::fill_n(dst,stride,0);++rejected;return true;}
                    directory[e.slot_offset+slot]=dst[0];++restored_;return true;
                });
                if(restored_)check(cudaMemcpy(records_.as<std::uint32_t>()+e.word_offset,
                    data.data(),data.size()*4,cudaMemcpyHostToDevice));
            }
            check(cudaMemcpy(fingerprints_.data,directory.data(),directory.size()*4,cudaMemcpyHostToDevice));
            for(auto& fp:directory)fp=fp?operation_memo::key_priority(fp):0;
            check(cudaMemcpy(scores_.data,directory.data(),directory.size()*4,cudaMemcpyHostToDevice));
            std::cerr<<"rax_prism_memo_restore=yes restored_records="<<restored_<<" outside_window="<<outside
                <<" rejected="<<rejected<<" records_per_tensor="<<window_<<" path="<<archive_dir_<<"\n";
        }catch(const std::exception& e){
            archive_.reset();archive_lock_.reset();archive_failed_=true;restored_=0;
            clear();std::cerr<<"rax_prism_memo_persistence=disabled reason="<<e.what()<<"\n";
        }
    }
    // Snapshot executed, newly retained records only. No file I/O in the
    // CUDA decode loop. On queue pressure leave dirty slots intact and
    // retry after the next request; orderly shutdown drains every slot.
    void checkpoint(bool drain=false)noexcept{
        if(!persistent())return;
        try{
            archive_->ensure_healthy();
            if(drain)check(cudaDeviceSynchronize());
            std::vector<std::uint32_t> dirty(slots_);
            check(cudaMemcpy(dirty.data(),dirty_.data,slots_*4,cudaMemcpyDeviceToHost));
            constexpr std::size_t chunk=8ull*1024*1024;
            for(const auto& kv:entries_){
                const auto& e=kv.second;const auto stride=e.view.stride;const auto bytes=std::size_t(stride)*4;
                unsigned cursor=0;
                while(cursor<window_){
                    projection::ProjectionArchive::Batch batch;batch.path=slice_path(e);batch.words=stride;
                    for(;cursor<window_;++cursor){
                        if(!dirty[e.slot_offset+cursor])continue;
                        if(!batch.slots.empty()&&batch.records.size()+bytes>std::max(chunk,bytes))break;
                        const auto off=batch.records.size();batch.records.resize(off+bytes);
                        check(cudaMemcpy(batch.records.data()+off,records_.as<std::uint32_t>()+e.word_offset+
                            std::size_t(cursor)*stride,bytes,cudaMemcpyDeviceToHost));
                        batch.slots.push_back(cursor);
                    }
                    if(batch.slots.empty())break;
                    const auto accepted=batch.slots;
                    if(drain)archive_->submit(std::move(batch));
                    else if(!archive_->try_submit(std::move(batch)))return;
                    for(auto slot:accepted)dirty[e.slot_offset+slot]=0;
                    check(cudaMemcpy(dirty_.as<std::uint32_t>()+e.slot_offset,dirty.data()+e.slot_offset,
                        std::size_t(window_)*4,cudaMemcpyHostToDevice));
                    queued_+=accepted.size();
                }
            }
        }catch(const std::exception& e){archive_failed_=true;std::cerr<<"rax_prism_memo_persistence=failed reason="<<e.what()<<"\n";}
    }
    std::size_t bytes()const noexcept{return bytes_;}
    std::size_t partial_bytes()const noexcept{return partial_bytes_;}
    std::size_t partial_tensors()const noexcept{return partial_entries_;}
    std::array<std::uint64_t,2> partial_stats()const{
        std::array<std::uint64_t,2> out{};
        if(partial_bytes_)check(cudaMemcpy(out.data(),partial_counters_.data,16,cudaMemcpyDeviceToHost));
        return out;
    }
    void clear(){
        // Only at a retired token/request boundary. Captured pointers stay stable.
        set_window(false);
        check(cudaMemset(records_.data,0,record_bytes_));
        check(cudaMemset(dirty_.data,0,slots_*4));
        if(prism_){check(cudaMemset(fingerprints_.data,0,slots_*4));check(cudaMemset(scores_.data,0,slots_*4));}
        check(cudaMemset(counters_.data,0,16));
        if(partial_bytes_){
            for(auto& kv:entries_){auto& p=kv.second.partial;if(p.blocks)check(cudaMemset(p.valid,0,std::size_t(p.blocks)*p.slots*4));}
            check(cudaMemset(partial_counters_.data,0,16));
        }
        check(cudaDeviceSynchronize());
    }
    Stats stats(bool occupancy=false)const{
        std::uint64_t counts[2]{};
        check(cudaMemcpy(counts,counters_.data,16,cudaMemcpyDeviceToHost));
        Stats s{counts[0],counts[1],0};
        if(occupancy){
            std::vector<std::uint32_t> dirty(slots_);
            check(cudaMemcpy(dirty.data(),prism_?fingerprints_.data:dirty_.data,slots_*4,cudaMemcpyDeviceToHost));
            for(const auto& kv:entries_){
                const auto& e=kv.second;
                for(unsigned i=0;i<window_;++i)if(dirty[e.slot_offset+i])s.used_bytes+=std::size_t(e.view.stride)*4;
            }
        }
        return s;
    }
};
} // namespace roots::rax2::stock_memo
