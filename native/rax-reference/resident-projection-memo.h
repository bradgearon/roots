#pragma once
// Resident, owner-local tables using the existing RAX exact CUDA memo.
// No model dependency or result/request cache. One immutable model, one
// ordered stream (including serialized child graphs), one numerical build.
// The owner must retire graphs and stream work before destroying this arena.
#include "projection-adapter.h"
#include <cuda_runtime_api.h>
#include <map>
#include <tuple>
#include <memory>
#include <algorithm>
#include <stdexcept>
namespace roots::rax2::projection {
class ResidentMemo {
    struct Allocation {
        void* ptr=nullptr;
        ~Allocation(){if(ptr)(void)cudaFree(ptr);}
        Allocation()=default;Allocation(const Allocation&)=delete;
        bool allocate(std::size_t n){
            if(cudaMalloc(&ptr,n)!=cudaSuccess){(void)cudaGetLastError();return false;}
            if(cudaMemset(ptr,0,n)!=cudaSuccess||cudaDeviceSynchronize()!=cudaSuccess){(void)cudaFree(ptr);ptr=nullptr;(void)cudaGetLastError();return false;}
            return true;
        }
    };
    // Owner registration and exact offset distinguish same-shaped tensors.
    // Address additionally protects against accidental remapping.
    using Key=std::tuple<std::uint64_t,std::uint64_t,std::uintptr_t,
                         unsigned,unsigned,unsigned,unsigned>;
    struct Entry {Allocation data;generic_memo::View view{};unsigned id=0;};
    std::map<Key,std::unique_ptr<Entry>> entries_;
    Allocation control_;
    std::size_t budget_=0,used_=0;
    unsigned slots_per_tensor_=0;
    bool allocation_failed_=false;
    const void* owner_=nullptr;
public:
    struct Bound {generic_memo::View view{};unsigned id=0;};
    struct Stats {std::uint64_t lookups=0,hits=0;std::size_t bytes=0,tensors=0;};
    explicit ResidentMemo(std::size_t budget,unsigned slots=16):budget_(budget),slots_per_tensor_(slots){
        // state[2], enabled, padding, counters[2]
        if(budget_<32||!slots||!control_.allocate(32)){budget_=0;return;}
        used_=32;
    }
    bool available()const noexcept{return control_.ptr!=nullptr;}
    void enable(bool on){
        if(!available())return;
        const std::uint32_t v=on?1:0;
        if(cudaMemcpy(static_cast<std::uint32_t*>(control_.ptr)+2,&v,4,cudaMemcpyHostToDevice)!=cudaSuccess)
            throw std::runtime_error("RAX memo enable");
    }
    Bound bind(const void* owner,std::uint64_t registration,std::uint64_t offset,
               const Binding& b){
        if(!available()||!owner||!registration||!b.qualified||!b.weights||
           b.plan.experts!=1||!memo_route(b.plan.route))return {};
        if(!owner_)owner_=owner;
        if(owner_!=owner)return {};
        const Key key{registration,offset,reinterpret_cast<std::uintptr_t>(b.weights),
            b.plan.type,b.plan.rows,b.plan.cols,unsigned(b.plan.route)};
        auto hit=entries_.find(key);
        if(hit!=entries_.end())return {hit->second->view,hit->second->id};
        const auto words=generic_memo::extent(b.plan.cols,b.plan.rows);
        if(!words||allocation_failed_||entries_.size()>=UINT32_MAX-1)return {};
        // Bound by actual memory, not model layer/projection counts.
        const auto slot_bytes=(words+2)*sizeof(std::uint32_t);
        const auto slots=unsigned(std::min<std::size_t>(slots_per_tensor_,(budget_-used_)/slot_bytes));
        if(!slots)return {};
        const auto size=std::size_t(slots)*slot_bytes;
        auto e=std::make_unique<Entry>();
        if(!e->data.allocate(size)){allocation_failed_=true;return {};}
        auto* base=static_cast<std::uint32_t*>(e->data.ptr);
        auto* ctrl=static_cast<std::uint32_t*>(control_.ptr);
        e->id=unsigned(entries_.size()+1);
        e->view={base,base+std::size_t(slots)*words,
                 reinterpret_cast<std::uint64_t*>(ctrl+4),ctrl,slots,unsigned(words)};
        e->view.enabled=ctrl+2;
        e->view.fingerprints=e->view.dirty+slots;
        const Bound result{e->view,e->id};
        entries_.emplace(key,std::move(e));used_+=size;return result;
    }
    Stats stats()const{
        Stats s{};s.bytes=used_;s.tensors=entries_.size();
        if(available()){
            std::uint64_t counts[2]{};
            if(cudaMemcpy(counts,static_cast<const std::uint32_t*>(control_.ptr)+4,sizeof(counts),
                          cudaMemcpyDeviceToHost)!=cudaSuccess)throw std::runtime_error("RAX memo counters");
            s.lookups=counts[0];s.hits=counts[1];
        }
        return s;
    }
};
} // namespace roots::rax2::projection
