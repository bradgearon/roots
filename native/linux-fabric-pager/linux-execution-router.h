#pragma once
#include "linux-fabric-heap.h"
#include <chrono>
#include <functional>
#include <unordered_map>

namespace roots::memory {
// Dispatch supported operations; no arbitrary CPU instruction translation.
// Single accessor, synchronous ownership handoff, no automatic migration of
// ordinary RAM allocations. No retries after a potentially mutating callback.
class linux_execution_router {
public:
    enum class operation { increment_u32 };
    enum class route { automatic, cpu, native };
    struct request {operation op=operation::increment_u32;unsigned rounds=1;route preference=route::automatic;};
    struct native_result {double setup_ms=0,execution_ms=0;bool cache_hit=false;};
    using backend=std::function<native_result(allocation&,bytes,bytes,const request&)>;
    struct options {bytes minimum_native_work=1024*1024;};
    struct result {
        route selected=route::cpu;
        bytes writeback=0;
        double total_ms=0;
        native_result native{};
    };
private:
    linux_fabric_heap& heap_;
    options opt_;
    // Registry is device AND operation specific; no guessing backend type.
    std::unordered_map<std::string,std::unordered_map<operation,backend>> backends_;
    static void cpu_increment(unsigned char* p,size_t n,unsigned rounds){
        for(unsigned k=0;k<rounds;++k)
            for(size_t j=0;j<n;j+=4){
                uint32_t v;std::memcpy(&v,p+j,4);++v;std::memcpy(p+j,&v,4);
            }
    }
public:
    linux_execution_router(linux_fabric_heap& h,options opt):heap_(h),opt_(opt){}
    void register_backend(std::string device,operation op,backend fn){
        if(device.empty()||!fn)throw std::invalid_argument("invalid execution backend");
        if(!backends_[device].emplace(op,std::move(fn)).second)throw std::invalid_argument("duplicate execution backend");
    }
    result execute(unsigned char* ptr,request req){
        const auto info=heap_.describe(ptr);
        if(req.op!=operation::increment_u32||!req.rounds||info.requested%4)
            throw std::invalid_argument("unsupported operation or geometry");
        const backend* fn=nullptr;
        if(info.space==address_space::device_memory){
            auto dev=backends_.find(info.device);
            if(dev!=backends_.end()){
                auto op=dev->second.find(req.op);
                if(op!=dev->second.end())fn=&op->second;
            }
        }
        if(req.preference==route::native&&!fn)throw std::logic_error("native route unavailable");
        // If backing is GPU-only, avoid faulting the payload to CPU merely
        // because the request is small. If all pages are cached, allow CPU
        // for small work. Cache bytes are a heuristic, not a residency proof.
        const bool enough=info.requested>=opt_.minimum_native_work/req.rounds+
            (opt_.minimum_native_work%req.rounds!=0);
        const bool native=fn&&req.preference!=route::cpu&&
            (req.preference==route::native||info.cached_host<info.requested||enough);
        result out;
        using clock=std::chrono::steady_clock;
        const auto begin=clock::now();
        if(native){
            out.selected=route::native;
            out.writeback=heap_.with_backing_quiescent(ptr,[&](allocation& a,bytes o,bytes n){
                out.native=(*fn)(a,o,n,req);
            });
        }else cpu_increment(ptr,info.requested,req.rounds);
        out.total_ms=std::chrono::duration<double,std::milli>(clock::now()-begin).count();
        return out;
    }
};
}
