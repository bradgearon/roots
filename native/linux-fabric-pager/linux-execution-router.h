#pragma once
#ifdef _WIN32
#include "../memory-fabric/memory-fabric.h"
#else
#include "linux-fabric-heap.h"
#endif
#include <chrono>
#include <functional>
#include <unordered_map>

namespace roots::memory {
// Dispatch supported operations; no arbitrary CPU instruction translation.
// Single accessor, synchronous ownership handoff, no automatic migration of
// ordinary RAM allocations. No retries after a potentially mutating callback.
class linux_execution_router {
public:
    enum class operation { increment_u32, affine_u32, sum_u32 };
    enum class route { automatic, cpu, native };
    struct request {operation op=operation::increment_u32;unsigned rounds=1;route preference=route::automatic;uint32_t multiplier=1,addend=1;};
    struct native_result {double setup_ms=0,execution_ms=0;bool cache_hit=false;uint64_t scalar=0;unsigned launches=0;};
    using backend=std::function<native_result(allocation&,bytes,bytes,const request&)>;
    struct options {bytes minimum_native_work=1024*1024;};
    struct affine {uint32_t mul,add;};
    // Compose repeated transforms modulo 2^32 in O(log rounds). One
    // device pass replaces repeated pointwise operations exactly.
    static affine fused_coefficients(const request& r){
        affine out{1,0},base{r.multiplier,r.addend};
        for(auto k=r.rounds;k;k>>=1){
            if(k&1)out={uint32_t(base.mul*out.mul),uint32_t(base.mul*out.add+base.add)};
            base={uint32_t(base.mul*base.mul),uint32_t(base.mul*base.add+base.add)};
        }
        return out;
    }
    struct result {
        route selected=route::cpu;
        bytes writeback=0;
        double total_ms=0;
        native_result native{};
        uint64_t scalar=0;
        bytes result_bytes=0;
    };
#ifndef _WIN32
private:
    linux_fabric_heap& heap_;
    options opt_;
    // Registry is device AND operation specific; no guessing backend type.
    std::unordered_map<std::string,std::unordered_map<operation,backend>> backends_;
    void cpu_execute(unsigned char* p,size_t n,const request& req,result& out){
        if(req.op==operation::sum_u32){
            for(size_t j=0;j<n;j+=4){uint32_t v;std::memcpy(&v,p+j,4);out.scalar+=v;}
            return;
        }
        const bool fused=req.op==operation::affine_u32;
        const auto coeff=fused?fused_coefficients(req):affine{1,1};
        const unsigned passes=fused?1:req.rounds;
        if(!heap_.tracked(p)){
            for(unsigned k=0;k<passes;++k)
                for(size_t j=0;j<n;j+=4){uint32_t v;std::memcpy(&v,p+j,4);v=v*coeff.mul+coeff.add;std::memcpy(p+j,&v,4);}
        }else{
            // Bounded CPU fallback; tracked views are read-only and every
            // changed region goes through the dirty-page API.
            std::vector<unsigned char> temp(std::min(n,size_t(64*1024)));
            for(unsigned k=0;k<passes;++k)for(size_t at=0;at<n;){
                auto len=std::min(temp.size(),n-at);std::memcpy(temp.data(),p+at,len);
                for(size_t j=0;j<len;j+=4){uint32_t v;std::memcpy(&v,temp.data()+j,4);v=v*coeff.mul+coeff.add;std::memcpy(temp.data()+j,&v,4);}
                heap_.write_bytes(p,at,temp.data(),len);at+=len;
            }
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
        if((req.op!=operation::increment_u32&&req.op!=operation::affine_u32&&req.op!=operation::sum_u32)||!req.rounds||info.requested%4||(req.op==operation::sum_u32&&req.rounds!=1))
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
        const unsigned passes=req.op==operation::increment_u32?req.rounds:1;
        const bool enough=info.requested>=opt_.minimum_native_work/passes+
            (opt_.minimum_native_work%passes!=0);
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
            out.scalar=out.native.scalar;
        }else cpu_execute(ptr,info.requested,req,out);
        if(req.op==operation::sum_u32)out.result_bytes=sizeof(out.scalar);
        out.total_ms=std::chrono::duration<double,std::milli>(clock::now()-begin).count();
        return out;
    }
#endif // Linux CPU paging adapter
};
}
