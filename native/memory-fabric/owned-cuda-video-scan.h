#pragma once
// Explicit owned CUDA range fixture. No PID, raw pointer import or foreign
// allocation acquisition. Keep the allocation and context alive for each read.
#include "native-cuda-provider.h"
#include "../docker-fabric/windows-video-scan.h"
#include <iostream>
namespace roots::memory::address_scan {
namespace video=roots::memory::video_scan;
class owned_cuda_range {
    std::shared_ptr<native_cuda_context> context_;
    native_cuda_buffer buffer_;
    native_cuda_ram staging_;
    bytes length_;
    CUdeviceptr base_=0;
    uint64_t reads_=0,copied_=0;
    double copy_ms_=0;
    bool initialized_=false;
public:
    explicit owned_cuda_range(int device,bytes length)
        :context_(std::make_shared<native_cuda_context>(device)),buffer_(context_,length),
         staging_(context_,video::cap),length_(length){
        native_cuda_context::scope scope(*context_);
        const auto ptr=buffer_.native_range(0,length_);
        size_t actual=0;
        native_cuda_check(cuMemGetAddressRange(&base_,&actual,ptr),"query owned CUDA address range");
        if(base_!=ptr||actual<length_)throw std::runtime_error("owned range mismatch");
    }
    owned_cuda_range(const owned_cuda_range&)=delete;
    uint64_t base()const noexcept{return static_cast<uint64_t>(base_);}
    bytes length()const noexcept{return length_;}
    uint64_t reads()const noexcept{return reads_;}
    bytes copied()const noexcept{return copied_;}
    double copy_ms()const noexcept{return copy_ms_;}
    void initialize(const std::vector<unsigned char>& data){
        if(data.size()!=length_)throw std::invalid_argument("fixture initialization size");
        initialized_=false;
        buffer_.write(0,data.data(),data.size());initialized_=true;
    }
    video::sample read(bytes offset,size_t n){
        if(!initialized_)throw std::runtime_error("owned range not initialized");
        if(!n||n>video::cap)throw std::invalid_argument("readback cap");
        check_range(length_,offset,n);
        native_cuda_context::scope scope(*context_);
        auto ptr=buffer_.native_range(offset,n);
        CUdeviceptr base=0;size_t actual=0;
        native_cuda_check(cuMemGetAddressRange(&base,&actual,ptr),"revalidate owned range");
        if(base!=base_||actual<length_||ptr-base!=offset)throw std::runtime_error("owned range changed");
        auto* host=staging_.mapped_write(0,n);
        const auto begin=std::chrono::steady_clock::now();
        native_cuda_check(cuMemcpyDtoH(host,ptr,n),"owned device readback");
        copy_ms_+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
        ++reads_;copied_+=n;
        video::sample result;result.gen="fixture";
        const auto* p=static_cast<const unsigned char*>(host);
        result.data.assign(p,p+n);return result;
    }
};
inline int fixture(int ordinal,video::scan_options options){
    int count=0;
    if(cuInit(0)!=CUDA_SUCCESS||cuDeviceGetCount(&count)!=CUDA_SUCCESS||!count){
        std::cout<<"owned_cuda_fixture=unavailable\n";return 77;
    }
    if(ordinal<0||ordinal>=count)throw std::invalid_argument("CUDA device ordinal unavailable");
    constexpr size_t width=512,height=512,n=width*height*4;
    owned_cuda_range owned(ordinal,n);
    // Known image, not arbitrary process memory. Smooth color variation
    // and opaque alpha let the same heuristic used by the tuner find it.
    std::vector<unsigned char> pixels(n);
    for(size_t y=0;y<height;++y)for(size_t x=0;x<width;++x){
        const size_t i=(y*width+x)*4;
        pixels[i]=static_cast<unsigned char>(x/2);
        pixels[i+1]=static_cast<unsigned char>(y/2);
        pixels[i+2]=static_cast<unsigned char>((x+y)/4);
        pixels[i+3]=255;
    }
    owned.initialize(pixels);
    video::region r;r.name="owned_bgra_fixture";r.gen="fixture";r.instance="fixture";r.length=n;r.hot_length=n;
    std::atomic<bool> stop{false};video::scan_stats stats;
    const auto result=video::scan_ranges({r},[&](const video::region& requested,uint64_t at,size_t count){
        if(requested.name!=r.name||requested.instance!=r.instance||requested.length!=owned.length())
            throw std::invalid_argument("unrecognized owned range");
        return owned.read(at,count);
    },stop,options,&stats);
    bool found=false;
    for(const auto& c:result){
        found|=c.offset==0&&c.f==video::format::bgra&&c.w==width&&c.h==height;
        std::cout<<"candidate allocation="<<c.r.name<<" offset="<<c.offset
                 <<" owned_gpu_va=0x"<<std::hex<<owned.base()+c.offset<<std::dec
                 <<" bytes="<<c.size<<" format="<<video::label(c.f)
                 <<" width="<<c.w<<" height="<<c.h<<" score="<<c.score<<'\n';
    }
    const auto frame=owned.read(0,n);
    if(frame.data!=pixels)throw std::runtime_error("owned frame readback mismatch");
    bool bounds_rejected=false;
    try{(void)owned.read(n-1,2);}catch(const std::exception&){bounds_rejected=true;}
    if(!bounds_rejected)throw std::runtime_error("out-of-range request accepted");
    std::cout<<"source=owned_synthetic_cuda_fixture gpu_va=0x"<<std::hex<<owned.base()<<std::dec
             <<" allocation_bytes="<<owned.length()<<" probes="<<stats.probes_read
             <<" reads="<<owned.reads()<<" copied_bytes="<<owned.copied()
             <<" readback_ms="<<owned.copy_ms()<<" readback_GBps="<<(owned.copy_ms()?owned.copied()/owned.copy_ms()/1e6:0)
             <<" frame_parity=yes bounds_rejected=yes bgra_candidate="<<(found?"yes":"no")
             <<" physical_dma_verified=no external_allocations_read=no\n";
    return stats.read_failures||!found?1:0;
}
}
