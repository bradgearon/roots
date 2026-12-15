#pragma once
#include <cuda_runtime_api.h>
#include <array>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include "cuda-destination.h"

namespace roots::memory {
// Bounded, ordered host-to-device transfer of already packed byte ranges.
// A staging slot cannot be reused until the preceding DMA event retires.
// The consumer is admitted only after the complete upload group retires.
class packed_dma_upload {
    static constexpr std::size_t capacity=8ull*1024*1024;
    struct Slot { unsigned char* host=nullptr; cudaEvent_t done=nullptr; bool busy=false; };
    std::array<Slot,2> slots_{};
    cudaStream_t stream_;
    unsigned cursor_=0;
    std::uint64_t bytes_=0,calls_=0;
    void release() noexcept {
        (void)cudaStreamSynchronize(stream_);
        for(auto& s:slots_){
            if(s.done)(void)cudaEventDestroy(s.done);
            if(s.host)(void)cudaFreeHost(s.host);
        }
    }
public:
    explicit packed_dma_upload(cudaStream_t stream):stream_(stream) {
        if(!stream_)throw std::invalid_argument("packed DMA requires an explicit stream");
        try{
            for(auto& s:slots_){
                cuda_destination_check(cudaMallocHost(reinterpret_cast<void**>(&s.host),capacity),"packed DMA staging");
                cuda_destination_check(cudaEventCreateWithFlags(&s.done,cudaEventDisableTiming),"packed DMA event");
            }
        }catch(...){release();throw;}
    }
    packed_dma_upload(const packed_dma_upload&)=delete;
    packed_dma_upload& operator=(const packed_dma_upload&)=delete;
    ~packed_dma_upload(){release();}
    void append(void* device,const void* source,std::size_t n){
        if(!n)return;
        if(!device||!source)throw std::invalid_argument("packed DMA source/destination");
        auto* dst=static_cast<unsigned char*>(device);
        auto* src=static_cast<const unsigned char*>(source);
        while(n){
            auto& s=slots_[cursor_++%slots_.size()];
            if(s.busy)cuda_destination_check(cudaEventSynchronize(s.done),"packed DMA staging reuse");
            auto count=std::min(n,capacity);
            std::memcpy(s.host,src,count);
            cuda_destination_check(cudaMemcpyAsync(dst,s.host,count,cudaMemcpyHostToDevice,stream_),"packed DMA transfer");
            cuda_destination_check(cudaEventRecord(s.done,stream_),"packed DMA retire");
            s.busy=true;bytes_+=count;++calls_;
            src+=count;dst+=count;n-=count;
        }
    }
    void finish(){
        cuda_destination_check(cudaStreamSynchronize(stream_),"packed DMA consumer admission");
        for(auto& s:slots_)s.busy=false;
    }
    std::uint64_t bytes()const noexcept{return bytes_;}
    std::uint64_t calls()const noexcept{return calls_;}
};
}
