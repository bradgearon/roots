#pragma once
#include "compression-assembly.h"
#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>
#include <cstdlib>
#include <optional>
#include <string>
#include <utility>
namespace roots::memory::compression {
namespace gpu {
inline void check(cudaError_t s,const char* op) {
    if(s!=cudaSuccess)throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(s));
}
template<class T> class buffer {
    T* p_=nullptr;
public:
    buffer()=default;
    explicit buffer(size_t n) {if(n)check(cudaMalloc(reinterpret_cast<void**>(&p_),n*sizeof(T)),"RCP1 allocate");}
    ~buffer(){if(p_)(void)cudaFree(p_);}
    buffer(const buffer&)=delete;
    buffer& operator=(const buffer&)=delete;
    buffer(buffer&& b)noexcept:p_(std::exchange(b.p_,nullptr)){}
    buffer& operator=(buffer&& b)noexcept {
        if(this!=&b){if(p_)(void)cudaFree(p_);p_=std::exchange(b.p_,nullptr);}return *this;
    }
    T* get()const{return p_;}
};
inline constexpr unsigned threads=128,warps=threads/32;
inline unsigned grid(word pages){return (pages+warps-1)/warps;}
static __global__ void analyze(const word* input,word n,word pages,page_desc* desc,word* sizes) {
    const word p=blockIdx.x*warps+threadIdx.x/32,lane=threadIdx.x%32;
    if(p>=pages)return;
    const word start=p*page_words,len=n-start<page_words?n-start:page_words;
    word lo=0xffffffffu,hi=0;
    for(word j=lane;j<len;j+=32) {
        const word v=input[start+j];lo=v<lo?v:lo;hi=v>hi?v:hi;
    }
    for(int k=16;k;k/=2) {
        const word l=__shfl_down_sync(0xffffffffu,lo,k),h=__shfl_down_sync(0xffffffffu,hi,k);
        lo=l<lo?l:lo;hi=h>hi?h:hi;
    }
    if(!lane) {
        const word delta=hi-lo,width=delta==0?0:delta<=255?1:delta<=65535?2:4;
        desc[p]={lo,width};sizes[p]=(len*width+3)/4;
    }
}
static __global__ void pack_kernel(const word* input,word n,word pages,const page_desc* desc,const word* offset,word* data) {
    const word p=blockIdx.x*warps+threadIdx.x/32,lane=threadIdx.x%32;
    if(p>=pages)return;
    const page_desc d=desc[p];if(!d.width)return;
    const word start=p*page_words,len=n-start<page_words?n-start:page_words,per=4/d.width;
    const word packed=(len+per-1)/per;
    for(word k=lane;k<packed;k+=32) {
        word v=0;
        for(word t=0;t<per&&k*per+t<len;++t)
            v|=(input[start+k*per+t]-d.base)<<(t*d.width*8);
        data[offset[p]+k]=v;
    }
}
static __global__ void unpack_kernel(word n,word first,word pages,const page_desc* desc,const word* offset,const word* data,word* out) {
    const word i=blockIdx.x*warps+threadIdx.x/32,lane=threadIdx.x%32;
    if(i>=pages)return;
    const word p=first+i,start=p*page_words,len=n-start<page_words?n-start:page_words;
    const page_desc d=desc[p];const word mask=d.width==1?255u:d.width==2?65535u:0xffffffffu;
    for(word j=lane;j<len;j+=32) {
        const word delta=d.width?(data[offset[p]+j*d.width/4]>>((j*d.width%4)*8))&mask:0;
        out[i*page_words+j]=d.base+delta;
    }
}
// Owner must retain the source/destination, ensure correct extents and prohibit
// concurrent source mutation. Stream must belong to current runtime device.
// Never publish a partially written image, or replay work after submission.
inline void retire_on_error(cudaStream_t stream)noexcept {
    if(cudaStreamSynchronize(stream)!=cudaSuccess)std::abort();
}
}
class device_image {
    word words_=0,pages_=0,data_words_=0;
    int device_=-1;
    gpu::buffer<page_desc> desc_;
    gpu::buffer<word> offset_,data_;
    device_image()=default;
public:
    device_image(device_image&&)=default;
    device_image& operator=(device_image&&)=default;
    device_image(const device_image&)=delete;
    device_image& operator=(const device_image&)=delete;
    std::uint64_t bytes()const {return stored_bytes(pages_,data_words_);}
    word logical_words()const{return words_;}
    // Input is already in device memory (e.g. DMA staging). A rejected pack
    // leaves the original allocation unchanged. Only the final size word
    // crosses to host; neither source nor compressed payload does.
    static std::optional<device_image> execute(pack_u32 op,const word* source,cudaStream_t stream) {
        const auto pages=page_count(op.words);
        if(!source)throw std::invalid_argument("RCP1 null source");
        device_image out;
        out.words_=op.words;out.pages_=pages;
        gpu::check(cudaGetDevice(&out.device_),"RCP1 current device");
        out.desc_=gpu::buffer<page_desc>(pages);
        out.offset_=gpu::buffer<word>(pages+1);
        gpu::buffer<word> sizes(pages+1);
        gpu::buffer<unsigned char> scratch;
        try {
            gpu::analyze<<<gpu::grid(pages),gpu::threads,0,stream>>>(source,op.words,pages,out.desc_.get(),sizes.get());
            gpu::check(cudaGetLastError(),"RCP1 analyze");
            gpu::check(cudaMemsetAsync(sizes.get()+pages,0,sizeof(word),stream),"RCP1 scan sentinel");
            size_t temp=0;
            gpu::check(cub::DeviceScan::ExclusiveSum(nullptr,temp,sizes.get(),out.offset_.get(),int(pages+1),stream),"RCP1 scan size");
            scratch=gpu::buffer<unsigned char>(temp);
            gpu::check(cub::DeviceScan::ExclusiveSum(scratch.get(),temp,sizes.get(),out.offset_.get(),int(pages+1),stream),"RCP1 scan");
            gpu::check(cudaMemcpyAsync(&out.data_words_,out.offset_.get()+pages,sizeof(word),cudaMemcpyDeviceToHost,stream),"RCP1 read size");
            gpu::check(cudaStreamSynchronize(stream),"RCP1 size retired");
            if(out.data_words_>op.words)throw std::runtime_error("RCP1 impossible packed size");
            if(out.bytes()>=std::uint64_t(op.words)*4)return std::nullopt;
            out.data_=gpu::buffer<word>(out.data_words_);
            gpu::pack_kernel<<<gpu::grid(pages),gpu::threads,0,stream>>>(source,op.words,pages,out.desc_.get(),out.offset_.get(),out.data_.get());
            gpu::check(cudaGetLastError(),"RCP1 pack");
            gpu::check(cudaStreamSynchronize(stream),"RCP1 pack retired");
        }catch(...){gpu::retire_on_error(stream);throw;}
        return std::optional<device_image>(std::move(out));
    }
    // Opaque internally generated directory. No untrusted archive import.
    // Caller may DMA the resulting range to RAM after this returns.
    void execute(unpack_u32 op,word* destination,word destination_words,cudaStream_t stream)const {
        int device=-1;gpu::check(cudaGetDevice(&device),"RCP1 current device");
        if(!desc_.get()||device!=device_||!destination||destination_words!=output_words(words_,op))
            throw std::invalid_argument("RCP1 unpack binding");
        try{
            gpu::unpack_kernel<<<gpu::grid(op.pages),gpu::threads,0,stream>>>(words_,op.first_page,op.pages,desc_.get(),offset_.get(),data_.get(),destination);
            gpu::check(cudaGetLastError(),"RCP1 unpack");
            gpu::check(cudaStreamSynchronize(stream),"RCP1 unpack retired");
        }catch(...){gpu::retire_on_error(stream);throw;}
    }
};
}
