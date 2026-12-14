#include <cuda_runtime.h>
#include <cstdint>
// Input must have passed the RQK1 host directory/extent validation.
// Each lane writes one original GGML word, including the unchanged codes.
namespace {
template<unsigned STRIDE> __global__ void qk_restore(const std::uint32_t* in,std::uint32_t* out,unsigned blocks){
    constexpr unsigned words=STRIDE/4, codes=words-4;
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=blocks*words)return;
    const unsigned b=i/words,k=i%words,tiles=(blocks+255)/256;
    if(k>=4){out[i]=in[tiles+1+b*codes+k-4];return;}
    const unsigned start=in[b/256],j=b%256;
    unsigned result=0;
    #pragma unroll
    for(unsigned lane=0;lane<4;++lane){
        const auto d=in[start+k*4+lane];const unsigned base=d&255,width=(d>>8)&255;
        unsigned delta=0;
        if(width){
            const unsigned at=start+(d>>16),bit=j*width,shift=bit%32;
            const auto v=std::uint64_t(in[at+bit/32])|(std::uint64_t(in[at+bit/32+1])<<32);
            delta=unsigned(v>>shift)&((1u<<width)-1);
        }
        result|=(base+delta)<<(lane*8);
    }
    out[i]=result;
}
}
extern "C" cudaError_t roots_qk_unpack_device(const void* image,void* output,unsigned type,unsigned blocks,cudaStream_t stream){
    if(!image||!output||!blocks||blocks>64u*1024*1024/144||(type!=12&&type!=13))return cudaErrorInvalidValue;
    const auto* src=static_cast<const std::uint32_t*>(image);
    auto* dst=static_cast<std::uint32_t*>(output);
    if(type==12)qk_restore<144><<<(blocks*36+255)/256,256,0,stream>>>(src,dst,blocks);
    else qk_restore<176><<<(blocks*44+255)/256,256,0,stream>>>(src,dst,blocks);
    return cudaGetLastError();
}
