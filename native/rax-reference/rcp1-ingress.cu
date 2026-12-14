// RCP1 device ingress. The host validates the canonical directory and
// chooses raw transfer if the complete representation is larger.
// Output is the original opaque quantized weight bytes, never FP32.
#include <cuda_runtime.h>
#include <cstdint>
namespace {
__global__ void unpack_rcp1(const std::uint32_t* desc,const std::uint32_t* offsets,
                           const std::uint32_t* payload,std::uint32_t* dst,unsigned words){
    const unsigned page=blockIdx.x,j=threadIdx.x,i=page*256u+j;
    if(i>=words)return;
    const auto base=desc[2*page],width=desc[2*page+1];
    unsigned delta=0;
    if(width){
        const auto k=j*width;
        const auto mask=width==1?255u:width==2?65535u:0xffffffffu;
        delta=(payload[offsets[page]+k/4]>>((k%4)*8))&mask;
    }
    dst[i]=base+delta;
}
}
extern "C" cudaError_t roots_rcp1_unpack_device(const void* encoded,void* output,unsigned words,
                                                unsigned pages,cudaStream_t stream){
    if(!encoded||!output||!words||pages!=(words+255u)/256u||words>(1u<<28))return cudaErrorInvalidValue;
    const auto* desc=static_cast<const std::uint32_t*>(encoded);
    const auto* offsets=desc+2*pages;
    const auto* payload=offsets+pages+1;
    unpack_rcp1<<<pages,256,0,stream>>>(desc,offsets,payload,static_cast<std::uint32_t*>(output),words);
    return cudaGetLastError();
}
