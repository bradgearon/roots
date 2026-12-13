#pragma once
#include "affine-graph.h"
#include "compression-cuda.cuh"
namespace roots::memory::affine {
namespace gpu=compression::gpu;
namespace repack_kernels {
struct summary {word bound,invalid;};
inline constexpr word threads=128,warps=threads/32;
static __global__ void analyze(const integer* src,word n,word nb,int delta,repack_op op,
                              descriptor* desc,word* sizes,summary* stats){
    const word b=blockIdx.x*warps+threadIdx.x/32,lane=threadIdx.x%32;
    if(b>=nb)return;
    const word start=b*block_words,len=n-start<block_words?n-start:block_words;
    // Eight values per lane stay in registers across min/max and GCD passes.
    std::int32_t values[8];
    int lo=int(grid_limit),hi=-int(grid_limit);
    bool valid=true;
    for(word j=lane;j<len;j+=32){
        std::int32_t v=0;
        if(!regrid(src[start+j],delta,op.bias,op.relu,v,op.round_grid))valid=false;
        values[j/32]=v;lo=v<lo?v:lo;hi=v>hi?v:hi;
    }
    if(!valid)atomicOr(&stats->invalid,1u);
    for(int k=16;k;k/=2){
        const int l=__shfl_down_sync(0xffffffffu,lo,k),h=__shfl_down_sync(0xffffffffu,hi,k);
        lo=l<lo?l:lo;hi=h>hi?h:hi;
    }
    lo=__shfl_sync(0xffffffffu,lo,0);hi=__shfl_sync(0xffffffffu,hi,0);
    word stride=0;
    for(word j=lane;j<len;j+=32)stride=gcd_word(stride,word(integer(values[j/32])-lo));
    for(int k=16;k;k/=2)stride=gcd_word(stride,__shfl_down_sync(0xffffffffu,stride,k));
    if(!lane){
        const word span=word(integer(hi)-lo);
        const u64 envelope=u64(lo<0?-integer(lo):integer(lo))+span;
        const word high=stride?span/stride:0;
        if(envelope>u64(grid_limit)||high>255){atomicOr(&stats->invalid,2u);desc[b]={0,0,0,0};sizes[b]=0;return;}
        const word bits=output_width(high,op.all_widths);
        desc[b]={lo,stride,0,bits};sizes[b]=(len*bits+31)/32;
        atomicMax(&stats->bound,word(envelope));
    }
}
static __global__ void pack(const integer* src,word n,word nb,int delta,repack_op op,
                            descriptor* desc,const word* offsets,word* payload){
    const word b=blockIdx.x*warps+threadIdx.x/32,lane=threadIdx.x%32;
    if(b>=nb)return;
    // Read the immutable fields individually; lane zero writes offset only.
    const auto base=desc[b].base;const auto stride=desc[b].stride,bits=desc[b].bits;
    const word offset=offsets[b];
    if(!lane)desc[b].offset=offset;
    if(!bits)return;
    const word start=b*block_words,len=n-start<block_words?n-start:block_words;
    const word packed=(len*bits+31)/32;
    for(word j=lane;j<packed;j+=32){
        word v=0;
        for(word k=j*32/bits;k<len&&k*bits<(j+1)*32;++k){
            std::int32_t x=0;
            // Previous analyze pass validated the same immutable input.
            (void)regrid(src[start+k],delta,op.bias,op.relu,x,op.round_grid);
            const word q=word((integer(x)-base)/stride);
            v|=word_contribution(q,k,bits,j);
        }
        payload[offset+j]=v;
    }
}
}
struct repacked_device {
    gpu::buffer<descriptor> desc;
    gpu::buffer<word> payload;
    word data_words;
    state transform;
};
// Only 12 bytes of size/bound/validation metadata are read on the host.
// Source is a device-resident signed accumulator, retained and immutable
// through completion. No dense float or int32 intermediate is allocated.
inline repacked_device repack_accumulator(const integer* source,word n,int exponent,repack_op op,cudaStream_t stream,double inherited=0,double budget=0){
    const double total_error=bounded_output_error(exponent,op,inherited,budget);
    const word nb=blocks(n);if(!source)throw std::invalid_argument("RAC1 null accumulator");
    gpu::buffer<descriptor> desc(nb);gpu::buffer<word> sizes(nb+1),offset(nb+1),payload;
    gpu::buffer<repack_kernels::summary> info(1);gpu::buffer<unsigned char> scratch;
    repack_kernels::summary summary{};word data_words=0;
    const word grid=(nb+repack_kernels::warps-1)/repack_kernels::warps;
    try{
        gpu::check(cudaMemsetAsync(info.get(),0,sizeof(summary),stream),"RAC1 repack status");
        repack_kernels::analyze<<<grid,repack_kernels::threads,0,stream>>>(source,n,nb,exponent-op.exponent,op,desc.get(),sizes.get(),info.get());
        gpu::check(cudaGetLastError(),"RAC1 repack analyze");
        gpu::check(cudaMemsetAsync(sizes.get()+nb,0,4,stream),"RAC1 repack scan sentinel");
        size_t temp=0;
        gpu::check(cub::DeviceScan::ExclusiveSum(nullptr,temp,sizes.get(),offset.get(),int(nb+1),stream),"RAC1 repack scan size");
        scratch=gpu::buffer<unsigned char>(temp);
        gpu::check(cub::DeviceScan::ExclusiveSum(scratch.get(),temp,sizes.get(),offset.get(),int(nb+1),stream),"RAC1 repack scan");
        gpu::check(cudaMemcpyAsync(&summary,info.get(),sizeof(summary),cudaMemcpyDeviceToHost,stream),"RAC1 repack read status");
        gpu::check(cudaMemcpyAsync(&data_words,offset.get()+nb,4,cudaMemcpyDeviceToHost,stream),"RAC1 repack read size");
        gpu::check(cudaStreamSynchronize(stream),"RAC1 repack analysis retired");
        if(summary.invalid)throw std::invalid_argument("RAC1 exact repack rejected: grid or lane envelope");
        if(summary.bound>u64(grid_limit)||data_words>(n+3)/4)throw std::runtime_error("RAC1 repack metadata invalid");
        payload=gpu::buffer<word>(data_words);
        repack_kernels::pack<<<grid,repack_kernels::threads,0,stream>>>(source,n,nb,exponent-op.exponent,op,desc.get(),offset.get(),payload.get());
        gpu::check(cudaGetLastError(),"RAC1 repack");
        gpu::check(cudaStreamSynchronize(stream),"RAC1 repack retired");
    }catch(...){gpu::retire_on_error(stream);throw;}
    return {std::move(desc),std::move(payload),data_words,state(summary.bound,op.exponent,total_error)};
}
}
