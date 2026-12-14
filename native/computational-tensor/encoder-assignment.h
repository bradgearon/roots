#pragma once
// Included in the generated refine-bench source, after fit_scale.
// Preserve dictionary training, correction selection and feedback on CPU.
#include "encoder-cuda.h"
#include <cstdlib>
#include <future>
#include <string>
#include <string_view>
static bool rct_cuda_encoder_enabled(){
    const char* mode=std::getenv("ROOTS_RCT_ENCODER");
    return mode&&std::string_view(mode)=="cuda";
}
static void rct_cpu_assign_block(const std::vector<float>& w,const std::vector<I8>& dict,
    std::size_t b,U16& scale,U8* ids){
    auto* x=w.data()+b*256;
    for(unsigned iter=0;iter<3;++iter){
        for(unsigned g=0;g<64;++g)ids[g]=U8(nearest(normalized(x+4*g,decode(scale)),dict,nullptr,metric(unsigned(b*64+g))));
        if(iter<2)scale=fit_scale(x,dict,{},ids,nullptr,scale,b);
    }
}
static unsigned rct_encoder_cpu_share(){
    const char* value=std::getenv("ROOTS_RCT_CPU_SHARE");
    if(!value)return 10;
    std::size_t used=0;auto n=std::stoul(value,&used);
    require(used==std::string_view(value).size()&&n<=50,"RCT CPU share must be 0..50");
    return unsigned(n);
}
static bool rct_gpu_assign(const std::vector<float>& w,const std::vector<I8>& dict,
    std::vector<U16>& scales,std::vector<U8>& ids){
    if(!rct_cuda_encoder_enabled())return false;
    auto start=Clock::now();
    auto original=scales;
    std::vector<U16> result(scales.size());std::vector<U8> codes(ids.size());
    const auto cpu_share=rct_encoder_cpu_share();
    try{
        // Independent blocks: GPU owns a prefix; CPU owns a disjoint suffix.
        // Keep global group indices on the CPU and the zero-based GPU prefix,
        // so both apply the identical calibrated Hessian.
        const auto cpu_blocks=scales.size()>=128?scales.size()*cpu_share/100:0;
        const auto gpu_blocks=scales.size()-cpu_blocks;
        double cpu_ms=0,gpu_ms=0,join_ms=0;
        std::future<double> cpu;
        if(cpu_blocks)cpu=std::async(std::launch::async,[&]{
            auto t=Clock::now();
            for(std::size_t b=gpu_blocks;b<scales.size();++b){
                result[b]=original[b];rct_cpu_assign_block(w,dict,b,result[b],codes.data()+b*64);
            }
            return ms(t);
        });
        auto gpu_start=Clock::now();
        roots::rct::encode_gpu::assign(w.data(),gpu_blocks,unsigned(hessian.size()),
            dict.data(),unsigned(dict.size()/4),hessian.empty()?nullptr:hessian.front().data(),
            original.data(),result.data(),codes.data());
        gpu_ms=ms(gpu_start);
        auto join=Clock::now();if(cpu.valid())cpu_ms=cpu.get();join_ms=ms(join);
        // Deterministically sample across the complete tile. Check the
        // existing CPU instruction-selection and exact scale representation.
        const auto count=std::min<std::size_t>(16,gpu_blocks);
        for(std::size_t i=0;i<count;++i){
            auto b=count==1?0:i*(gpu_blocks-1)/(count-1);
            auto scale=original[b];std::array<U8,64> code{};
            rct_cpu_assign_block(w,dict,b,scale,code.data());
            if(scale!=result[b]||!std::equal(code.begin(),code.end(),codes.begin()+b*64))
                throw std::runtime_error("sampled CPU/CUDA assignment differs");
        }
        scales.swap(result);ids.swap(codes);
        std::cout<<"rct_gpu_assign=yes blocks="<<scales.size()<<" sampled_blocks="<<count
            <<" cpu_blocks="<<cpu_blocks<<" gpu_blocks="<<gpu_blocks<<" cpu_ms="<<cpu_ms<<" gpu_ms="<<gpu_ms
            <<" join_ms="<<join_ms<<" parallel="<<(cpu_blocks?"yes":"no")
            <<" elapsed_ms="<<ms(start)<<" sampled_exact=yes"<<std::endl;
        return true;
    }catch(const std::exception& e){
        // Original buffers have not been modified. Use the canonical
        // encoder for this tile rather than trusting a divergent result.
        std::cerr<<"rct_gpu_assign_fallback=yes reason="<<e.what()<<std::endl;
        return false;
    }
}
