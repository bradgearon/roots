#pragma once
// Included in the generated refine-bench source, after fit_scale.
// Preserve dictionary training, correction selection and feedback on CPU.
#include "encoder-cuda.h"
#include <cstdlib>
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
static bool rct_gpu_assign(const std::vector<float>& w,const std::vector<I8>& dict,
    std::vector<U16>& scales,std::vector<U8>& ids){
    if(!rct_cuda_encoder_enabled())return false;
    auto start=Clock::now();
    auto original=scales;
    std::vector<U16> result(scales.size());std::vector<U8> codes(ids.size());
    try{
        roots::rct::encode_gpu::assign(w.data(),scales.size(),unsigned(hessian.size()),
            dict.data(),unsigned(dict.size()/4),hessian.empty()?nullptr:hessian.front().data(),
            original.data(),result.data(),codes.data());
        // Deterministically sample across the complete tile. Check the
        // existing CPU instruction-selection and exact scale representation.
        const auto count=std::min<std::size_t>(16,scales.size());
        for(std::size_t i=0;i<count;++i){
            auto b=count==1?0:i*(scales.size()-1)/(count-1);
            auto scale=original[b];std::array<U8,64> code{};
            rct_cpu_assign_block(w,dict,b,scale,code.data());
            if(scale!=result[b]||!std::equal(code.begin(),code.end(),codes.begin()+b*64))
                throw std::runtime_error("sampled CPU/CUDA assignment differs");
        }
        scales.swap(result);ids.swap(codes);
        std::cout<<"rct_gpu_assign=yes blocks="<<scales.size()<<" sampled_blocks="<<count
            <<" elapsed_ms="<<ms(start)<<" sampled_exact=yes"<<std::endl;
        return true;
    }catch(const std::exception& e){
        // Original buffers have not been modified. Use the canonical
        // encoder for this tile rather than trusting a divergent result.
        std::cerr<<"rct_gpu_assign_fallback=yes reason="<<e.what()<<std::endl;
        return false;
    }
}
