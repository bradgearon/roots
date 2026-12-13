#pragma once
#ifdef ROOTS_LLAMA_LIVE_GRAPH
#include "gguf.h"
#include <memory>
#include <vector>
#include <string>
#include <stdexcept>
#include <algorithm>
#include <cstdint>

namespace roots::llama_adapter {
struct placement_fit {
    int layers=0;
    uint64_t bytes=0,budget=0;
};
// Dense single-file Qwen2 only. Each individual VMM charge is an
// upper bound on the corresponding packed charge.
inline placement_fit fit_qwen2_suffix(const std::string& path,
    ggml_backend_buffer_type_t buft,int max_layers,uint64_t budget){
    ggml_context* raw=nullptr;
    gguf_init_params params{};params.no_alloc=true;params.ctx=&raw;
    std::unique_ptr<gguf_context,decltype(&gguf_free)> meta(gguf_init_from_file(path.c_str(),params),gguf_free);
    std::unique_ptr<ggml_context,decltype(&ggml_free)> tensors(raw,ggml_free);
    if(!meta||!tensors)throw std::runtime_error("fit GGUF metadata unavailable");
    auto arch=gguf_find_key(meta.get(),"general.architecture");
    auto blocks=gguf_find_key(meta.get(),"qwen2.block_count");
    if(arch<0||gguf_get_kv_type(meta.get(),arch)!=GGUF_TYPE_STRING||
       std::string(gguf_get_val_str(meta.get(),arch))!="qwen2"||
       blocks<0||gguf_get_kv_type(meta.get(),blocks)!=GGUF_TYPE_UINT32||
       gguf_find_key(meta.get(),"split.count")>=0)
        throw std::runtime_error("fit requires single-file dense Qwen2");
    auto experts=gguf_find_key(meta.get(),"qwen2.expert_count");
    if(experts>=0&&(gguf_get_kv_type(meta.get(),experts)!=GGUF_TYPE_UINT32||gguf_get_val_u32(meta.get(),experts)!=0))
        throw std::runtime_error("fit expert model unsupported");
    const auto count=gguf_get_val_u32(meta.get(),blocks);
    if(!count||count>256||max_layers<=0||!budget)throw std::runtime_error("fit invalid bounds");
    std::vector<uint64_t> charges(count);
    for(int64_t i=0;i<gguf_get_n_tensors(meta.get());++i){
        std::string name=gguf_get_tensor_name(meta.get(),i);
        if(name.compare(0,4,"blk.")!=0)continue;
        auto end=name.find('.',4);
        if(end==std::string::npos||end==4)throw std::runtime_error("fit invalid block name");
        for(size_t j=4;j<end;++j)if(name[j]<'0'||name[j]>'9')throw std::runtime_error("fit invalid block index");
        const auto layer=std::stoul(name.substr(4,end-4));
        auto* t=ggml_get_tensor(tensors.get(),name.c_str());
        if(layer>=count||!t||!ggml_is_contiguous(t))throw std::runtime_error("fit invalid block tensor");
        const auto charge=roots_cuda_weight_vmm_size(buft,ggml_backend_buft_get_alloc_size(buft,t));
        if(!charge||charge>UINT64_MAX-charges[layer])throw std::runtime_error("fit charge overflow");
        charges[layer]+=charge;
    }
    placement_fit fit;fit.budget=budget;
    // Never include the output layer in this initial placement route.
    for(uint32_t i=0;i<std::min(count,uint32_t(max_layers));++i){
        const auto charge=charges[count-1-i];
        if(!charge)throw std::runtime_error("fit empty block charge");
        if(charge>fit.budget-fit.bytes)break;
        fit.bytes+=charge;++fit.layers;
    }
    if(!fit.layers)throw std::runtime_error("fit cannot admit one layer");
    return fit;
}
}
#endif
