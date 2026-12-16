#pragma once
// Independent operation replay using the existing pinned GGML CUDA backend.
// No model, tokenizer, original GGUF, or RAX admission override.
#include "cognition-bridge.h"
#include "ggml-alloc.h"
#include "llama.h"
#include <memory>
#include <algorithm>
#include <iostream>
#include <cmath>
#include <cstring>

namespace roots::rax2::cognition::bridges {
inline int replay(const std::filesystem::path& path){
    bridge_require(std::filesystem::file_size(path)<=file_cap,"bridge archive budget");
    std::ifstream in(path,std::ios::binary);char magic[8];read(in,magic,8);
    bridge_require(std::string_view(magic,8)=="RAXBRG01","bridge archive magic");
    llama_backend_init();
    struct BackendLifetime{~BackendLifetime(){llama_backend_free();}} lifetime;
    auto dev=ggml_backend_dev_by_name("CUDA0");bridge_require(dev!=nullptr,"CUDA0 unavailable");
    std::unique_ptr<ggml_backend,decltype(&ggml_backend_free)> backend(
        ggml_backend_dev_init(dev,nullptr),ggml_backend_free);
    bridge_require(bool(backend),"bridge replay CUDA backend");
    std::uint64_t records=0,exact_records=0,coordinates=0,exact_coordinates=0;
    while(in.peek()!=std::char_traits<char>::eof()){
        bridge_require(records<record_cap,"bridge record count");auto r=load(in);++records;
        std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(
            ggml_init({1024*1024,nullptr,true}),ggml_free);
        bridge_require(bool(ctx),"bridge graph context");
        auto tensor=[&](const Tensor& t){
            auto* x=ggml_new_tensor(ctx.get(),GGML_TYPE_F32,4,t.shape.data());
            bridge_require(x&&ggml_nbytes(x)==t.values.size()*4,"bridge replay tensor");return x;
        };
        std::vector<ggml_tensor*> x;
        for(const auto& input:r.inputs)x.push_back(tensor(input));
        auto* y=tensor(r.output);y->op=ggml_op(r.op);
        std::memcpy(y->op_params,r.params.data(),sizeof(y->op_params));
        for(unsigned i=0;i<x.size();++i)y->src[i]=x[i];
        bridge_require(ggml_backend_dev_supports_op(dev,y),"CUDA does not support recorded bridge operation");
        auto* graph=ggml_new_graph_custom(ctx.get(),32,false);
        ggml_build_forward_expand(graph,y);
        std::unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)> buffer(
            ggml_backend_alloc_ctx_tensors(ctx.get(),backend.get()),ggml_backend_buffer_free);
        bridge_require(bool(buffer),"bridge replay allocation");
        for(unsigned i=0;i<x.size();++i)ggml_backend_tensor_set(x[i],r.inputs[i].values.data(),0,r.inputs[i].values.size()*4);
        bridge_require(ggml_backend_graph_compute(backend.get(),graph)==GGML_STATUS_SUCCESS,"bridge graph compute");
        ggml_backend_synchronize(backend.get());
        std::vector<float> got(r.output.values.size());ggml_backend_tensor_get(y,got.data(),0,got.size()*4);
        std::size_t same=0;double max_abs=0;
        for(std::size_t i=0;i<got.size();++i){
            bridge_require(std::isfinite(got[i]),"bridge replay nonfinite");
            same+=std::memcmp(&got[i],&r.output.values[i],4)==0;
            max_abs=std::max(max_abs,std::abs(double(got[i])-r.output.values[i]));
        }
        coordinates+=got.size();exact_coordinates+=same;exact_records+=same==got.size();
        std::cout<<"rax_cognition_bridge_case="<<records-1<<" slot="<<r.output.slot
            <<" op="<<ggml_op_name(y->op)<<" inputs=";
        for(unsigned i=0;i<r.inputs.size();++i){if(i)std::cout<<',';std::cout<<r.inputs[i].slot;}
        std::cout<<" exact="<<same<<"/"<<got.size()<<" max_abs="<<max_abs<<std::endl;
    }
    bridge_require(!in.bad()&&records,"empty or unreadable bridge archive");
    std::cout<<"rax_cognition_bridge_replay="<<(records==exact_records?"yes":"no")
        <<" records="<<records<<" exact_records="<<exact_records<<" exact_coordinates="<<exact_coordinates
        <<"/"<<coordinates<<" backend=existing_ggml_cuda model_loaded=no admitted_cognitive_programs=0"<<std::endl;
    return records==exact_records?0:1;
}
}
