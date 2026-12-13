#pragma once
// Pinned b11960 integration. The upstream scheduler owns destination
// addresses, retirement events, graph allocation and compute streams.
// This deliberately does NOT substitute Fabric addresses for GGML buffers.
#include "llama-context.h"
#include "ggml-backend.h"
#include "llama.h"
#include <array>
#include <string>
#include <stdexcept>
#include <cstring>
#include <iostream>
#include <cstdint>

namespace roots::llama_adapter {
class live_host_ffn {
    int layer_;
    ggml_backend_dev_t device_=nullptr;
    ggml_backend_buffer_type_t host_=nullptr,device_buffer_=nullptr;
    std::string pattern_;
    std::array<std::string,3> names_;
    std::array<llama_model_tensor_buft_override,2> overrides_{};
    std::array<uint64_t,3> copies_{},bytes_{};
    bool rejected_=false;
    static bool copy(ggml_backend_t backend,const ggml_tensor* src,ggml_tensor* dst,
                     ggml_cgraph*,void* user) noexcept {
        auto& self=*static_cast<live_host_ffn*>(user);
        if(!src)return false;
        size_t i=0;
        for(;i<self.names_.size();++i)
            if(std::strcmp(ggml_get_name(src),self.names_[i].c_str())==0)break;
        if(i==self.names_.size())return false;
        // Any unsupported case uses the ordinary scheduler copy; report
        // the failure rather than claiming native transfer qualification.
        if(!dst||!src->data||!dst->data||!src->buffer||!dst->buffer||
           src->view_src||dst->view_src||
           ggml_backend_get_device(backend)!=self.device_||
           ggml_backend_buffer_get_type(src->buffer)!=self.host_||
           !ggml_backend_buffer_is_host(src->buffer)||
           ggml_backend_buffer_get_type(dst->buffer)!=self.device_buffer_||
           src->type!=dst->type||!ggml_is_contiguous(src)||!ggml_is_contiguous(dst)){
            self.rejected_=true;return false;
        }
        for(int j=0;j<GGML_MAX_DIMS;++j)
            if(src->ne[j]!=dst->ne[j]||src->nb[j]!=dst->nb[j]){
                self.rejected_=true;return false;
            }
        const size_t n=ggml_nbytes(src);
        if(!n||n!=ggml_nbytes(dst)||n>UINT64_MAX-self.bytes_[i]||self.copies_[i]==UINT64_MAX){
            self.rejected_=true;return false;
        }
        // The scheduler has already queued the destination reuse wait on
        // this backend. This upload runs on that SAME stream; graph
        // consumers cannot overtake it. Source model storage is immutable
        // and outlives all decode work. No private CUDA pointer adoption.
        ggml_backend_tensor_set_async(backend,dst,src->data,0,n);
        ++self.copies_[i];self.bytes_[i]+=n;
        return true;
    }
public:
    explicit live_host_ffn(int layer):layer_(layer){}
    bool enabled()const noexcept{return layer_>=0;}
    void configure(llama_model_params& mp,ggml_backend_dev_t device){
        if(!enabled())return;
        if(!device)throw std::invalid_argument("stream layer requires CUDA");
        device_=device;
        host_=ggml_backend_dev_host_buffer_type(device);
        device_buffer_=ggml_backend_dev_buffer_type(device);
        if(!host_||!device_buffer_)throw std::runtime_error("CUDA host/device buffer type unavailable");
        const auto prefix="blk."+std::to_string(layer_)+".ffn_";
        names_={prefix+"gate.weight",prefix+"up.weight",prefix+"down.weight"};
        pattern_="^blk\\."+std::to_string(layer_)+"\\.ffn_(gate|up|down)\\.weight$";
        overrides_[0]={pattern_.c_str(),host_};
        overrides_[1]={nullptr,nullptr};
        mp.tensor_buft_overrides=overrides_.data();
    }
    void check_model(const llama_model* model)const{
        if(!enabled())return;
        char arch[64]={},experts[64]={};
        if(llama_model_meta_val_str(model,"general.architecture",arch,sizeof(arch))<=0||
            std::strcmp(arch,"gemma4")!=0)
            throw std::runtime_error("host FFN experiment supports dense gemma4 only");
        const int n=llama_model_meta_val_str(model,"gemma4.expert_count",experts,sizeof(experts));
        if(n>=0&&std::strcmp(experts,"0")!=0)
            throw std::runtime_error("expert model cannot replace stock copy callback");
        if(layer_>=llama_model_n_layer(model))throw std::invalid_argument("stream layer outside model");
    }
    void install(llama_context* ctx){
        if(!enabled())return;
        // Pinned internal getter, no upstream patch. Reinstall before
        // decode in case the context reserved a new scheduler earlier.
        auto sched=ctx->get_sched();
        if(!sched)throw std::runtime_error("live scheduler unavailable");
        ggml_backend_sched_set_copy_callback(sched,copy,this);
    }
    void reset_counts()noexcept{copies_={};bytes_={};rejected_=false;}
    void report(const std::string& label,int round)const{
        if(!enabled())return;
        if(rejected_||!copies_[0]||!copies_[1]||!copies_[2])
            throw std::runtime_error("host FFN copy callback coverage failed; check GGML_OP_OFFLOAD_MIN_BATCH=1");
        for(size_t i=0;i<names_.size();++i)
            std::cout<<"live_host_ffn model="<<label<<" round="<<round<<" tensor="<<names_[i]
                <<" copies="<<copies_[i]<<" submitted_bytes="<<bytes_[i]<<std::endl;
        std::cout<<"live_host_ffn validated=yes model="<<label<<" round="<<round
            <<" layer="<<layer_<<" copies="<<copies_[0]+copies_[1]+copies_[2]
            <<" submitted_bytes="<<bytes_[0]+bytes_[1]+bytes_[2]
            <<" backend_stream_ordered=yes"<<std::endl;
    }
};
}
