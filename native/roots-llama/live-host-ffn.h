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
#include <limits>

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
    // Private immutable GPU copies, never alias scheduler scratch. The
    // enclosing session synchronizes and destroys its context before these
    // entries are freed. Cache admission is bounded, with no unsafe eviction.
    struct entry {
        ggml_context* ctx=nullptr;
        ggml_backend_buffer_t buffer=nullptr;
        ggml_tensor* tensor=nullptr;
        const ggml_tensor* source=nullptr;
        bool attempted=false;
        ~entry(){if(buffer)ggml_backend_buffer_free(buffer);if(ctx)ggml_free(ctx);}
        entry()=default;
        entry(const entry&)=delete;
        entry& operator=(const entry&)=delete;
    };
    std::array<entry,3> cache_;
    uint64_t budget_=0,used_=0;
    std::array<uint64_t,3> host_bytes_{},device_bytes_{},fills_{},hits_{},bypasses_{};
    bool cache_failed_=false;

    bool admit(size_t i,const ggml_tensor* src){
        auto& e=cache_[i];
        if(e.tensor&&e.source==src)return true;
        if(e.source&&e.source!=src){cache_failed_=true;return false;}
        if(e.attempted||!budget_)return false;
        e.attempted=true;
        const auto required=ggml_backend_buft_get_alloc_size(device_buffer_,src);
        if(!required||required>budget_-used_)return false;
        ggml_init_params params{};
        params.mem_size=ggml_tensor_overhead();
        params.no_alloc=true;
        e.ctx=ggml_init(params);
        if(!e.ctx){cache_failed_=true;return false;}
        auto* tensor=ggml_dup_tensor(e.ctx,src);
        if(!tensor){cache_failed_=true;return false;}
        e.buffer=ggml_backend_buft_alloc_buffer(device_buffer_,required);
        if(!e.buffer){cache_failed_=true;return false;}
        const auto allocated=ggml_backend_buffer_get_size(e.buffer);
        if(allocated>budget_-used_||allocated<required){
            ggml_backend_buffer_free(e.buffer);e.buffer=nullptr;
            cache_failed_=true;return false;
        }
        used_+=allocated;
        ggml_backend_buffer_set_usage(e.buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        if(ggml_backend_tensor_alloc(e.buffer,tensor,ggml_backend_buffer_get_base(e.buffer))!=GGML_STATUS_SUCCESS){
            cache_failed_=true;return false;
        }
        // Synchronous first fill publishes fully initialized immutable
        // contents, even if a later decode uses a replacement scheduler.
        ggml_backend_tensor_set(tensor,src->data,0,ggml_nbytes(src));
        e.source=src;e.tensor=tensor;
        ++fills_[i];host_bytes_[i]+=ggml_nbytes(src);
        return true;
    }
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
        const bool was_cached=self.cache_[i].tensor!=nullptr;
        if(self.admit(i,src)){
            // Same-backend D2D follows GGML's existing destination reuse
            // wait. Cache storage is distinct from graph scratch; we never
            // skip a destination write based on a guessed pointer lifetime.
            ggml_backend_tensor_copy_async(backend,backend,self.cache_[i].tensor,dst);
            self.device_bytes_[i]+=n;
            if(was_cached)++self.hits_[i];
        }else{
            ggml_backend_tensor_set_async(backend,dst,src->data,0,n);
            self.host_bytes_[i]+=n;++self.bypasses_[i];
        }
        ++self.copies_[i];self.bytes_[i]+=n;
        return true;
    }
public:
    explicit live_host_ffn(int layer,uint64_t budget=0):layer_(layer),budget_(budget){}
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
    void reset_counts()noexcept{copies_={};bytes_={};host_bytes_={};device_bytes_={};fills_={};hits_={};bypasses_={};rejected_=false;}
    void report(const std::string& label,int round)const{
        if(!enabled())return;
        if(rejected_||!copies_[0]||!copies_[1]||!copies_[2])
            throw std::runtime_error("host FFN copy callback coverage failed; check GGML_OP_OFFLOAD_MIN_BATCH=1");
        if(cache_failed_)throw std::runtime_error("host FFN cache allocation or source identity failed");
        uint64_t host=0,device=0,hits=0,fills=0,bypasses=0;
        for(size_t i=0;i<names_.size();++i){
            if(hits_[i]+fills_[i]+bypasses_[i]!=copies_[i]||fills_[i]>1||
               (cache_[i].tensor&&(bypasses_[i]||host_bytes_[i]!=fills_[i]*ggml_nbytes(cache_[i].tensor)||
               device_bytes_[i]!=bytes_[i]))||
               (!cache_[i].tensor&&(host_bytes_[i]!=bytes_[i]||device_bytes_[i])))
                throw std::runtime_error("host FFN cache accounting failed");
            host+=host_bytes_[i];device+=device_bytes_[i];hits+=hits_[i];
            fills+=fills_[i];bypasses+=bypasses_[i];
            std::cout<<"live_host_ffn model="<<label<<" round="<<round<<" tensor="<<names_[i]
                <<" copies="<<copies_[i]<<" submitted_bytes="<<bytes_[i]
                <<" h2d_bytes="<<host_bytes_[i]<<" d2d_bytes="<<device_bytes_[i]
                <<" fills="<<fills_[i]<<" hits="<<hits_[i]<<" bypasses="<<bypasses_[i]<<std::endl;
        }
        if(budget_){
            if(used_>budget_||(round>1&&fills))throw std::runtime_error("host FFN cache persistence failed");
            std::cout<<"live_host_cache validated=yes model="<<label<<" round="<<round
                <<" budget_bytes="<<budget_<<" allocated_bytes="<<used_
                <<" h2d_bytes="<<host<<" d2d_bytes="<<device<<" fills="<<fills
                <<" hits="<<hits<<" bypasses="<<bypasses<<std::endl;
        }
        std::cout<<"live_host_ffn validated=yes model="<<label<<" round="<<round
            <<" layer="<<layer_<<" copies="<<copies_[0]+copies_[1]+copies_[2]
            <<" submitted_bytes="<<bytes_[0]+bytes_[1]+bytes_[2]
            <<" backend_stream_ordered=yes"<<std::endl;
    }
};
}
