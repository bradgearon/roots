#pragma once
#include "gguf-loader.h"
#ifdef ROOTS_MOBILE_RCT_FULL
#include "rct-graph.h"
#endif
#include <algorithm>
#include <chrono>
#include <memory>
#include <vector>
#include <limits>
namespace roots::mobile {
struct Completion {uint64_t packed_dispatches=0,packed_calls=0;std::string content;unsigned prompt_tokens=0,generated=0,decoded=0;double prefill_ms=0,decode_ms=0;bool stopped=false;};
class GgufSession {
#ifdef ROOTS_MOBILE_RCT_FULL
    std::unique_ptr<PackedGraph> packed_;
#endif
    ggml_backend_dev_t devices_[2]{};
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model_{nullptr,llama_model_free};
    std::unique_ptr<llama_context,decltype(&llama_free)> context_{nullptr,llama_free};
    unsigned capacity_,batch_;
public:
    GgufSession(const std::string& file,bool gpu,unsigned capacity,unsigned threads,unsigned batch,bool rct=false,uint64_t budget=512ull*1024*1024,bool verify_base=false):capacity_(capacity),batch_(std::min(capacity,256u)){
        if(capacity<128||capacity>32768||!threads||threads>32||!batch||batch>32)throw std::invalid_argument("mobile context/threads");
        auto mp=llama_model_default_params();mp.devices=devices_;mp.n_gpu_layers=0;
        if(gpu){devices_[0]=gpu_device();if(!devices_[0])throw std::runtime_error("GPU requested but unavailable");mp.n_gpu_layers=-1;}
        if(rct){
#ifdef ROOTS_MOBILE_RCT_FULL
            if(gpu)throw std::invalid_argument("RCT Vulkan omitted-weight route unavailable");
            packed_=std::make_unique<PackedGraph>(file,threads,budget,verify_base);
            mp.load_mode=LLAMA_LOAD_MODE_MMAP;mp.lazy_mode=LLAMA_LAZY_MODE_OFF;
            mp.use_extra_bufts=false;mp.check_tensors=false;mp.no_host=false;
            {auto scope=packed_->loading();model_.reset(load_gguf((fs::path(file)/"base.gguf").string(),mp));}
            if(!model_)throw std::runtime_error("RCT mapped model load failed");
            packed_->verify_load();
#else
            throw std::runtime_error("RCT full generation not built");
#endif
        }else model_.reset(load_gguf(file,mp));
        if(!model_)throw std::runtime_error("GGUF model load failed");
        auto cp=llama_context_default_params();cp.n_ctx=capacity;cp.n_batch=batch_;cp.n_ubatch=batch_;
        cp.n_threads=threads;cp.n_threads_batch=batch;
#ifdef ROOTS_MOBILE_RCT_FULL
        if(packed_){auto scope=packed_->executing();context_.reset(llama_init_from_model(model_.get(),cp));packed_->rethrow_failure();}
        else
#endif
        context_.reset(llama_init_from_model(model_.get(),cp));
        if(!context_)throw std::runtime_error("GGUF context creation failed");
    }
    std::string device()const{
#ifdef ROOTS_MOBILE_RCT_FULL
        if(packed_)return "rct-packed-cpu-mapped";
#endif
        return devices_[0]?ggml_backend_dev_name(devices_[0]):"CPU";
    }
    uint64_t resident_packed_bytes()const{
#ifdef ROOTS_MOBILE_RCT_FULL
        if(packed_)return packed_->resident_bytes();
#endif
        return 0;
    }
    uint64_t omitted_bytes()const{
#ifdef ROOTS_MOBILE_RCT_FULL
        if(packed_)return packed_->omitted_bytes();
#endif
        return 0;
    }
    bool base_verified()const{
#ifdef ROOTS_MOBILE_RCT_FULL
        if(packed_)return packed_->base_verified();
#endif
        return false;
    }
    Completion complete(const std::string& prompt,unsigned limit){
#ifdef ROOTS_MOBILE_RCT_FULL
        if(packed_){
            auto scope=packed_->executing();const auto before=packed_->dispatches(),calls=packed_->calls();
            try{
                auto r=complete_impl(prompt,limit);packed_->rethrow_failure();
                r.packed_dispatches=packed_->dispatches()-before;r.packed_calls=packed_->calls()-calls;
                require(r.packed_dispatches>0&&r.packed_calls>0,"RCT completion did not execute compressed projections");
                return r;
            }catch(...){packed_->rethrow_failure();throw;}
        }
#endif
        return complete_impl(prompt,limit);
    }
private:
    Completion complete_impl(const std::string& prompt,unsigned limit){
        using clock=std::chrono::steady_clock;
        auto ms=[](auto start){return std::chrono::duration<double,std::milli>(clock::now()-start).count();};
        if(prompt.empty()||prompt.size()>65536||!limit||limit>4096)throw std::invalid_argument("completion bounds");
        auto* ctx=context_.get();auto* vocab=llama_model_get_vocab(model_.get());
        const int count=-llama_tokenize(vocab,prompt.data(),int(prompt.size()),nullptr,0,true,true);
        if(count<=0||unsigned(count)>=capacity_||limit>capacity_-unsigned(count))throw std::invalid_argument("prompt and generation exceed context");
        std::vector<llama_token> ids(count);
        if(llama_tokenize(vocab,prompt.data(),int(prompt.size()),ids.data(),count,true,true)!=count)throw std::runtime_error("tokenization failed");
        llama_synchronize(ctx);llama_memory_clear(llama_get_memory(ctx),true);
        Completion result;result.prompt_tokens=unsigned(count);
        auto start=clock::now();
        for(unsigned i=0;i<ids.size();i+=batch_){
            if(llama_decode(ctx,llama_batch_get_one(ids.data()+i,int(std::min<size_t>(batch_,ids.size()-i))))!=0)throw std::runtime_error("prefill failed");
        }
        llama_synchronize(ctx);result.prefill_ms=ms(start);
        std::unique_ptr<llama_sampler,decltype(&llama_sampler_free)> sampler(llama_sampler_init_greedy(),llama_sampler_free);
        if(!sampler)throw std::runtime_error("sampler creation failed");
        start=clock::now();
        for(unsigned i=0;i<limit;++i){
            const auto token=llama_sampler_sample(sampler.get(),ctx,-1);
            if(llama_vocab_is_eog(vocab,token)){result.stopped=true;break;}
            std::vector<char> piece(256);
            int n=llama_token_to_piece(vocab,token,piece.data(),int(piece.size()),0,true);
            if(n<0){if(n < -65536)throw std::runtime_error("token piece extent");piece.resize(size_t(-n));n=llama_token_to_piece(vocab,token,piece.data(),int(piece.size()),0,true);}
            if(n<0||size_t(n)>piece.size())throw std::runtime_error("token piece failed");
            result.content.append(piece.data(),size_t(n));++result.generated;
            if(i+1==limit)break;
            auto next=token;if(llama_decode(ctx,llama_batch_get_one(&next,1))!=0)throw std::runtime_error("decode failed");
            ++result.decoded;
        }
        llama_synchronize(ctx);result.decode_ms=ms(start);return result;
    }
};
}
