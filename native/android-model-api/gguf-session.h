#pragma once
#include "gguf-loader.h"
#include <algorithm>
#include <chrono>
#include <memory>
#include <vector>
#include <limits>
namespace roots::mobile {
struct Completion {std::string content;unsigned prompt_tokens=0,generated=0,decoded=0;double prefill_ms=0,decode_ms=0;bool stopped=false;};
class GgufSession {
    ggml_backend_dev_t devices_[2]{};
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model_{nullptr,llama_model_free};
    std::unique_ptr<llama_context,decltype(&llama_free)> context_{nullptr,llama_free};
    unsigned capacity_,batch_;
public:
    GgufSession(const std::string& file,bool gpu,unsigned capacity,unsigned threads,unsigned batch):capacity_(capacity),batch_(std::min(capacity,256u)){
        if(capacity<128||capacity>32768||!threads||threads>32||!batch||batch>32)throw std::invalid_argument("mobile context/threads");
        auto mp=llama_model_default_params();mp.devices=devices_;mp.n_gpu_layers=0;
        if(gpu){devices_[0]=gpu_device();if(!devices_[0])throw std::runtime_error("GPU requested but unavailable");mp.n_gpu_layers=-1;}
        model_.reset(load_gguf(file,mp));if(!model_)throw std::runtime_error("GGUF model load failed");
        auto cp=llama_context_default_params();cp.n_ctx=capacity;cp.n_batch=batch_;cp.n_ubatch=batch_;
        cp.n_threads=threads;cp.n_threads_batch=batch;
        context_.reset(llama_init_from_model(model_.get(),cp));if(!context_)throw std::runtime_error("GGUF context creation failed");
    }
    std::string device()const{return devices_[0]?ggml_backend_dev_name(devices_[0]):"CPU";}
    Completion complete(const std::string& prompt,unsigned limit){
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
