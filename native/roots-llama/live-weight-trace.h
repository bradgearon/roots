#pragma once
// Read-only scheduler observation. No tensor contents, raw addresses,
// buffer ownership transfers, or replacement of GGML scheduling.
#include "ggml.h"
#include "ggml-backend.h"
#include <exception>
#include <set>
#include <string>
#include <vector>
#include <ostream>
#include <stdexcept>
#include <cstdint>

namespace roots::llama_adapter {
class live_weight_trace {
    struct observed {
        size_t node;
        std::string op,name,type,buffer;
        uint64_t bytes;
        bool host;
    };
    std::ostream* out_;
    std::string model_;
    bool active_=false;
    size_t nodes_=0,round_=0,decode_=0;
    const char* phase_="";
    std::set<const ggml_tensor*> seen_;
    std::vector<observed> weights_;
    std::exception_ptr failure_;
    static std::string field(const char* value){
        std::string s=value?value:"";
        for(auto& c:s)if(c=='\t'||c=='\n'||c=='\r')c=' ';
        return s;
    }
    void observe(const ggml_tensor* t){
        if(++nodes_>1000000)throw std::length_error("trace node limit");
        if(!t)return;
        for(const auto* src:t->src){
            if(!src)continue;
            // Attribute a view to its backing tensor, not its view extent.
            unsigned depth=0;
            while(src->view_src){
                if(++depth>32)throw std::runtime_error("trace view depth");
                src=src->view_src;
            }
            if(!src->buffer||ggml_backend_buffer_get_usage(src->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS)
                continue;
            if(!seen_.insert(src).second)continue;
            if(weights_.size()>=65536)throw std::length_error("trace weight limit");
            weights_.push_back({nodes_,field(ggml_op_name(t->op)),field(ggml_get_name(src)),
                field(ggml_type_name(src->type)),field(ggml_backend_buffer_name(src->buffer)),
                static_cast<uint64_t>(ggml_nbytes(src)),ggml_backend_buffer_is_host(src->buffer)});
        }
    }
public:
    live_weight_trace(std::ostream* out,std::string model):out_(out),model_(std::move(model)){}
    bool enabled()const noexcept{return out_!=nullptr;}
    void begin(size_t round,size_t decode,const char* phase){
        if(!enabled())return;
        if(active_)throw std::logic_error("nested trace");
        nodes_=0;round_=round;decode_=decode;phase_=phase;
        seen_.clear();weights_.clear();failure_=nullptr;active_=true;
    }
    static bool callback(ggml_tensor* t,bool ask,void* user)noexcept{
        auto& self=*static_cast<live_weight_trace*>(user);
        if(ask&&self.active_&&!self.failure_){
            try{self.observe(t);}catch(...){self.failure_=std::current_exception();}
        }
        // Never request tensor data or a per-node evaluation barrier.
        // The stock scheduler nevertheless synchronizes each split
        // whenever this callback is installed.
        return !ask;
    }
    void end(){
        if(!enabled())return;
        active_=false;seen_.clear();
        if(failure_)std::rethrow_exception(failure_);
        uint64_t host=0,device=0;
        for(const auto& w:weights_){
            auto& sum=w.host?host:device;
            if(w.bytes>UINT64_MAX-sum)throw std::overflow_error("trace byte count");
            sum+=w.bytes;
            *out_<<"weight\t"<<model_<<'\t'<<round_<<'\t'<<phase_<<'\t'<<decode_<<'\t'
                <<w.node<<'\t'<<w.op<<'\t'<<w.name<<'\t'<<w.type<<'\t'<<w.buffer<<'\t'
                <<(w.host?1:0)<<'\t'<<w.bytes<<"\t\t\t\n";
        }
        *out_<<"decode\t"<<model_<<'\t'<<round_<<'\t'<<phase_<<'\t'<<decode_
            <<"\t\t\t\t\t\t\t\t"<<nodes_<<'\t'<<host<<'\t'<<device<<'\n';
        if(!*out_)throw std::runtime_error("write live weight trace");
        weights_.clear();
    }
};
}
