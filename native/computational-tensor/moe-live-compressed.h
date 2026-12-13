#pragma once
#include "moe-expert-wire.h"
#include "../compressed-interleave/interleave-record.h"
#include "../memory-fabric/transfer-compression/affine-rate-distortion.h"
#include "../memory-fabric/transfer-compression/affine-cpu.h"
#include "ggml.h"
namespace roots::live_rix {
namespace a=roots::memory::affine;
namespace r=a::interleave;
namespace wire=roots::expert_wire;
// One complete selected expert, encoded once, row-tiled to bound
// temporary decoded weights. Pad the K tail to 256, not the native file.
class expert {
    wire::binding binding_;
    wire::service service_;
    a::word padded_;
    struct tile {a::word first,rows;a::image weights;};
    std::vector<tile> resident_;
    a::u64 sequence_=0;
public:
    a::u64 native_bytes=0,wire_bytes=0,inner_bytes=0,request_bytes=0,response_bytes=0;
    double max_tile_nrmse=0;
    expert(const ggml_tensor* w,int id,const unsigned char* source)
      :binding_{1,1,0,std::uint32_t(id),1,a::word(w->ne[0]),a::word(w->ne[1])},
       service_(binding_),padded_((binding_.cols+255u)/256u*256u){
        if(w->type!=GGML_TYPE_Q8_0||!source||id<0||id>=w->ne[2]||
           a::u64(binding_.rows)*padded_>8u*1024u*1024u)
            throw std::invalid_argument("live RIX1 bounded Q8 expert");
        const auto* traits=ggml_get_type_traits(w->type);
        if(!traits||!traits->to_float)throw std::invalid_argument("live RIX1 decoder");
        native_bytes=w->nb[2];
        for(a::word first=0;first<binding_.rows;first+=128){
            const a::word n=std::min<a::word>(128,binding_.rows-first);
            std::vector<float> tile(size_t(n)*padded_,0);
            for(a::word i=0;i<n;++i)
                traits->to_float(source+size_t(first+i)*w->nb[1],tile.data()+size_t(i)*padded_,binding_.cols);
            a::rate_plan planner(tile,{.025,.20,1u<<20,true});
            auto encoded=planner.encode(tile,.025);
            max_tile_nrmse=std::max(max_tile_nrmse,encoded.weight_nrmse);
            auto rec=r::record::prepare(first,n,padded_,encoded.encoded.tensor);
            wire_bytes+=rec.wire_bytes()+48;inner_bytes+=rec.flat_bytes();
            resident_.push_back({first,n,std::move(encoded.encoded.tensor)});
        }
    }
    int id()const{return int(binding_.expert);}
    a::word padded_cols()const{return padded_;}
    a::word rows()const{return binding_.rows;}
    template<class F>void visit_tiles(F f)const{
        for(const auto& t:resident_)f(t.first,t.rows,t.weights);
    }
    bool savings()const{return wire_bytes*100<=native_bytes*95&&inner_bytes*100<=native_bytes*95;}
    std::vector<float> compute(const std::vector<float>& activation){
        if(activation.size()!=binding_.cols)throw std::invalid_argument("live RIX1 activation");
        if(sequence_==(std::numeric_limits<a::u64>::max)())throw std::overflow_error("REX1 sequence");
        const auto sequence=++sequence_;
        const auto request=wire::pack(binding_,sequence,false,activation);
        const auto response=service_.call(request,sequence,[&](const std::vector<float>& in){
            std::vector<float> padded(padded_,0);std::copy(in.begin(),in.end(),padded.begin());
            // REX1 carries original FP32 activations. The resident
            // executable tensor is retained; no per-request decode,
            // dense materialization or activation rate-plan search.
            std::vector<float> y(binding_.rows);
            for(const auto& t:resident_){
                const auto z=a::cpu::matvec_float(t.weights,t.rows,padded_,padded);
                for(a::word j=0;j<t.rows;++j){
                    const float value=float(z[j]);
                    if(!std::isfinite(value))throw std::invalid_argument("live RIX1 nonfinite result");
                    y[t.first+j]=value;
                }
            }
            return y;
        });
        auto out=wire::parse(response,binding_,sequence,true);
        request_bytes+=request.size();response_bytes+=response.size();return out;
    }
};
}
