#pragma once
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <vector>
namespace roots::rax2::sampling {
inline float decimal(std::string_view s,float low,float high){
    float value=0;
    const auto r=std::from_chars(s.data(),s.data()+s.size(),value);
    if(s.empty()||r.ec!=std::errc{}||r.ptr!=s.data()+s.size()||!std::isfinite(value)||value<low||value>high)
        throw std::invalid_argument("invalid sampling parameter");
    return value;
}
struct Config {float temperature=0.8f,top_p=0.95f;unsigned top_k=40;};
inline unsigned integer(std::string_view s){
    unsigned value=0;
    const auto r=std::from_chars(s.data(),s.data()+s.size(),value);
    if(s.empty()||r.ec!=std::errc{}||r.ptr!=s.data()+s.size()||value>1048576)
        throw std::invalid_argument("invalid top-k");
    return value;
}
// Materialize only the top-k candidate records. An exact one-pass
// selection, with stable ID tie breaks; no probability approximation.
template<class Candidate> void select(const float* logits,unsigned nv,unsigned k,std::vector<Candidate>& out){
    if(!logits||!nv)throw std::invalid_argument("empty logits");
    out.clear();
    const auto better=[](const Candidate& a,const Candidate& b){
        return a.logit>b.logit||(a.logit==b.logit&&a.id<b.id);
    };
    const unsigned limit=k?std::min(k,nv):nv;
    out.reserve(limit);
    if(limit==nv){
        for(unsigned j=0;j<nv;++j){
            if(!std::isfinite(logits[j]))throw std::invalid_argument("nonfinite native logits");
            out.push_back({static_cast<decltype(Candidate::id)>(j),logits[j],0.f});
        }
        return;
    }
    for(unsigned j=0;j<nv;++j){
        const float value=logits[j];
        if(!std::isfinite(value))throw std::invalid_argument("nonfinite native logits");
        if(out.size()==limit&&value<=out.front().logit)continue; // later ID loses ties
        Candidate candidate{static_cast<decltype(Candidate::id)>(j),value,0.f};
        if(out.size()==limit){std::pop_heap(out.begin(),out.end(),better);out.back()=candidate;}
        else out.push_back(candidate);
        std::push_heap(out.begin(),out.end(),better);
    }
    std::sort_heap(out.begin(),out.end(),better);
}
}
