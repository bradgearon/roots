#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <map>
#include <string>
#include <vector>
namespace roots::rax2::projection_delta {
struct Stats {
    std::uint64_t pairs=0,coordinates=0,changed=0,blocks=0,changed_blocks=0,sparse_pairs=0,exact_pairs=0;
    double difference_sq=0,reference_sq=0;
};
inline bool measure(const std::vector<float>& old,const std::vector<float>& now,Stats& out,unsigned block=32){
    if(old.empty()||old.size()!=now.size()||!block)return false;
    Stats s;s.pairs=1;s.coordinates=now.size();
    bool dirty=false;
    for(std::size_t i=0;i<now.size();++i){
        if(!std::isfinite(old[i])||!std::isfinite(now[i]))return false;
        const bool different=std::bit_cast<std::uint32_t>(old[i])!=std::bit_cast<std::uint32_t>(now[i]);
        s.changed+=different;dirty|=different;
        const double d=double(now[i])-old[i];s.difference_sq+=d*d;s.reference_sq+=double(now[i])*now[i];
        if((i+1)%block==0||i+1==now.size()){++s.blocks;s.changed_blocks+=dirty;dirty=false;}
    }
    s.exact_pairs=s.changed==0;s.sparse_pairs=s.changed*10<=s.coordinates;
    out.pairs+=s.pairs;out.coordinates+=s.coordinates;out.changed+=s.changed;
    out.blocks+=s.blocks;out.changed_blocks+=s.changed_blocks;out.exact_pairs+=s.exact_pairs;out.sparse_pairs+=s.sparse_pairs;
    out.difference_sq+=s.difference_sq;out.reference_sq+=s.reference_sq;return true;
}
// Bounded per-request diagnostic. No output is ever substituted.
class Tracker {
    std::map<std::string,std::vector<float>> previous_;
    Stats stats_;
    unsigned samples_=0;
public:
    bool wants(const std::string& name)const{
        return samples_<1024&&(previous_.count(name)||previous_.size()<64);
    }
    void observe(const std::string& name,std::vector<float> values){
        if(!wants(name))return;
        ++samples_;auto& last=previous_[name];
        if(!last.empty())measure(last,values,stats_);
        last=std::move(values);
    }
    const Stats& stats()const{return stats_;}
    unsigned samples()const{return samples_;}
    std::size_t tensors()const{return previous_.size();}
};
}
