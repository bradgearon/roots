#pragma once
#include "kv-attention-index.h"
#include <algorithm>
#include <cmath>
#include <set>
#include <tuple>
#include <vector>

namespace roots::rax2::kv::retrieval {
// IGF2BP2-inspired retrieval policy. Payloads remain owned by residency.
// The query-specific bound is the authority; activity is an ordering hint.
struct Candidate {PageId id;double log_mass_upper=index::infinity;double priority=0;};
struct Selection {
    attention::State state;
    std::vector<PageId> evaluated;
    double log_omitted=-index::infinity;
    explicit Selection(std::size_t dims):state(dims){}
};
// Reference planner: evaluate callback must return the complete masked
// state for the same query and immutable page identity. vmax covers ALL
// value vectors (evaluated and omitted). The caller supplies a qualified
// error margin before enabling approximate selection. No payload copying.
template<class Evaluate>
Selection evaluate(std::vector<Candidate> pages,std::size_t dims,double vmax,
                   double tolerance,double numerical_margin,Evaluate&& page_state){
    if(!dims||!std::isfinite(vmax)||vmax<0||!std::isfinite(tolerance)||tolerance<0||
       !std::isfinite(numerical_margin)||numerical_margin<0||numerical_margin>tolerance)
        throw std::invalid_argument("KV selection budget");
    std::set<std::tuple<std::uint64_t,std::uint64_t,std::uint32_t,std::uint32_t,std::uint32_t>> unique;
    for(auto& p:pages){
        if(!p.id.valid()||!unique.emplace(p.id.owner,p.id.page,p.id.layer,p.id.key_head,p.id.value_head).second)
            throw std::invalid_argument("KV selection duplicate/stale page");
        if(std::isnan(p.log_mass_upper))p.log_mass_upper=index::infinity;
        if(!std::isfinite(p.priority))p.priority=0;
    }
    std::stable_sort(pages.begin(),pages.end(),[](const Candidate& a,const Candidate& b){
        if(a.log_mass_upper!=b.log_mass_upper)return a.log_mass_upper>b.log_mass_upper;
        return a.priority>b.priority;
    });
    std::vector<double> suffix(pages.size()+1,-index::infinity);
    for(std::size_t i=pages.size();i>0;--i)suffix[i-1]=index::log_add(pages[i-1].log_mass_upper,suffix[i]);
    Selection out(dims);
    for(std::size_t i=0;i<pages.size();++i){
        if(pages[i].log_mass_upper==-index::infinity)break; // exactly masked
        if(index::may_omit(out.state,suffix[i],vmax,tolerance,numerical_margin)){
            out.log_omitted=suffix[i];break;
        }
        auto state=page_state(pages[i].id);
        out.state.merge(state);out.evaluated.push_back(pages[i].id);
    }
    return out;
}
} // namespace roots::rax2::kv::retrieval
