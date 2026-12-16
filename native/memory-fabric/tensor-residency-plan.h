#pragma once
#include "tensor-subgraph.h"
#include "adaptive-execution.h"
#include <map>
namespace roots::memory::compute::tensor {
// Compile an immutable working-set manifest from symbolic byte ranges.
// Objects in the source catalog map to region keys in tiered_residency.
// Mutable state (KV, scratch, activations) is intentionally not pageable
// by this pass. No pointers, native handles, or executable images cached.
struct residency_source{uint64_t object;std::string key;bytes length;};
struct residency_interval{std::string key;bytes length;size_t first,last;};
struct residency_program{std::vector<residency_interval> inputs;size_t passes=0;};
inline residency_program compile_residency(const program& p,const std::vector<residency_source>& sources){
    auto plan=compile(p,true);
    std::map<uint64_t,residency_source> catalog;
    std::set<std::string> keys;
    for(auto& s:sources)if(!s.object||s.key.empty()||!s.length||!catalog.emplace(s.object,s).second||!keys.insert(s.key).second)
        throw std::invalid_argument("invalid residency source catalog");
    residency_program out;out.passes=plan.passes.size();
    std::map<uint64_t,size_t> seen;
    for(size_t at=0;at<plan.passes.size();++at){
        auto pass=plan.passes[at];
        for(size_t i=pass.first;i<pass.first+pass.count;++i)
            for(auto a:accesses(p,p.code[i])){
                auto source=catalog.find(a.address.object);
                if(source==catalog.end())continue;
                if(a.mode!=access::read)throw std::invalid_argument("immutable residency source is written");
                check_range(source->second.length,a.address.offset,a.address.bytes);
                auto found=seen.emplace(a.address.object,out.inputs.size());
                if(found.second)out.inputs.push_back({source->second.key,source->second.length,at,at});
                else out.inputs[found.first->second].last=at;
            }
    }
    return out;
}
struct residency_hint{std::string key;bytes length;size_t first,last;};
// Ordered lookahead before a phase starts. Hints are bounded by bytes
// and the owner queue limit; current demanded inputs are not evicted.
// Prefetch is advisory, not an execution dependency or proof of overlap.
inline std::vector<residency_hint> residency_lookahead(const residency_program& plan,size_t current,size_t ahead,bytes budget,size_t limit=16){
    if(current>=plan.passes||!ahead||!limit||limit>32)throw std::invalid_argument("residency lookahead geometry");
    std::vector<residency_hint> hints;
    for(auto& input:plan.inputs){
        if(input.first<current||input.first-current>=ahead||input.length>budget)continue;
        hints.push_back({input.key,input.length,input.first,input.last});
        budget-=input.length;if(hints.size()==limit)break;
    }
    return hints;
}
inline std::vector<std::future<bool>> submit_residency_prefetch(tiered_residency& cache,
        const std::vector<residency_hint>& hints,tiered_residency::tier where){
    if(hints.size()>16)throw std::length_error("residency prefetch queue budget");
    std::vector<std::future<bool>> futures;futures.reserve(hints.size());
    for(auto& hint:hints)futures.push_back(cache.prefetch(hint.key,where));
    return futures;
}
}
