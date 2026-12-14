#pragma once
#include "adaptive-execution.h"
#include <set>
namespace roots::memory::adaptive {
// Multiple endpoint placement, using the existing fabric allocation
// registry. Only immutable input replicas may be copied by this helper.
// The trusted caller owns current version identities, endpoint providers,
// outputs, and any stateful graph. Execute inside one exclusive owner job.
struct device_input{std::string key;bytes length;std::vector<address> copies;};
struct device_link{
    std::string from,to;link timing;
    // Synchronous, completion-gated transfer; default fabric transfer
    // may stage through RAM. Direct GPU peer DMA is not assumed.
    std::function<transfer_result(fabric&,const address&,const address&,bytes)> transfer;
};
struct device_route{
    std::string endpoint,name;
    double compute_us=0,queue_us=0,compile_us=0,output_us=0;
    bool qualified=false;
    bytes scratch_reserve=0;
    std::function<void(fabric&,const std::vector<address>&)> execute;
};
struct device_move{size_t input,copy,link_index;};
struct device_decision{size_t route_index=0;double estimated_us=0;bytes move_bytes=0;std::vector<device_move> moves;};
inline device_decision choose_device(fabric& f,const std::vector<device_input>& inputs,
        const std::vector<device_route>& routes,const std::vector<device_link>& links){
    if(inputs.empty()||inputs.size()>4096||routes.empty()||routes.size()>64||links.size()>256)
        throw std::invalid_argument("device placement geometry");
    std::set<std::string> keys;
    for(const auto& input:inputs){
        if(input.key.empty()||!keys.insert(input.key).second||!input.length||input.copies.empty())
            throw std::invalid_argument("device input catalog");
        for(auto& a:input.copies)if(f.remaining(a)<input.length)throw std::invalid_argument("device input range");
    }
    for(auto& l:links)if(l.from.empty()||l.to.empty()||l.from==l.to||!valid(l.timing))
        throw std::invalid_argument("device link timing");
    std::optional<device_decision> best;
    for(size_t r=0;r<routes.size();++r){
        const auto& route=routes[r];if(!route.qualified)continue;
        if(route.endpoint.empty()||route.name.empty()||!route.execute||
           !nonnegative(route.compute_us)||!nonnegative(route.queue_us)||!nonnegative(route.compile_us)||!nonnegative(route.output_us))
            throw std::invalid_argument("qualified device route");
        auto usage=f.stats(route.endpoint);
        bytes free=usage.budget-usage.allocated;
        if(route.scratch_reserve>free)continue;free-=route.scratch_reserve;
        device_decision d;d.route_index=r;d.estimated_us=route.compute_us+route.queue_us+route.compile_us+route.output_us;
        bool feasible=true;
        for(size_t i=0;i<inputs.size();++i){
            const auto& input=inputs[i];
            if(std::any_of(input.copies.begin(),input.copies.end(),[&](auto& a){return a.hardware_id==route.endpoint;}))continue;
            if(input.length>free-d.move_bytes){feasible=false;break;}
            double cheapest=std::numeric_limits<double>::infinity();device_move m{i,0,0};
            for(size_t c=0;c<input.copies.size();++c)for(size_t l=0;l<links.size();++l){
                const auto& edge=links[l];
                if(edge.from!=input.copies[c].hardware_id||edge.to!=route.endpoint)continue;
                double cost=edge.timing.setup_us+double(input.length)/edge.timing.bytes_per_us;
                if(cost<cheapest){cheapest=cost;m={i,c,l};}
            }
            if(!std::isfinite(cheapest)){feasible=false;break;}
            d.move_bytes+=input.length;d.estimated_us+=cheapest;d.moves.push_back(m);
        }
        if(feasible&&std::isfinite(d.estimated_us)&&(!best||d.estimated_us<best->estimated_us))best=std::move(d);
    }
    if(!best)throw std::length_error("no feasible qualified device route");
    return *best;
}
// Ephemeral replicas are released on all exits. No cache entry is published
// after a partial copy. A callback must drain native work even on failure.
// Actual persistent placement is an owner policy, not this helper's job.
inline device_decision execute_device(fabric& f,const std::vector<device_input>& inputs,
        const std::vector<device_route>& routes,const std::vector<device_link>& links){
    auto d=choose_device(f,inputs,routes,links);const auto& route=routes[d.route_index];
    std::vector<address> views(inputs.size()),owned;owned.reserve(d.moves.size());
    struct cleanup{fabric& f;std::vector<address>& owned;~cleanup(){for(auto& a:owned)try{f.release(a);}catch(...){std::terminate();}}} guard{f,owned};
    for(size_t i=0;i<inputs.size();++i)
        for(auto& a:inputs[i].copies)if(a.hardware_id==route.endpoint){views[i]=a;break;}
    for(auto& move:d.moves){
        auto& input=inputs[move.input];auto& edge=links[move.link_index];
        owned.push_back(f.allocate(route.endpoint,input.length));
        const auto& dest=owned.back();const auto& src=input.copies[move.copy];
        auto result=edge.transfer?edge.transfer(f,src,dest,input.length):f.transfer(src,dest,input.length);
        if(result.moved!=input.length)throw std::runtime_error("incomplete device promotion");
        views[move.input]=dest;
    }
    route.execute(f,views);
    return d;
}
}
