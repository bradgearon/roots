#pragma once
#include "tiered-residency.h"
#include <cmath>
#include <limits>

namespace roots::memory::adaptive {
// Model-specific measurements are supplied by the owner. Unknown routes
// are not guessed. Every enabled implementation must have been qualified
// for the same operation, numerical contract, shape, and input format.
using tier=tiered_residency::tier;
using region_state=tiered_residency::region_state;
using views=std::vector<tiered_residency::region_view>;
struct route {
    std::string name;
    tier where=tier::ram;
    double compute_us=0,queue_us=0,compile_us=0;
    bool qualified=false;
    // Trusted callback: synchronous completion, no borrowed addresses escape.
    std::function<void(fabric&,const views&)> execute;
};
struct link {
    double bytes_per_us=0,setup_us=0;
};
struct costs {link storage_to_ram,ram_to_device;};
struct decision {
    size_t index=0;
    double estimated_us=0;
    bytes storage_bytes=0,promotion_bytes=0;
};
inline bool valid(link l){return std::isfinite(l.bytes_per_us)&&l.bytes_per_us>0&&std::isfinite(l.setup_us)&&l.setup_us>=0;}
inline bool nonnegative(double v){return std::isfinite(v)&&v>=0;}
inline decision choose(const std::vector<region_state>& regions,bytes ram_budget,bytes device_budget,
                       const std::vector<route>& routes,costs c){
    if(regions.empty()||routes.empty()||routes.size()>64||!valid(c.storage_to_ram)||!valid(c.ram_to_device))
        throw std::invalid_argument("adaptive execution configuration");
    bytes total=0;
    for(auto r:regions){
        if(!r.length||r.length>UINT64_MAX-total)throw std::length_error("adaptive region extent");
        total+=r.length;
    }
    std::optional<decision> best;
    for(size_t i=0;i<routes.size();++i){
        const auto& r=routes[i];
        if(!r.qualified)continue;
        if(r.name.empty()||!r.execute||!nonnegative(r.compute_us)||!nonnegative(r.queue_us)||!nonnegative(r.compile_us)||
           (r.where!=tier::ram&&r.where!=tier::device))throw std::invalid_argument("invalid qualified execution route");
        if(total>(r.where==tier::ram?ram_budget:device_budget))continue;
        decision d{i,r.compute_us+r.queue_us+r.compile_us,0,0};
        for(auto input:regions){
            if(r.where==tier::device&&input.device)continue;
            // The current immutable cache reloads clean RAM backing from
            // source; it does not download an evicted backing from VRAM.
            if(!input.ram){
                d.storage_bytes+=input.length;
                d.estimated_us+=c.storage_to_ram.setup_us+double(input.length)/c.storage_to_ram.bytes_per_us;
            }
            if(r.where==tier::device){
                d.promotion_bytes+=input.length;
                d.estimated_us+=c.ram_to_device.setup_us+double(input.length)/c.ram_to_device.bytes_per_us;
            }
        }
        if(!std::isfinite(d.estimated_us))continue;
        if(!best||d.estimated_us<best->estimated_us)best=d;
    }
    if(!best)throw std::length_error("no qualified execution route fits residency");
    return *best;
}
// Returns the owner's future. Placement is recalculated inside the same
// serialized job as demand admission. No speculative execution fallback
// after a callback starts: it might already have produced side effects.
inline auto execute(tiered_residency& cache,std::vector<std::string> keys,
                    std::vector<route> routes,costs c,
                    std::function<void(const route&,const decision&)> report={}){
    struct request {std::vector<route> routes;costs model;decision selected;};
    auto q=std::make_shared<request>(request{std::move(routes),c,{}});
    return cache.use_planned(std::move(keys),
        [q](const auto& regions,bytes ram,bytes device){
            q->selected=choose(regions,ram,device,q->routes,q->model);
            return q->routes[q->selected.index].where;
        },[q,report=std::move(report)](fabric& f,tier t,const views& v){
            const auto& r=q->routes[q->selected.index];
            if(t!=r.where)throw std::logic_error("adaptive placement mismatch");
            r.execute(f,v);
            if(report)report(r,q->selected);
        });
}
// Explicit speculative hints from movement, token planning, or an AOT
// dependency list. The cache rejects prefetch that would evict demand data.
inline auto prefetch(tiered_residency& cache,const std::string& key,tier where){
    return cache.prefetch(key,where);
}
} // namespace roots::memory::adaptive
