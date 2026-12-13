#pragma once
#include "memory-fabric.h"

namespace roots::memory {
// Scoped immutable batch, fixed equal-size regions, no cross-batch cache
// claim. A plan never grants access: the owner validates every live range
// and holds every source and slot until retirement.
inline constexpr size_t resident_batch_none=SIZE_MAX;
struct resident_batch_step {
    size_t slot,previous_consumer;
    bool copy;
};
inline bool same_resident_source(const address& a,const address& b)noexcept{
    return a.hardware_id==b.hardware_id&&a.space==b.space&&a.registration_id==b.registration_id&&
           a.generation==b.generation&&a.offset==b.offset;
}
// Known ordered dependency list: choose an empty slot, otherwise evict
// the region with the farthest next use. Keep the last consumer index,
// not the last copy index, to protect reuse following a cache hit.
inline std::vector<resident_batch_step> plan_resident_batch(
        const std::vector<address>& sources,size_t slots,bool retain){
    if(sources.empty()||sources.size()>128||!slots||slots>8)
        throw std::invalid_argument("resident batch plan geometry");
    std::vector<size_t> previous(slots,resident_batch_none);
    std::vector<resident_batch_step> plan;plan.reserve(sources.size());
    for(size_t i=0;i<sources.size();++i){
        size_t slot=i%slots;bool copy=true;
        if(retain){
            slot=resident_batch_none;
            for(size_t j=0;j<slots;++j)
                if(previous[j]!=resident_batch_none&&same_resident_source(sources[previous[j]],sources[i])){
                    slot=j;copy=false;break;
                }
            if(copy){
                for(size_t j=0;j<slots;++j)
                    if(previous[j]==resident_batch_none){slot=j;break;}
                if(slot==resident_batch_none){
                    size_t farthest=0;
                    for(size_t j=0;j<slots;++j){
                        size_t next=i+1;
                        while(next<sources.size()&&!same_resident_source(sources[previous[j]],sources[next]))++next;
                        if(slot==resident_batch_none||next>farthest){slot=j;farthest=next;}
                    }
                }
            }
        }
        plan.push_back({slot,previous[slot],copy});
        previous[slot]=i;
    }
    return plan;
}
}
