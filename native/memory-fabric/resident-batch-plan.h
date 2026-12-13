#pragma once
#include "memory-fabric.h"
#include <array>
#include <optional>
#include <cmath>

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

// Warm slot identities refer only to completed, immutable copies owned
// by a session. Previous-consumer indices remain local to this batch.
// A first-use hit has no prior event: the previous batch already drained.
struct warm_resident_batch {
    std::vector<resident_batch_step> steps;
    std::vector<std::optional<address>> final_slots;
};
inline warm_resident_batch plan_warm_resident_batch(
        const std::vector<address>& sources,const std::vector<std::optional<address>>& initial){
    if(sources.empty()||sources.size()>128||initial.empty()||initial.size()>8)
        throw std::invalid_argument("warm resident batch geometry");
    warm_resident_batch out;out.final_slots=initial;out.steps.reserve(sources.size());
    std::vector<size_t> previous(initial.size(),resident_batch_none);
    for(size_t i=0;i<sources.size();++i){
        size_t slot=resident_batch_none;bool copy=true;
        for(size_t j=0;j<initial.size();++j)
            if(out.final_slots[j]&&same_resident_source(*out.final_slots[j],sources[i])){
                slot=j;copy=false;break;
            }
        if(copy){
            for(size_t j=0;j<initial.size();++j)
                if(!out.final_slots[j]){slot=j;break;}
            if(slot==resident_batch_none){
                size_t farthest=0;
                for(size_t j=0;j<initial.size();++j){
                    size_t next=i+1;
                    while(next<sources.size()&&!same_resident_source(*out.final_slots[j],sources[next]))++next;
                    if(slot==resident_batch_none||next>farthest){slot=j;farthest=next;}
                }
            }
        }
        out.steps.push_back({slot,previous[slot],copy});
        previous[slot]=i;out.final_slots[slot]=sources[i];
    }
    return out;
}

// Model two ordered engines and the actual last consumer of each slot.
// These are estimates; neither the planner nor the model implies physical
// engine independence. Measure real schedules before choosing a policy.
struct resident_batch_cost {
    double copy_ms=0,compute_ms=0;
};
struct resident_batch_estimate {
    double wall_ms=0;
    size_t copies=0;
};
inline void validate_batch_cost(resident_batch_cost c){
    if(!std::isfinite(c.copy_ms)||!std::isfinite(c.compute_ms)||
       c.copy_ms<=0||c.compute_ms<=0||c.copy_ms>1e6||c.compute_ms>1e6)
        throw std::invalid_argument("resident batch timing");
}
namespace resident_batch_detail {
struct state {
    std::array<size_t,8> previous{};
    std::array<double,8> finished{};
    double transfer=0,compute=0;
    size_t copies=0;
    std::vector<resident_batch_step> plan;
    state(){previous.fill(resident_batch_none);}
    void advance(size_t i,size_t slot,bool copy,resident_batch_cost c){
        plan.push_back({slot,previous[slot],copy});
        if(copy){
            transfer=std::max(transfer,finished[slot])+c.copy_ms;
            compute=std::max(compute,transfer);
            ++copies;
        }
        // Hits use the already ordered compute stream. Its earlier
        // consumer has waited for the region's original publication.
        compute+=c.compute_ms;
        previous[slot]=i;finished[slot]=compute;
    }
};
inline bool better(const state& a,const state& b){
    if(a.compute!=b.compute)return a.compute<b.compute;
    if(a.copies!=b.copies)return a.copies<b.copies;
    return a.transfer<b.transfer;
}
}
inline resident_batch_estimate estimate_resident_batch(
        const std::vector<address>& sources,size_t slots,
        const std::vector<resident_batch_step>& plan,resident_batch_cost cost){
    validate_batch_cost(cost);
    if(sources.empty()||sources.size()>128||!slots||slots>8||plan.size()!=sources.size())
        throw std::invalid_argument("resident batch estimate geometry");
    resident_batch_detail::state s;
    for(size_t i=0;i<plan.size();++i){
        auto step=plan[i];
        if(step.slot>=slots||step.previous_consumer!=s.previous[step.slot]||
           (!step.copy&&(step.previous_consumer==resident_batch_none||
             !same_resident_source(sources[step.previous_consumer],sources[i]))))
            throw std::invalid_argument("invalid resident batch dependency");
        s.advance(i,step.slot,step.copy,cost);
    }
    return {s.compute,s.copies};
}
// Bounded beam search over hits and alternate copy destinations. Even
// when a hit exists, copying into another slot is an allowed candidate
// so the next operation is not necessarily blocked by the hot slot.
// Compare with both established policies and never return a worse
// modeled schedule than either. Not an exhaustive/global optimum.
inline std::vector<resident_batch_step> plan_resident_batch_timed(
        const std::vector<address>& sources,size_t slots,resident_batch_cost cost,
        size_t beam_width=64){
    validate_batch_cost(cost);
    if(!beam_width||beam_width>128)throw std::invalid_argument("resident beam width");
    auto baseline=plan_resident_batch(sources,slots,false);
    auto retained=plan_resident_batch(sources,slots,true);
    using resident_batch_detail::state;
    std::vector<state> beam(1);
    for(size_t i=0;i<sources.size();++i){
        std::vector<state> next;next.reserve(beam.size()*slots);
        for(const auto& s:beam){
            bool empty_seen=false;
            for(size_t j=0;j<slots;++j){
                const auto prev=s.previous[j];
                if(prev==resident_batch_none){
                    if(empty_seen)continue;
                    empty_seen=true;
                }
                const bool copy=prev==resident_batch_none||!same_resident_source(sources[prev],sources[i]);
                auto candidate=s;candidate.advance(i,j,copy,cost);
                next.push_back(std::move(candidate));
            }
        }
        std::stable_sort(next.begin(),next.end(),resident_batch_detail::better);
        if(next.size()>beam_width)next.resize(beam_width);
        beam=std::move(next);
    }
    auto best=std::move(beam.front().plan);
    auto score=estimate_resident_batch(sources,slots,best,cost);
    for(const auto* alternative:{&baseline,&retained}){
        auto a=estimate_resident_batch(sources,slots,*alternative,cost);
        if(a.wall_ms<score.wall_ms||(a.wall_ms==score.wall_ms&&a.copies<score.copies)){
            best=*alternative;score=a;
        }
    }
    return best;
}

}
