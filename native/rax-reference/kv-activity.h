#pragma once
#include "kv-page.h"
#include <cmath>
#include <cstdint>

namespace roots::rax2::kv::arc {
// Arc-inspired measured consequences, not a second numerical cache.
// The journal/owner is responsible for persisting these fields with full
// identity and schema; no disk I/O or autonomous admission in this service.
struct ActivityTrace {
    PageId page{},predecessor{};
    std::uint64_t operation=0,activation_signature=0,tick=0;
    double attention_mass=0,retrieval_cost_us=0;
};
struct Sensitization {
    PageId page{};
    std::uint64_t tick=0,observations=0;
    double mass=0,coactivation=0,retrieval_cost_us=0;
    explicit Sensitization(PageId id):page(id){}
    bool observe(const ActivityTrace& trace,double half_life)noexcept{
        if(!page.valid()||trace.page!=page||!trace.operation||trace.tick<=tick||
           !std::isfinite(half_life)||half_life<=0||!std::isfinite(trace.attention_mass)||
           trace.attention_mass<0||trace.attention_mass>1||!std::isfinite(trace.retrieval_cost_us)||
           trace.retrieval_cost_us<0||observations==UINT64_MAX)return false;
        const double decay=observations?std::exp2(-double(trace.tick-tick)/half_life):0;
        const double related=trace.predecessor.valid()&&trace.predecessor.owner==page.owner&&trace.predecessor!=page?1.0:0.0;
        mass=decay*mass+(1-decay)*trace.attention_mass;
        coactivation=decay*coactivation+(1-decay)*related*trace.attention_mass;
        retrieval_cost_us=decay*retrieval_cost_us+(1-decay)*trace.retrieval_cost_us;
        tick=trace.tick;++observations;return true;
    }
    // Only a prefetch/scheduling hint. Never used to prove irrelevance.
    double priority(std::uint64_t now,double half_life)const noexcept{
        if(!observations||now<tick||!std::isfinite(half_life)||half_life<=0)return 0;
        return std::exp2(-double(now-tick)/half_life)*(mass+coactivation)*std::log1p(retrieval_cost_us);
    }
};
} // namespace roots::rax2::kv::arc
