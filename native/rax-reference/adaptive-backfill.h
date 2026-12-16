#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace roots::rax2::backfill {
inline constexpr std::size_t none=std::numeric_limits<std::size_t>::max();
struct Replacement { std::size_t incoming,outgoing; };
inline std::uint64_t update_heat(std::uint64_t previous,std::uint64_t observed){
    const auto decay=previous/2;
    return observed>UINT64_MAX-decay?UINT64_MAX:decay+observed;
}
// Rank only actually observed demand. No future routing information.
// A gain threshold and a bounded batch avoid replacing equally useful
// experts or moving the entire cache after one completion.
inline std::vector<Replacement> choose(const std::vector<std::uint64_t>& heat,
        const std::vector<unsigned char>& resident,std::size_t limit=32,std::uint64_t min_gain=2){
    if(heat.size()!=resident.size()||!min_gain)throw std::invalid_argument("backfill ranking geometry");
    std::vector<std::size_t> hot,cold;
    for(std::size_t i=0;i<heat.size();++i){
        if(resident[i]>1)throw std::invalid_argument("backfill resident flag");
        if(resident[i])cold.push_back(i);
        else if(heat[i])hot.push_back(i);
    }
    const auto count=std::min({limit,hot.size(),cold.size()});
    // Only the leading candidates can enter a bounded DMA batch.
    std::partial_sort(hot.begin(),hot.begin()+count,hot.end(),[&](auto a,auto b){return heat[a]!=heat[b]?heat[a]>heat[b]:a<b;});
    std::partial_sort(cold.begin(),cold.begin()+count,cold.end(),[&](auto a,auto b){return heat[a]!=heat[b]?heat[a]<heat[b]:a<b;});
    std::vector<Replacement> result;
    for(std::size_t i=0;i<count;++i){
        const auto h=hot[i],c=cold[i];
        if(heat[h]<heat[c]||heat[h]-heat[c]<min_gain)break;
        result.push_back({h,c});
    }
    return result;
}
// Hybrid scheduling: short-window executed demand complements the
// retained request-level profile. Require repeated current demand for
// new admissions; a single miss cannot displace a resident expert.
// Saturating arithmetic also handles adversarially large observations.
inline std::uint64_t worker_score(std::uint64_t historical,std::uint64_t recent){
    const auto base=historical/8;
    return recent>(UINT64_MAX-base)/8?UINT64_MAX:base+recent*8;
}
inline std::vector<Replacement> choose_workers(const std::vector<std::uint64_t>& historical,
        const std::vector<std::uint64_t>& recent,const std::vector<unsigned char>& resident,
        std::size_t limit=8){
    if(historical.size()!=recent.size()||recent.size()!=resident.size())
        throw std::invalid_argument("elastic worker ranking geometry");
    std::vector<std::uint64_t> scores(recent.size());
    for(std::size_t i=0;i<scores.size();++i)
        if(resident[i]||recent[i]>=2)scores[i]=worker_score(historical[i],recent[i]);
    return choose(scores,resident,limit,8);
}
// A unified online/boundary ranking avoids two schedulers undoing each
// other's promotions. Protect this request's admissions; require a
// meaningful margin over a resident before spending PCIe bandwidth.
inline std::vector<Replacement> choose_interleaved(const std::vector<std::uint64_t>& historical,
        const std::vector<std::uint64_t>& recent,const std::vector<unsigned char>& resident,
        const std::vector<unsigned char>& protected_slots,std::size_t limit,bool online){
    if(historical.size()!=recent.size()||recent.size()!=resident.size()||resident.size()!=protected_slots.size())
        throw std::invalid_argument("interleaved worker ranking geometry");
    std::vector<std::uint64_t> scores(recent.size());
    for(std::size_t i=0;i<scores.size();++i){
        if(resident[i]&&protected_slots[i])scores[i]=UINT64_MAX;
        else if(resident[i]||!online||recent[i]>=2)
            scores[i]=worker_score(historical[i],recent[i]);
    }
    auto swaps=choose(scores,resident,limit,8);
    std::vector<Replacement> out;
    for(auto change:swaps){
        const auto h=scores[change.incoming],c=scores[change.outgoing];
        if(protected_slots[change.outgoing]||h-c<std::max<std::uint64_t>(8,c/4))continue;
        out.push_back(change);
    }
    return out;
}
// A long previous response must not pin the cache against an entirely
// different working set. Normalize historical demand to a bounded
// prior before mixing it with recent real execution counts.
inline std::vector<std::uint64_t> normalize_history(const std::vector<std::uint64_t>& heat){
    if(heat.empty())return {};
    const auto peak=*std::max_element(heat.begin(),heat.end());
    const auto divisor=std::max<std::uint64_t>(1,peak/128+(peak%128!=0));
    std::vector<std::uint64_t> out(heat.size());
    for(std::size_t i=0;i<heat.size();++i)out[i]=heat[i]/divisor;
    return out;
}
// Linear-memory temporal predictor: only a route observed in consecutive
// retired tokens can earn a speculative next-token bonus. This is not
// a substitute for the model router and cannot select execution IDs.
class TemporalRoutes {
    std::vector<std::uint64_t> stamp_;
    std::vector<unsigned char> streak_;
public:
    explicit TemporalRoutes(std::size_t count):stamp_(count),streak_(count){}
    void observe(std::size_t e,std::uint64_t token){
        if(!token||e>=stamp_.size())throw std::invalid_argument("temporal route extent");
        if(stamp_[e]==token)return;
        streak_[e]=stamp_[e]&&stamp_[e]==token-1?
            static_cast<unsigned char>(std::min<unsigned>(4,streak_[e]+1)):1;
        stamp_[e]=token;
    }
    unsigned bonus(std::size_t e,std::uint64_t token)const noexcept{
        return e<stamp_.size()&&token&&stamp_[e]==token&&streak_[e]>=2?
            std::min<unsigned>(2,streak_[e]-1):0;
    }
};
// Converge to the same hot set as a fresh process restoring the
// profile, preserving copies that already belong to the target.
struct ProfileMoves {
    std::vector<std::size_t> incoming,outgoing;
    std::size_t retained=0;
};
inline ProfileMoves reconcile_profile(const std::vector<std::size_t>& order,
        const std::vector<std::uint64_t>& heat,const std::vector<unsigned char>& resident,
        std::size_t capacity){
    if(heat.size()!=resident.size()||capacity>resident.size()||order.size()>capacity)
        throw std::invalid_argument("profile reconciliation geometry");
    std::vector<unsigned char> wanted(resident.size(),0);
    ProfileMoves out;
    for(auto e:order){
        if(e>=resident.size()||wanted[e]||!heat[e])throw std::invalid_argument("profile target identity");
        wanted[e]=1;
        if(resident[e])++out.retained;
        else out.incoming.push_back(e);
    }
    std::vector<std::size_t> cold;
    std::size_t used=0;
    for(std::size_t e=0;e<resident.size();++e){
        if(resident[e]>1)throw std::invalid_argument("profile resident flag");
        if(resident[e]){
            ++used;
            if(!wanted[e])cold.push_back(e);
        }
    }
    if(used>capacity)throw std::invalid_argument("profile pool extent");
    const auto free=capacity-used;
    const auto victims=out.incoming.size()>free?out.incoming.size()-free:0;
    if(victims>cold.size())throw std::logic_error("profile replacement extent");
    std::sort(cold.begin(),cold.end(),[&](auto a,auto b){
        return heat[a]!=heat[b]?heat[a]<heat[b]:a>b;
    });
    out.outgoing.assign(cold.begin(),cold.begin()+victims);
    return out;
}
// A claim is an allocated or in-flight slot, not proof that its
// address has been published. The caller must retire the old table
// before releasing a slot, and both copy lanes before publishing it.
class Slots {
    std::vector<std::size_t> expert_slot_,owner_,free_;
public:
    Slots(std::size_t entries,std::size_t capacity):expert_slot_(entries,none),owner_(capacity,none){
        if(capacity>entries)throw std::invalid_argument("backfill slot capacity");
        free_.reserve(capacity);
        for(std::size_t i=capacity;i>0;--i)free_.push_back(i-1);
    }
    std::size_t size()const noexcept{return owner_.size()-free_.size();}
    std::size_t capacity()const noexcept{return owner_.size();}
    // Caller retires every owner in the removed suffix before shrinking.
    // Keep all retained slot identities unchanged. Rebuild only free list.
    void resize(std::size_t capacity){
        if(capacity>expert_slot_.size())throw std::invalid_argument("backfill resize capacity");
        for(std::size_t s=capacity;s<owner_.size();++s)
            if(owner_[s]!=none)throw std::logic_error("backfill live tail slot");
        owner_.resize(capacity,none);free_.clear();free_.reserve(capacity);
        for(std::size_t s=capacity;s>0;--s)if(owner_[s-1]==none)free_.push_back(s-1);
    }
    std::size_t slot(std::size_t expert)const{return expert_slot_.at(expert);}
    std::size_t claim(std::size_t expert){
        if(expert_slot_.at(expert)!=none||free_.empty())throw std::logic_error("backfill slot claim");
        const auto s=free_.back();
        if(owner_.at(s)!=none)throw std::logic_error("backfill occupied free slot");
        free_.pop_back();owner_[s]=expert;expert_slot_[expert]=s;return s;
    }
    void release(std::size_t expert){
        const auto s=expert_slot_.at(expert);
        if(s==none||owner_.at(s)!=expert)throw std::logic_error("backfill slot release");
        owner_[s]=none;expert_slot_[expert]=none;free_.push_back(s);
    }
    void check(const std::vector<unsigned char>& resident)const{
        if(resident.size()!=expert_slot_.size())throw std::logic_error("backfill slot coverage");
        std::vector<unsigned char> free(owner_.size(),0);
        for(auto s:free_){
            if(s>=owner_.size()||free[s]||owner_[s]!=none)throw std::logic_error("backfill free list");
            free[s]=1;
        }
        std::size_t n=0;
        for(std::size_t e=0;e<expert_slot_.size();++e){
            const auto s=expert_slot_[e];
            if(s==none){if(resident[e])throw std::logic_error("resident without slot");continue;}
            if(!resident[e]||s>=owner_.size()||owner_[s]!=e||free[s])throw std::logic_error("backfill slot bijection");
            ++n;
        }
        for(std::size_t s=0;s<owner_.size();++s){
            if(free[s])continue;
            const auto e=owner_[s];
            if(e>=expert_slot_.size()||expert_slot_[e]!=s||!resident[e])throw std::logic_error("backfill slot owner");
        }
        if(n!=size())throw std::logic_error("backfill count");
    }
};
} // namespace roots::rax2::backfill
