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
inline std::vector<Replacement> choose_typed(const std::vector<std::uint64_t>& heat,
        const std::vector<unsigned char>& resident,const std::vector<std::size_t>& classes,
        std::size_t limit=32,std::uint64_t min_gain=2){
    if(heat.size()!=classes.size()||resident.size()!=classes.size())throw std::invalid_argument("typed ranking extent");
    if(classes.empty())return {};
    std::vector<std::vector<std::size_t>> ids(*std::max_element(classes.begin(),classes.end())+1);
    for(std::size_t i=0;i<classes.size();++i)ids[classes[i]].push_back(i);
    std::vector<Replacement> out;
    for(const auto& group:ids){
        std::vector<std::uint64_t> scores;std::vector<unsigned char> flags;
        for(auto i:group){scores.push_back(heat[i]);flags.push_back(resident[i]);}
        for(auto x:choose(scores,flags,limit,min_gain))out.push_back({group[x.incoming],group[x.outgoing]});
    }
    std::stable_sort(out.begin(),out.end(),[&](auto x,auto y){
        return heat[x.incoming]-heat[x.outgoing]>heat[y.incoming]-heat[y.outgoing];});
    if(out.size()>limit)out.resize(limit);
    return out;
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
        const std::vector<unsigned char>& protected_slots,std::size_t limit,bool online,const std::vector<std::size_t>* classes=nullptr){
    if(historical.size()!=recent.size()||recent.size()!=resident.size()||resident.size()!=protected_slots.size())
        throw std::invalid_argument("interleaved worker ranking geometry");
    std::vector<std::uint64_t> scores(recent.size());
    for(std::size_t i=0;i<scores.size();++i){
        if(resident[i]&&protected_slots[i])scores[i]=UINT64_MAX;
        else if(resident[i]||!online||recent[i]>=2)
            scores[i]=worker_score(historical[i],recent[i]);
    }
    auto swaps=classes?choose_typed(scores,resident,*classes,limit,8):choose(scores,resident,limit,8);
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
inline ProfileMoves reconcile_typed(const std::vector<std::size_t>& order,
        const std::vector<std::uint64_t>& heat,const std::vector<unsigned char>& resident,
        const std::vector<std::size_t>& classes,const std::vector<std::size_t>& quotas){
    if(heat.size()!=classes.size()||resident.size()!=classes.size())throw std::invalid_argument("typed profile extent");
    std::vector<std::vector<std::size_t>> ids(quotas.size()),wanted(quotas.size());
    std::vector<std::size_t> local(classes.size());
    for(std::size_t i=0;i<classes.size();++i){auto& v=ids.at(classes[i]);local[i]=v.size();v.push_back(i);}
    for(auto e:order)wanted.at(classes.at(e)).push_back(local[e]);
    ProfileMoves out;
    for(std::size_t k=0;k<quotas.size();++k){
        std::vector<std::uint64_t> scores;std::vector<unsigned char> flags;
        for(auto i:ids[k]){scores.push_back(heat[i]);flags.push_back(resident[i]);}
        auto moves=reconcile_profile(wanted[k],scores,flags,quotas[k]);out.retained+=moves.retained;
        for(auto i:moves.incoming)out.incoming.push_back(ids[k][i]);
        for(auto i:moves.outgoing)out.outgoing.push_back(ids[k][i]);
    }
    return out;
}
// A claim is an allocated or in-flight slot, not proof that its
// address has been published. The caller must retire the old table
// before releasing a slot, and both copy lanes before publishing it.
class Slots {
    std::vector<std::size_t> expert_slot_,owner_,expert_class_,slot_class_;
    std::vector<std::vector<std::size_t>> free_{1};
    std::size_t used_=0;
public:
    Slots(std::size_t entries,std::size_t capacity):expert_slot_(entries,none),expert_class_(entries,0){append(capacity,0);}
    void set_classes(const std::vector<std::size_t>& classes,std::size_t count){
        if(!owner_.empty()||classes.size()!=expert_slot_.size()||!count)throw std::invalid_argument("slot classes");
        for(auto c:classes)if(c>=count)throw std::invalid_argument("expert class");
        expert_class_=classes;free_.resize(count);
    }
    void append(std::size_t count,std::size_t kind){
        const auto first=owner_.size();
        if(kind>=free_.size()||count>expert_slot_.size()-first)throw std::invalid_argument("slot capacity");
        owner_.resize(first+count,none);slot_class_.resize(first+count,kind);
        for(std::size_t s=first+count;s>first;--s)free_[kind].push_back(s-1);
    }
    std::size_t size()const noexcept{return used_;}
    std::size_t capacity()const noexcept{return owner_.size();}
    // Caller retires every owner in the removed suffix before shrinking.
    // Keep all retained slot identities unchanged. Rebuild only free list.
    void resize(std::size_t capacity){
        if(capacity>expert_slot_.size())throw std::invalid_argument("backfill resize capacity");
        for(std::size_t s=capacity;s<owner_.size();++s)
            if(owner_[s]!=none)throw std::logic_error("backfill live tail slot");
        if(capacity>owner_.size()){append(capacity-owner_.size(),0);return;}
        owner_.resize(capacity);slot_class_.resize(capacity);
        for(auto& f:free_)f.clear();
        for(std::size_t s=capacity;s>0;--s)if(owner_[s-1]==none)free_[slot_class_[s-1]].push_back(s-1);
    }
    std::size_t slot(std::size_t expert)const{return expert_slot_.at(expert);}
    std::size_t claim(std::size_t expert){
        auto& f=free_.at(expert_class_.at(expert));
        if(expert_slot_.at(expert)!=none||f.empty())throw std::logic_error("backfill slot claim");
        const auto s=f.back();
        if(owner_.at(s)!=none)throw std::logic_error("backfill occupied free slot");
        f.pop_back();owner_[s]=expert;expert_slot_[expert]=s;++used_;return s;
    }
    void release(std::size_t expert){
        const auto s=expert_slot_.at(expert);
        if(s==none||owner_.at(s)!=expert)throw std::logic_error("backfill slot release");
        owner_[s]=none;expert_slot_[expert]=none;free_[slot_class_[s]].push_back(s);--used_;
    }
    void check(const std::vector<unsigned char>& resident)const{
        if(resident.size()!=expert_slot_.size())throw std::logic_error("backfill slot coverage");
        std::vector<unsigned char> free(owner_.size(),0);
        for(std::size_t k=0;k<free_.size();++k)for(auto s:free_[k]){
            if(s>=owner_.size()||free[s]||owner_[s]!=none||slot_class_[s]!=k)throw std::logic_error("backfill free list");
            free[s]=1;
        }
        std::size_t n=0;
        for(std::size_t e=0;e<expert_slot_.size();++e){
            const auto s=expert_slot_[e];
            if(s==none){if(resident[e])throw std::logic_error("resident without slot");continue;}
            if(!resident[e]||s>=owner_.size()||owner_[s]!=e||free[s]||slot_class_[s]!=expert_class_[e])throw std::logic_error("backfill slot bijection");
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
