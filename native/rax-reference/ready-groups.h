#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <cstring>
#include <limits>
#include <cmath>

namespace roots::rax2::ready {
// Model-scoped access memo (optionally restored from a local profile). No activations, prompt text,
// native addresses or computed projection outputs are retained here.
class Groups {
    static constexpr std::size_t group_limit=64;
public:
    // Demand is fixed point: one executed selection is worth `unit`.
    // An exact memo hit still describes the topic, so it teaches the
    // pool, but at a quarter weight: replaying one answer many times
    // must not evict the experts that new answers need.
    static constexpr std::uint64_t unit=256,memo_hit_unit=64;
    // Forget by amount of text, not by number of requests. The long
    // memory keeps earlier subjects warm; the recent memory lets a new
    // subject claim its experts within a reply or two.
    static constexpr double long_half_life=4096,recent_half_life=48;
private:
    const std::size_t experts,slots;
    // Store only observed expert IDs, not a fixed-size expert-bank
    // bitmask. Scratch is reused per observation (no per-token allocation).
    using Mask=std::vector<std::uint32_t>;
    struct Group{Mask mask;std::uint64_t heat=0,current=0;};
    Mask observed_;
    std::vector<std::vector<Group>> groups_;
    std::vector<std::uint64_t> heat_,current_,long_,recent_; // heat_ is the combined placement rank
    std::vector<std::size_t> ranked_;
    // Adjacent layer transitions, learned from observed ordered routes.
    // Prediction uses the previous token as a hint, never a routing override.
    bool predictive_;
    std::vector<std::uint32_t> transitions_,last_;
    std::size_t last_layer_=SIZE_MAX;
    void rank(){
        ranked_.clear();
        for(std::size_t i=0;i<heat_.size();++i)if(heat_[i])ranked_.push_back(i);
        std::sort(ranked_.begin(),ranked_.end(),[&](auto a,auto b){return heat_[a]!=heat_[b]?heat_[a]>heat_[b]:a<b;});
    }
    bool active_=false;
    std::uint64_t request_observations_=0;
    // Each memory fits 32 bits (over 16 million executed tokens), so
    // the pair occupies the same stored word as the former count.
    static std::uint64_t remember(std::uint64_t old,double keep,std::uint64_t now){
        return std::min<std::uint64_t>(UINT32_MAX,add(std::uint64_t(double(old)*keep),now));
    }
    // Tokens in this request are observations / layers.
    void learned(std::vector<std::uint64_t>& longer,std::vector<std::uint64_t>& recent)const{
        const auto tokens=double(request_observations_)/double(groups_.size());
        const auto keep_long=std::exp2(-tokens/long_half_life),keep_recent=std::exp2(-tokens/recent_half_life);
        longer.resize(long_.size());recent.resize(recent_.size());
        for(std::size_t i=0;i<long_.size();++i){
            longer[i]=remember(long_[i],keep_long,current_[i]);
            recent[i]=remember(recent_[i],keep_recent,current_[i]);
        }
    }
    // Both memories are compared as shares of their own total, so the
    // much larger long-term counts cannot drown out a new subject.
    // Placement only: this never affects routing or model arithmetic.
    void combine(){
        double a=0,b=0;
        for(auto n:long_)a+=double(n);
        for(auto n:recent_)b+=double(n);
        constexpr double scale=1099511627776.0; // 2^40
        for(std::size_t i=0;i<heat_.size();++i){
            const auto share=(a?double(long_[i])/a:0)+(b?double(recent_[i])/b:0);
            heat_[i]=share>0?std::max<std::uint64_t>(1,std::uint64_t(share*scale)):0;
        }
    }
    std::uint64_t lookups_=0,hits_=0,retired_=0;
    static std::uint64_t add(std::uint64_t a,std::uint64_t b){return b>UINT64_MAX-a?UINT64_MAX:a+b;}
    static std::size_t checked_experts(std::size_t layers,std::size_t count,std::size_t active){
        if(!layers||!count||count>std::uint32_t(INT32_MAX)||!active||active>count||
            layers>std::vector<std::uint64_t>().max_size()/count||
            layers>SIZE_MAX/sizeof(std::uint64_t)/count||
            layers>std::vector<std::vector<Group>>().max_size())
            throw std::invalid_argument("ready group geometry or addressable extent");
        return count;
    }
public:
    explicit Groups(std::size_t layers,bool predictive=false,std::size_t expert_count=128,std::size_t active_count=8):
        experts(checked_experts(layers,expert_count,active_count)),slots(active_count),groups_(layers),heat_(layers*experts),current_(layers*experts),long_(layers*experts),recent_(layers*experts),
        predictive_(predictive){
        // Avoid an unbounded quadratic predictor for large expert banks.
        // This is a memory budget for an optional quadratic predictor,
        // not an architecture limit. Division prevents overflow.
        constexpr std::size_t profile_budget=64ull*1024*1024;
        const auto heat_bytes=heat_.size()*sizeof(std::uint64_t);
        const auto transition_budget=heat_bytes<profile_budget?(profile_budget-heat_bytes)/sizeof(std::uint32_t):0;
        if(layers>1&&(experts>transition_budget/experts/(layers-1)))predictive_=false;
        observed_.reserve(slots);
        for(auto& layer:groups_)layer.reserve(group_limit);
        if(predictive_){transitions_.resize((layers-1)*experts*experts);last_.resize(layers*slots);}
        if(transitions_.size()>(SIZE_MAX-heat_.size()*sizeof(std::uint64_t))/sizeof(std::uint32_t))
            throw std::invalid_argument("ready profile addressable extent");
    }
    void begin(){
        if(active_)throw std::logic_error("ready group request already active");
        active_=true;request_observations_=0;last_layer_=SIZE_MAX;std::fill(current_.begin(),current_.end(),0);
    }
    void observe(std::size_t layer,const std::uint32_t* ids,std::size_t count,bool memo_hit=false){
        if(!active_||layer>=groups_.size()||!ids||count!=slots)throw std::invalid_argument("ready group observation");
        observed_.clear();
        for(std::size_t j=0;j<count;++j){
            if(ids[j]>=experts)throw std::invalid_argument("ready group expert ID");
            observed_.push_back(ids[j]);
        }
        std::sort(observed_.begin(),observed_.end());
        observed_.erase(std::unique(observed_.begin(),observed_.end()),observed_.end());
        if(predictive_){
            if(layer&&last_layer_==layer-1){
                for(unsigned a=0;a<slots;++a)for(unsigned b=0;b<slots;++b){
                    auto& n=transitions_[((layer-1)*experts+last_[(layer-1)*slots+a])*experts+ids[b]];
                    if(n!=UINT32_MAX)++n;
                }
            }
            std::copy_n(ids,slots,last_.begin()+layer*slots);last_layer_=layer;
        }
        for(std::size_t j=0;j<count;++j){auto& n=current_[layer*experts+ids[j]];n=add(n,memo_hit?memo_hit_unit:unit);}
        request_observations_=add(request_observations_,1);
        lookups_=add(lookups_,1);
        auto& list=groups_[layer];
        for(auto& g:list)if(g.mask==observed_){g.current=add(g.current,1);hits_=add(hits_,1);return;}
        if(list.size()<group_limit)list.push_back(Group{observed_,0,1});
        else{
            auto cold=std::min_element(list.begin(),list.end(),[](const Group& a,const Group& b){
                return add(a.heat,a.current)<add(b.heat,b.current);
            });
            cold->mask.assign(observed_.begin(),observed_.end());cold->heat=0;cold->current=1;
        }
    }
    void finish(){
        if(!active_)throw std::logic_error("ready group request not active");
        active_=false;ranked_.clear();
        {
            std::vector<std::uint64_t> longer,recent;learned(longer,recent);
            long_.swap(longer);recent_.swap(recent);combine();
        }
        for(auto& layer:groups_)for(auto& g:layer){g.heat=add(g.heat/2,g.current);g.current=0;}
        rank();
    }
    bool predictive()const noexcept{return predictive_;}
    std::vector<std::uint64_t> predict()const{
        std::vector<std::uint64_t> out(heat_.size());
        if(!predictive_||!active_||last_layer_!=groups_.size()-1)return out;
        for(std::size_t layer=1;layer<groups_.size();++layer){
            std::vector<std::uint64_t> score(experts);
            std::vector<std::size_t> order(experts);
            std::uint64_t total=0;
            for(std::size_t e=0;e<experts;++e){
                order[e]=e;
                for(unsigned j=0;j<slots;++j)score[e]+=transitions_[((layer-1)*experts+last_[(layer-1)*slots+j])*experts+e];
                total+=score[e];
            }
            if(total<512)continue;
            std::partial_sort(order.begin(),order.begin()+slots,order.end(),[&](auto a,auto b){
                return score[a]!=score[b]?score[a]>score[b]:a<b;
            });
            for(unsigned j=0;j<slots;++j){
                const auto e=order[j];if(score[e]*32>=total)out[layer*experts+e]=score[e]*16>=total?4:2;
            }
        }
        return out;
    }
    // Version and geometry are part of the enclosing model identity.
    // Only demand and transition counts; no prompt tokens or addresses.
    // Same size as the original count profile, which is part of every
    // existing operation archive header: high half long, low half recent.
    std::size_t profile_bytes()const noexcept{return heat_.size()*8+transitions_.size()*4;}
    std::vector<std::uint8_t> profile(bool include_current=false)const{
        std::vector<std::uint8_t> out(profile_bytes());
        auto put=[&](const std::vector<std::uint64_t>& longer,const std::vector<std::uint64_t>& recent){
            for(std::size_t i=0;i<longer.size();++i){
                const auto word=longer[i]<<32|recent[i];
                std::memcpy(out.data()+i*8,&word,8);
            }
        };
        if(include_current&&active_){
            // Snapshot the learned demand without ending the request,
            // mutating its rank or resetting observations.
            std::vector<std::uint64_t> longer,recent;learned(longer,recent);put(longer,recent);
        }else put(long_,recent_);
        if(!transitions_.empty())std::memcpy(out.data()+heat_.size()*8,transitions_.data(),transitions_.size()*4);
        return out;
    }
    bool restore_profile(const std::vector<std::uint8_t>& data){
        if(active_||data.size()!=profile_bytes())return false;
        bool paired=false;
        for(std::size_t i=0;i<heat_.size();++i){
            std::uint64_t word=0;std::memcpy(&word,data.data()+i*8,8);
            long_[i]=word>>32;recent_[i]=word&UINT32_MAX;paired|=long_[i]!=0;
        }
        // Recent demand is never larger than long demand, so a profile
        // without any high half is the original plain count. Use it for
        // both memories: an upgraded model starts warm.
        if(!paired)for(std::size_t i=0;i<heat_.size();++i)
            long_[i]=recent_[i]=std::min<std::uint64_t>(UINT32_MAX,recent_[i]*unit);
        if(!transitions_.empty())std::memcpy(transitions_.data(),data.data()+heat_.size()*8,transitions_.size()*4);
        combine();rank();return true;
    }
    // First select the hottest fitting experts, then arrange that same
    // set into historically co-accessed batches. Group hints never
    // decide actual execution IDs or introduce unobserved experts.
    std::vector<std::size_t> refill_order(std::size_t capacity)const{
        if(active_||capacity>heat_.size())throw std::invalid_argument("ready group refill extent");
        std::vector<unsigned char> wanted(heat_.size(),0);
        const auto n=std::min(capacity,ranked_.size());
        for(std::size_t i=0;i<n;++i)wanted[ranked_[i]]=1;
        struct Rank{std::size_t layer,index;std::uint64_t heat;};
        std::vector<Rank> ranks;
        for(std::size_t l=0;l<groups_.size();++l)for(std::size_t g=0;g<groups_[l].size();++g)
            if(groups_[l][g].heat)ranks.push_back({l,g,groups_[l][g].heat});
        std::stable_sort(ranks.begin(),ranks.end(),[](const Rank& a,const Rank& b){return a.heat>b.heat;});
        std::vector<std::size_t> out;out.reserve(n);
        auto append=[&](std::size_t e){if(wanted[e]){wanted[e]=0;out.push_back(e);}};
        for(const auto& r:ranks)for(auto id:groups_[r.layer][r.index].mask)
            append(r.layer*experts+id);
        for(std::size_t i=0;i<n;++i)append(ranked_[i]);
        if(out.size()!=n)throw std::logic_error("ready group refill coverage");
        return out;
    }
    const std::vector<std::uint64_t>& heat()const noexcept{return heat_;}
    std::uint64_t lookups()const noexcept{return lookups_;}
    std::uint64_t hits()const noexcept{return hits_;}
    std::size_t group_count()const noexcept{std::size_t n=0;for(const auto& l:groups_)n+=l.size();return n;}
    void retire(std::size_t count){if(count>heat_.size())throw std::invalid_argument("ready retirement extent");retired_=add(retired_,count);}
    std::uint64_t retired()const noexcept{return retired_;}
};
} // namespace roots::rax2::ready
