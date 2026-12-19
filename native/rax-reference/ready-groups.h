#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <cstring>
#include <limits>

namespace roots::rax2::ready {
// Model-scoped access memo (optionally restored from a local profile). No activations, prompt text,
// native addresses or computed projection outputs are retained here.
class Groups {
    static constexpr std::size_t group_limit=64;
    const std::size_t experts,slots;
    // Store only observed expert IDs, not a fixed-size expert-bank
    // bitmask. Scratch is reused per observation (no per-token allocation).
    using Mask=std::vector<std::uint32_t>;
    struct Group{Mask mask;std::uint64_t heat=0,current=0;};
    Mask observed_;
    std::vector<std::vector<Group>> groups_;
    std::vector<std::uint64_t> heat_,current_;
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
        experts(checked_experts(layers,expert_count,active_count)),slots(active_count),groups_(layers),heat_(layers*experts),current_(layers*experts),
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
        active_=true;last_layer_=SIZE_MAX;std::fill(current_.begin(),current_.end(),0);
    }
    void observe(std::size_t layer,const std::uint32_t* ids,std::size_t count){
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
        for(std::size_t j=0;j<count;++j){auto& n=current_[layer*experts+ids[j]];n=add(n,1);}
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
        for(std::size_t i=0;i<heat_.size();++i){
            heat_[i]=add(heat_[i]/2,current_[i]);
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
    // Only heat and transition counts; no prompt tokens or addresses.
    std::size_t profile_bytes()const noexcept{return heat_.size()*8+transitions_.size()*4;}
    std::vector<std::uint8_t> profile(bool include_current=false)const{
        std::vector<std::uint8_t> out(profile_bytes());
        if(include_current&&active_){
            // Snapshot the learned counts without ending the request,
            // mutating its rank or resetting observations.
            for(std::size_t i=0;i<heat_.size();++i){
                const auto h=add(heat_[i]/2,current_[i]);
                std::memcpy(out.data()+i*8,&h,8);
            }
        }else std::memcpy(out.data(),heat_.data(),heat_.size()*8);
        if(!transitions_.empty())std::memcpy(out.data()+heat_.size()*8,transitions_.data(),transitions_.size()*4);
        return out;
    }
    bool restore_profile(const std::vector<std::uint8_t>& data){
        if(active_||data.size()!=profile_bytes())return false;
        std::memcpy(heat_.data(),data.data(),heat_.size()*8);
        if(!transitions_.empty())std::memcpy(transitions_.data(),data.data()+heat_.size()*8,transitions_.size()*4);
        rank();return true;
    }
    // First select the hottest fitting experts, then arrange that same
    // set into historically co-accessed batches. Group hints never
    // decide actual execution IDs or introduce unobserved experts.
    std::vector<std::size_t> refill_order(std::size_t capacity,const std::vector<std::size_t>* classes=nullptr,
            const std::vector<std::size_t>* quotas=nullptr)const{
        if(active_||capacity>heat_.size())throw std::invalid_argument("ready group refill extent");
        std::vector<unsigned char> wanted(heat_.size(),0);
        std::size_t n=0;
        if(classes&&quotas){
            if(classes->size()!=heat_.size())throw std::invalid_argument("ready class extent");
            auto left=*quotas;
            for(auto e:ranked_){auto& q=left.at((*classes)[e]);if(q){--q;wanted[e]=1;++n;}}
        }else{n=std::min(capacity,ranked_.size());for(std::size_t i=0;i<n;++i)wanted[ranked_[i]]=1;}
        struct Rank{std::size_t layer,index;std::uint64_t heat;};
        std::vector<Rank> ranks;
        for(std::size_t l=0;l<groups_.size();++l)for(std::size_t g=0;g<groups_[l].size();++g)
            if(groups_[l][g].heat)ranks.push_back({l,g,groups_[l][g].heat});
        std::stable_sort(ranks.begin(),ranks.end(),[](const Rank& a,const Rank& b){return a.heat>b.heat;});
        std::vector<std::size_t> out;out.reserve(n);
        auto append=[&](std::size_t e){if(wanted[e]){wanted[e]=0;out.push_back(e);}};
        for(const auto& r:ranks)for(auto id:groups_[r.layer][r.index].mask)
            append(r.layer*experts+id);
        for(auto e:ranked_){append(e);if(out.size()==n)break;}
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
