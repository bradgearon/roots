#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace roots::rax2::ready {
// Process-local model-scoped access memo. No activations, prompt text,
// native addresses or computed projection outputs are retained here.
class Groups {
    static constexpr std::size_t experts=128,group_limit=64;
    using Mask=std::array<std::uint64_t,2>;
    struct Group{Mask mask{};std::uint64_t heat=0,current=0;};
    std::vector<std::vector<Group>> groups_;
    std::vector<std::uint64_t> heat_,current_;
    std::vector<std::size_t> ranked_;
    bool active_=false;
    std::uint64_t lookups_=0,hits_=0,retired_=0;
    static std::uint64_t add(std::uint64_t a,std::uint64_t b){return b>UINT64_MAX-a?UINT64_MAX:a+b;}
    static bool has(const Mask& mask,std::size_t id){return (mask[id/64]>>(id%64))&1;}
public:
    explicit Groups(std::size_t layers):groups_(layers),heat_(layers*experts),current_(layers*experts){
        if(!layers||layers>32)throw std::invalid_argument("ready group layer extent");
        for(auto& layer:groups_)layer.reserve(group_limit);
    }
    void begin(){
        if(active_)throw std::logic_error("ready group request already active");
        active_=true;std::fill(current_.begin(),current_.end(),0);
    }
    void observe(std::size_t layer,const std::uint32_t* ids,std::size_t count){
        if(!active_||layer>=groups_.size()||!ids||count!=8)throw std::invalid_argument("ready group observation");
        Mask mask{};
        for(std::size_t j=0;j<count;++j){
            if(ids[j]>=experts)throw std::invalid_argument("ready group expert ID");
            mask[ids[j]/64]|=std::uint64_t(1)<<(ids[j]%64);
        }
        for(std::size_t j=0;j<count;++j){auto& n=current_[layer*experts+ids[j]];n=add(n,1);}
        lookups_=add(lookups_,1);
        auto& list=groups_[layer];
        for(auto& g:list)if(g.mask==mask){g.current=add(g.current,1);hits_=add(hits_,1);return;}
        Group fresh{mask,0,1};
        if(list.size()<group_limit)list.push_back(fresh);
        else{
            auto cold=std::min_element(list.begin(),list.end(),[](const Group& a,const Group& b){
                return add(a.heat,a.current)<add(b.heat,b.current);
            });
            *cold=fresh;
        }
    }
    void finish(){
        if(!active_)throw std::logic_error("ready group request not active");
        active_=false;ranked_.clear();
        for(std::size_t i=0;i<heat_.size();++i){
            heat_[i]=add(heat_[i]/2,current_[i]);if(heat_[i])ranked_.push_back(i);
        }
        for(auto& layer:groups_)for(auto& g:layer){g.heat=add(g.heat/2,g.current);g.current=0;}
        std::sort(ranked_.begin(),ranked_.end(),[&](auto a,auto b){return heat_[a]!=heat_[b]?heat_[a]>heat_[b]:a<b;});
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
        for(const auto& r:ranks)for(std::size_t id=0;id<experts;++id)
            if(has(groups_[r.layer][r.index].mask,id))append(r.layer*experts+id);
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
