#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <set>

namespace roots::memory {
// Intervals are already sector-aligned, in one allocation/file mapping.
// A shared sector belongs to the earliest rank that requires it; consumers
// of later weights must still depend on that sector. This is scheduling,
// not a declaration that all weights of any graph layer are ready.
struct ranked_extent { uint64_t offset, bytes, rank;
    bool operator==(const ranked_extent& x)const{return offset==x.offset&&bytes==x.bytes&&rank==x.rank;}
};
inline std::vector<ranked_extent> partition_ranked_extent(uint64_t start,uint64_t length,
        uint64_t alignment,const std::vector<ranked_extent>& inputs){
    if(!alignment || !length || start%alignment || length%alignment || length>UINT64_MAX-start)
        throw std::invalid_argument("ranked destination bounds");
    const uint64_t end=start+length;
    std::vector<uint64_t> cuts{start,end};
    for(const auto& r:inputs){
        if(!r.bytes || r.offset%alignment || r.bytes%alignment || r.bytes>UINT64_MAX-r.offset)
            throw std::invalid_argument("ranked source bounds");
        const auto lo=std::max(start,r.offset),hi=std::min(end,r.offset+r.bytes);
        if(lo<hi){cuts.push_back(lo);cuts.push_back(hi);}
    }
    std::sort(cuts.begin(),cuts.end());
    cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
    std::vector<ranked_extent> output;
    for(size_t i=1;i<cuts.size();++i){
        const auto lo=cuts[i-1],hi=cuts[i];
        uint64_t rank=UINT64_MAX;bool covered=false;
        for(const auto& r:inputs)if(r.offset<=lo && r.offset+r.bytes>=hi){
            rank=std::min(rank,r.rank);covered=true;
        }
        if(!covered)throw std::logic_error("ranked extent gap");
        if(!output.empty() && output.back().rank==rank)output.back().bytes+=hi-lo;
        else output.push_back({lo,hi-lo,rank});
    }
    return output;
}
// Sweep the validated interval endpoints rather than rescanning all input
// tensors for every cut. Cache only exact relative geometry, never handles,
// tensor pointers, file data, or previous-process addresses.
inline std::vector<ranked_extent> partition_ranked_extent_cached(uint64_t start,uint64_t length,
        uint64_t alignment,const std::vector<ranked_extent>& inputs,bool& hit){
    struct entry {uint64_t start,length,alignment;std::vector<ranked_extent> in,out;};
    static thread_local std::vector<entry> cache;
    hit=false;
    for(const auto& e:cache)if(e.start==start&&e.length==length&&e.alignment==alignment&&e.in==inputs){
        hit=true;return e.out;
    }
    if(!alignment||!length||start%alignment||length%alignment||length>UINT64_MAX-start)
        throw std::invalid_argument("ranked destination bounds");
    const auto end=start+length;
    struct event {uint64_t at,rank;bool begin;};
    std::vector<event> events;
    for(const auto& r:inputs){
        if(!r.bytes||r.offset%alignment||r.bytes%alignment||r.bytes>UINT64_MAX-r.offset)
            throw std::invalid_argument("ranked source bounds");
        const auto lo=std::max(start,r.offset),hi=std::min(end,r.offset+r.bytes);
        if(lo<hi){events.push_back({lo,r.rank,true});events.push_back({hi,r.rank,false});}
    }
    std::sort(events.begin(),events.end(),[](const event& a,const event& b){return a.at<b.at;});
    std::multiset<uint64_t> active;
    std::vector<ranked_extent> out;
    auto cursor=start;
    for(size_t i=0;i<events.size();){
        const auto at=events[i].at;
        if(at>cursor){
            if(active.empty())throw std::logic_error("ranked extent gap");
            const auto rank=*active.begin();
            if(!out.empty()&&out.back().rank==rank)out.back().bytes+=at-cursor;
            else out.push_back({cursor,at-cursor,rank});
            cursor=at;
        }
        size_t j=i;while(j<events.size()&&events[j].at==at)++j;
        for(size_t k=i;k<j;++k)if(!events[k].begin){
            auto it=active.find(events[k].rank);
            if(it==active.end())throw std::logic_error("ranked event mismatch");
            active.erase(it);
        }
        for(size_t k=i;k<j;++k)if(events[k].begin)active.insert(events[k].rank);
        i=j;
    }
    if(cursor!=end||!active.empty())throw std::logic_error("ranked extent gap");
    // Bounded process-local cache; cold launches still use the faster sweep.
    if(inputs.size()<=4096&&out.size()<=4096){
        if(cache.size()>=16)cache.erase(cache.begin());
        cache.push_back({start,length,alignment,inputs,out});
    }
    return out;
}
}
