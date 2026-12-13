#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace roots::memory {
// Intervals are already sector-aligned, in one allocation/file mapping.
// A shared sector belongs to the earliest rank that requires it; consumers
// of later weights must still depend on that sector. This is scheduling,
// not a declaration that all weights of any graph layer are ready.
struct ranked_extent { uint64_t offset, bytes, rank; };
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
}
