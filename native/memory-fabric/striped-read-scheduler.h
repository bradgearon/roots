#pragma once
// Completion-driven lane admission for a shared bounded staging ring.
// A lane is a physical shard, not a file handle (raw and buffered are
// the same lane). FIFO within a lane; independent destination extents.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <utility>

namespace roots::memory {
// Preserve embedding and unclassified tail buckets. Sort only within a
// bounded group of layer ranks, leaving publication IDs unchanged.
inline uint64_t striped_locality_bucket(uint64_t rank,uint64_t width){
    if(!width||rank==0||rank==UINT64_MAX)return rank;
    return 1+(rank-1)/width;
}
template<class Request,class Rank,class Offset>
size_t striped_locality_order(std::vector<Request>& lane,uint64_t width,Rank rank,Offset offset){
    if(!width||width>64)throw std::invalid_argument("striped locality window");
    std::vector<size_t> order(lane.size());
    for(size_t i=0;i<order.size();++i)order[i]=i;
    std::stable_sort(order.begin(),order.end(),[&](size_t a,size_t b){
        const auto ra=striped_locality_bucket(rank(lane[a]),width);
        const auto rb=striped_locality_bucket(rank(lane[b]),width);
        return ra!=rb?ra<rb:offset(lane[a])<offset(lane[b]);
    });
    size_t moved=0;
    std::vector<Request> reordered;reordered.reserve(lane.size());
    for(size_t i=0;i<order.size();++i){
        moved+=order[i]!=i;
        reordered.push_back(std::move(lane[order[i]]));
    }
    lane.swap(reordered);
    return moved;
}
// Saturating comparison also handles unclassified/output tail ranks.
inline bool striped_rank_within_lookahead(uint64_t frontier,uint64_t rank,uint64_t window){
    return rank<=frontier||rank-frontier<=window;
}
class striped_read_scheduler {
    struct item {size_t index;uint64_t bytes;};
    struct lane {
        std::vector<item> queue;
        size_t next=0,pending=0,peak=0;
        uint64_t planned=0,inflight=0,completed=0,peak_bytes=0;
    };
    std::vector<lane> lanes_;
    size_t remaining_=0;
public:
    explicit striped_read_scheduler(size_t count):lanes_(count) {
        if(!count||count>16)throw std::invalid_argument("striped scheduler lane count");
    }
    void add(size_t lane_id,size_t index,uint64_t bytes) {
        auto& l=lanes_.at(lane_id);
        if(!bytes||bytes>UINT64_MAX-l.planned)throw std::invalid_argument("striped scheduler byte count");
        l.queue.push_back({index,bytes});l.planned+=bytes;++remaining_;
    }
    size_t take(uint64_t chunk) {
        // Weight by actual planned byte share of this transfer, not by
        // handle count. Re-evaluate when each slot becomes free. Charge
        // a full slot for small fragments so edges cannot monopolize it.
        size_t best=lanes_.size();
        long double score=0;
        for(size_t i=0;i<lanes_.size();++i){
            auto& l=lanes_[i];
            if(l.next==l.queue.size())continue;
            const auto cost=(static_cast<long double>(l.pending)+1)*chunk/l.planned;
            if(best==lanes_.size()||cost<score){best=i;score=cost;}
        }
        if(best==lanes_.size())throw std::logic_error("striped scheduler exhausted");
        auto& l=lanes_[best];const auto x=l.queue[l.next++];
        ++l.pending;l.inflight+=x.bytes;--remaining_;
        l.peak=std::max(l.peak,l.pending);l.peak_bytes=std::max(l.peak_bytes,l.inflight);
        return x.index;
    }
    // Select the first eligible item in each lane, preserving the order
    // of all deferred items. A failed selection consumes nothing.
    template<class Predicate>
    size_t take_if(uint64_t chunk,Predicate eligible) {
        size_t best=lanes_.size(),selected=0;
        long double score=0;
        for(size_t i=0;i<lanes_.size();++i){
            auto& l=lanes_[i];
            auto it=std::find_if(l.queue.begin()+l.next,l.queue.end(),
                [&](const item& x){return eligible(x.index);});
            if(it==l.queue.end())continue;
            const auto cost=(static_cast<long double>(l.pending)+1)*chunk/l.planned;
            if(best==lanes_.size()||cost<score){
                best=i;score=cost;selected=size_t(it-l.queue.begin());
            }
        }
        if(best==lanes_.size())return SIZE_MAX;
        auto& l=lanes_[best];
        std::rotate(l.queue.begin()+l.next,l.queue.begin()+selected,l.queue.begin()+selected+1);
        const auto x=l.queue[l.next++];
        ++l.pending;l.inflight+=x.bytes;--remaining_;
        l.peak=std::max(l.peak,l.pending);l.peak_bytes=std::max(l.peak_bytes,l.inflight);
        return x.index;
    }
    void complete(size_t lane_id,uint64_t bytes) {
        auto& l=lanes_.at(lane_id);
        if(!l.pending||bytes>l.inflight)throw std::logic_error("striped scheduler completion");
        --l.pending;l.inflight-=bytes;l.completed+=bytes;
    }
    size_t remaining()const{return remaining_;}
    size_t size()const{return lanes_.size();}
    uint64_t planned(size_t i)const{return lanes_.at(i).planned;}
    uint64_t completed(size_t i)const{return lanes_.at(i).completed;}
    size_t peak(size_t i)const{return lanes_.at(i).peak;}
    uint64_t peak_bytes(size_t i)const{return lanes_.at(i).peak_bytes;}
};
}
