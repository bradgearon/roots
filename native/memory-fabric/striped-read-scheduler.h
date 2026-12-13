#pragma once
// Completion-driven lane admission for a shared bounded staging ring.
// A lane is a physical shard, not a file handle (raw and buffered are
// the same lane). FIFO within a lane; independent destination extents.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace roots::memory {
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
