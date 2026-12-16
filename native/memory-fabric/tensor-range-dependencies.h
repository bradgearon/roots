#pragma once
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>
namespace roots::memory {
// Single producer-side tracker, scoped to one weight load. Raw destination
// coverage only: caller separately gates transforms and graph dependencies.
// Consumer-facing publication_gate is the synchronization primitive.
class tensor_range_dependencies {
    struct tensor { size_t remaining; bool tail; };
    std::vector<std::vector<size_t>> dependents_;
    std::vector<bool> visible_;
    std::vector<tensor> tensors_;
    size_t ready_=0,tail_blocked_=0,ranges_visible_=0;
public:
    explicit tensor_range_dependencies(size_t ranges):dependents_(ranges),visible_(ranges,false){}
    void add(std::vector<size_t> ids,bool tail){
        if(ranges_visible_)throw std::logic_error("tensor registration after publication");
        std::sort(ids.begin(),ids.end());
        ids.erase(std::unique(ids.begin(),ids.end()),ids.end());
        if(ids.empty()&&!tail)throw std::logic_error("tensor without coverage");
        for(auto id:ids)if(id>=dependents_.size())throw std::out_of_range("tensor range");
        const auto index=tensors_.size();
        tensors_.push_back({ids.size(),tail});
        for(auto id:ids)dependents_[id].push_back(index);
        if(tail)++tail_blocked_;
    }
    void publish(size_t id){
        if(id>=visible_.size()||visible_[id])throw std::logic_error("tensor range duplicate/invalid");
        visible_[id]=true;++ranges_visible_;
        for(auto t:dependents_[id]){
            auto& entry=tensors_[t];
            if(!entry.remaining)throw std::logic_error("tensor range underflow");
            if(--entry.remaining==0&&!entry.tail)++ready_;
        }
    }
    size_t ready()const{return ready_;}
    size_t tail_blocked()const{return tail_blocked_;}
    size_t tensors()const{return tensors_.size();}
    size_t ranges_pending()const{return visible_.size()-ranges_visible_;}
};
}
