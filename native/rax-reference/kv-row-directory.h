#pragma once
// Owner-thread ledger of actual assigned native cache cells. A row is
// pending until all graph writes retire. Not a content digest or a lease
// on physical backing: persistent reuse requires canonical verification.
#include <cstdint>
#include <map>
#include <vector>
#include <stdexcept>
namespace roots::rax2::kv {
struct NativeRow {
    std::uint64_t generation=0;
    std::int64_t position=-1;
    bool ready=false;
};
class RowDirectory {
    std::map<unsigned,NativeRow> rows_;
    std::vector<unsigned> pending_;
    std::uint64_t generation_=0,retired_=0,invalidated_=0;
public:
    void stage(unsigned cell,std::int64_t position){
        if(position<0||generation_==UINT64_MAX)throw std::invalid_argument("KV row identity");
        rows_[cell]={++generation_,position,false};
        pending_.push_back(cell);
    }
    void retire(){
        for(auto cell:pending_){
            auto it=rows_.find(cell);
            if(it!=rows_.end()&&!it->second.ready){it->second.ready=true;++retired_;}
        }
        pending_.clear();
    }
    void invalidate(){
        invalidated_+=rows_.size();
        rows_.clear();pending_.clear();
    }
    const NativeRow* resolve(unsigned cell,std::uint64_t expected=0)const noexcept{
        auto it=rows_.find(cell);
        return it!=rows_.end()&&it->second.ready&&(!expected||expected==it->second.generation)?&it->second:nullptr;
    }
    template<class Visitor> void visit_ready(Visitor&& visit)const{
        for(const auto& item:rows_)if(item.second.ready)visit(item.first,item.second);
    }
    bool pending()const noexcept{return !pending_.empty();}
    std::size_t ready()const noexcept{
        std::size_t n=0;for(const auto& item:rows_)n+=item.second.ready;return n;
    }
    std::uint64_t retired()const noexcept{return retired_;}
    std::uint64_t invalidated()const noexcept{return invalidated_;}
};
}
