#pragma once
#include "../memory-fabric/memory-fabric.h"
#include <type_traits>

namespace roots::memory::resident_version {
struct part {address base;bytes length;bool owned;};
struct view {
    bytes length=0,segment=0;
    std::vector<part> parts;
};
static_assert(std::is_nothrow_swappable_v<view>);
static_assert(std::is_nothrow_move_constructible_v<address>);
// Registration ownership is explicit. Borrowed pieces must never be freed.
inline void release(fabric& f,view& v){
    for(auto& p:v.parts)if(p.owned){f.release(p.base);p.owned=false;}
}
inline view borrow(const view& v){
    view out=v;for(auto& p:out.parts)p.owned=false;return out;
}
inline view allocate(fabric& f,const std::string& hw,bytes n,bytes segment){
    if(!n)throw std::invalid_argument("empty resident version");
    view out{n,segment,{}};
    const auto step=segment?segment:n;
    const auto count=1+(n-1)/step;
    if(count>1024)throw std::length_error("resident segment limit");
    out.parts.reserve(host_size(count));
    try{
        for(bytes at=0;at<n;){
            auto k=std::min(step,n-at);
            auto a=f.allocate(hw,k);
            out.parts.push_back({std::move(a),k,true});at+=k;
        }
    }catch(...){release(f,out);throw;}
    return out;
}
struct copy_stats {bytes copied=0,staged=0;double ms=0;size_t segments=0;};
inline view working(fabric& f,const std::string& hw,const view& old,bytes offset,bytes count,copy_stats& stats){
    check_range(old.length,offset,count);
    if(!count)throw std::invalid_argument("empty writable span");
    auto out=borrow(old);bytes at=0;
    try{
        for(auto& p:out.parts){
            if(at<offset+count&&offset<at+p.length){
                replication_metrics m{};
                auto a=f.replicate(p.base,hw,p.length,&m);
                using std::swap;swap(p.base,a);p.owned=true;
                if(!m.provider_copy||m.staged_bytes)throw std::runtime_error("native working copy required");
                stats.copied+=p.length;stats.staged+=m.staged_bytes;stats.ms+=m.transfer_ms;++stats.segments;
            }
            at+=p.length;
        }
    }catch(...){release(f,out);throw;}
    return out;
}
template<class F>void visit(const view& v,bytes offset,bytes count,bool write,F&& fn){
    check_range(v.length,offset,count);
    if(!count)throw std::invalid_argument("empty resident span");
    if(write){
        bytes at=0;
        for(const auto& p:v.parts){
            if(at<offset+count&&offset<at+p.length&&!p.owned)
                throw std::invalid_argument("write to shared segment");
            at+=p.length;
        }
    }
    bytes at=0,left=count;
    for(const auto& p:v.parts){
        if(offset<at+p.length&&left){
            const auto within=offset>at?offset-at:0;
            const auto k=std::min(left,p.length-within);
            if(write&&!p.owned)throw std::invalid_argument("write to shared segment");
            fn(fabric::offset(p.base,within),k);
            offset+=k;left-=k;
        }
        at+=p.length;
        if(!left)break;
    }
    if(left)throw std::logic_error("incomplete resident mapping");
}
inline const address& contiguous(const view& v){
    if(v.segment||v.parts.size()!=1)throw std::invalid_argument("contiguous resident object required");
    return v.parts.front().base;
}
// Caller holds the serial owner boundary; all operations have retired.
// No allocations or metadata copies after validation. Unchanged pieces
// retain their registration IDs. Working view owns old replaced pieces
// after swap and is reclaimed by the caller.
inline void replace(view& published,view& working){
    if(published.length!=working.length||published.segment!=working.segment||
       published.parts.size()!=working.parts.size())throw std::invalid_argument("version geometry mismatch");
    for(size_t i=0;i<published.parts.size();++i){
        const auto& a=published.parts[i];const auto& b=working.parts[i];
        if(!a.owned||a.length!=b.length||(!b.owned&&
          (a.base.registration_id!=b.base.registration_id||a.base.generation!=b.base.generation)))
            throw std::invalid_argument("version backing mismatch");
    }
    for(size_t i=0;i<published.parts.size();++i){
        // If the working version borrowed the old allocation, ownership
        // moves to the new version and the old view becomes non-owning.
        if(!working.parts[i].owned)published.parts[i].owned=false;
        working.parts[i].owned=true;
    }
    using std::swap;swap(published,working);
}
}
