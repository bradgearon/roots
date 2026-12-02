// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace roots_quest {
// llama.cpp pins its library target to C++17; avoid changing upstream's
// language requirement just for this isolated native experiment.
template<class T> struct view {
    T *ptr; std::size_t n;
    view(T *p,std::size_t size):ptr(p),n(size){}
    template<class U> view(std::vector<U> &v):ptr(v.data()),n(v.size()){}
    std::size_t size() const{return n;}
    T *begin() const{return ptr;}
    T *end() const{return ptr+n;}
    T &operator[](std::size_t i) const{return ptr[i];}
};
struct selection { std::size_t eligible=0, selected=0; };
struct page { std::size_t begin, end; double score; bool keep=false; };

// Reference Quest page selection: the upper bound on q dot k is the sum
// of max(q_i * min_i, q_i * max_i). Use only causally visible keys, protect
// first and latest visible pages, preserve original mask and token positions.
// Keys are row-major [tokens][head dimension], one KV head at a time.
// This implementation deliberately scans dense keys; no bandwidth speedup
// is asserted. The future CUDA kernel can cache the page extrema.
inline selection apply(view<const float> query,view<const float> keys,
        view<const float> mask,view<float> out,
        std::size_t page_tokens,std::size_t budget) {
    const auto d=query.size(), n=mask.size();
    if(out.size()!=n)return {};
    std::copy(mask.begin(),mask.end(),out.begin());
    if(!d||!n||!page_tokens||budget<2||keys.size()%d||keys.size()/d!=n)return {};
    if(!std::all_of(query.begin(),query.end(),[](float x){return std::isfinite(x);}))return {};
    std::vector<page> pages;
    std::vector<float> lo(d),hi(d);
    for(std::size_t begin=0;begin<n;){
        const auto end=begin+std::min(page_tokens,n-begin);
        std::fill(lo.begin(),lo.end(),std::numeric_limits<float>::infinity());
        std::fill(hi.begin(),hi.end(),-std::numeric_limits<float>::infinity());
        bool visible=false;
        for(std::size_t t=begin;t<end;++t){
            if(mask[t]==-std::numeric_limits<float>::infinity())continue;
            if(!std::isfinite(mask[t]))return {};
            visible=true;
            for(std::size_t i=0;i<d;++i){
                const float v=keys[t*d+i];
                if(!std::isfinite(v))return {};
                lo[i]=std::min(lo[i],v);hi[i]=std::max(hi[i],v);
            }
        }
        if(visible){
            double upper=0;
            for(std::size_t i=0;i<d;++i)
                upper+=std::max(double(query[i])*lo[i],double(query[i])*hi[i]);
            pages.push_back({begin,end,upper});
        }
        begin=end;
    }
    if(pages.size()<=budget)return {pages.size(),pages.size()};
    pages.front().keep=true;pages.back().keep=true;
    std::vector<std::size_t> order;
    for(std::size_t i=1;i+1<pages.size();++i)order.push_back(i);
    std::stable_sort(order.begin(),order.end(),[&](auto a,auto b){return pages[a].score>pages[b].score;});
    for(std::size_t i=0;i<budget-2;++i)pages[order[i]].keep=true;
    for(const auto &p:pages)if(!p.keep)
        std::fill(out.begin()+p.begin,out.begin()+p.end,-std::numeric_limits<float>::infinity());
    return {pages.size(),budget};
}
}
