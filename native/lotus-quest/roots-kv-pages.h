// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace roots_kv_pages {
namespace fs = std::filesystem;
constexpr uint32_t magic = 0x31505652; // RVP1
constexpr uint32_t page_tokens = 16;
constexpr size_t max_page_bytes = 1024*1024;
inline const char *mode() {
    const char *s=std::getenv("ROOTS_KV_PAGE_MODE");
    return s?s:"";
}
inline bool enabled() { return std::strcmp(mode(),"owner")==0||std::strcmp(mode(),"worker")==0||std::strcmp(mode(),"owner-gpu")==0||std::strcmp(mode(),"worker-gpu")==0; }
inline bool worker() { return std::strcmp(mode(),"worker")==0||std::strcmp(mode(),"worker-gpu")==0; }
inline bool cpu_worker() { return std::strcmp(mode(),"worker")==0; }
inline bool slot_path(const std::string &path) {
    auto name=fs::path(path).filename().string();
    return enabled()&&(name=="state-1.bin"||name=="state-2.bin");
}
inline fs::path page_dir(const std::string &slot) { return fs::path(slot+".pages"); }
inline fs::path page_path(const std::string &slot,uint32_t layer,uint32_t page) {
    return page_dir(slot)/("p-"+std::to_string(layer)+"-"+std::to_string(page)+".bin");
}
inline size_t bytes_for(uint32_t width,uint32_t count) {
    if(!width||!count||count>page_tokens||size_t(width)*count*2>max_page_bytes)
        throw std::runtime_error("Roots invalid V page size");
    return size_t(width)*count*2;
}
inline void write_page(const fs::path &path,const std::vector<uint8_t> &data) {
    if(fs::exists(path))throw std::runtime_error("Roots duplicate V page");
    std::ofstream f(path,std::ios::binary|std::ios::trunc);
    if(!f.write(reinterpret_cast<const char *>(data.data()),data.size()))
        throw std::runtime_error("Roots V page write failed");
    f.close();
    if(!f)throw std::runtime_error("Roots V page flush failed");
}
inline void request_page(const fs::path &path) {
    if(fs::exists(path))return;
    if(!worker())throw std::runtime_error("Roots local V page missing");
    fs::path req=path;req.replace_extension(".req");
    if(fs::exists(req))return;
    fs::path tmp=req;tmp+=".tmp";
    std::ofstream f(tmp,std::ios::binary|std::ios::trunc);f.close();
    if(!f)throw std::runtime_error("Roots V page request failed");
    fs::rename(tmp,req);
}
inline std::vector<uint8_t> load_page(const fs::path &path,size_t bytes) {
    request_page(path);
    auto end=std::chrono::steady_clock::now()+std::chrono::seconds(90);
    while(!fs::exists(path)){
        if(std::chrono::steady_clock::now()>=end)throw std::runtime_error("Roots V page broker timeout");
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if(fs::file_size(path)!=bytes)throw std::runtime_error("Roots V page length mismatch");
    std::vector<uint8_t> data(bytes);
    std::ifstream f(path,std::ios::binary);
    if(!f.read(reinterpret_cast<char *>(data.data()),data.size()))
        throw std::runtime_error("Roots V page read failed");
    return data;
}

struct page {
    fs::path path;
    std::vector<uint32_t> cells;
    uint32_t width=0;
};
inline std::map<uint32_t,std::vector<page>> deferred;
inline std::vector<bool> protected_cells;
inline void reset() { deferred.clear();protected_cells.clear(); }
inline bool has(uint32_t layer) { return deferred.find(layer)!=deferred.end(); }
inline void check_write(uint32_t idx) {
    if(idx<protected_cells.size()&&protected_cells[idx]){
        std::fputs("roots-kv-pages: attempted overwrite of imported prefix\n",stderr);
        std::abort();
    }
}
inline void require_layout(bool ok) {
    if(!ok)throw std::runtime_error("Roots V paging requires one plain full-attention F16 transposed cache");
}

// Export must not serialize the unhydrated dense placeholders left by
// lazy restore. Reconstruct only the immutable imported prefix from its
// local page files. The attention graph and its protected cells remain
// unchanged; this is an export operation, not a second native restore.
inline void materialize_values(uint32_t layer,ggml_tensor *v,uint32_t width,uint32_t capacity) {
    auto found=deferred.find(layer);
    if(!cpu_worker()||found==deferred.end())return;
    for(const auto &p:found->second){
        require_layout(p.width==width&&!p.cells.empty()&&
            std::all_of(p.cells.begin(),p.cells.end(),[&](uint32_t i){return i<capacity;}));
        uint32_t count=uint32_t(p.cells.size());
        auto data=load_page(p.path,bytes_for(width,count));
        for(uint32_t j=0;j<width;++j){
            for(uint32_t i=0;i<count;){
                uint32_t n=1;
                while(i+n<count&&p.cells[i+n]==p.cells[i]+n)++n;
                ggml_backend_tensor_set(v,data.data()+(size_t(j)*count+i)*2,
                    (size_t(j)*capacity+p.cells[i])*2,size_t(n)*2);
                i+=n;
            }
        }
    }
    std::fputs("roots-kv-prefix-export-v1 materialized V\n",stderr);
}

// Value tensor pages are real native F16 components, in component-major
// order, then in original logical token order. Page identity is layer and
// token span; the host separately binds its contents by SHA-256.
template<class Ranges>
inline void export_layer(const std::string &slot,uint32_t layer,ggml_tensor *v,uint32_t width,
                         uint32_t capacity,const Ranges &ranges) {
    std::vector<uint32_t> cells;
    for(const auto &range:ranges)
        for(uint32_t i=range.first;i<range.second;++i)cells.push_back(i);
    materialize_values(layer,v,width,capacity);
    fs::create_directories(page_dir(slot));
    for(size_t begin=0;begin<cells.size();begin+=page_tokens){
        uint32_t count=uint32_t(std::min<size_t>(page_tokens,cells.size()-begin));
        std::vector<uint8_t> data(bytes_for(width,count));
        for(uint32_t j=0;j<width;++j){
            for(uint32_t i=0;i<count;){
                uint32_t n=1;
                while(i+n<count&&cells[begin+i+n]==cells[begin+i]+n)++n;
                ggml_backend_tensor_get(v,data.data()+(size_t(j)*count+i)*2,
                    (size_t(j)*capacity+cells[begin+i])*2,size_t(n)*2);
                i+=n;
            }
        }
        write_page(page_path(slot,layer,uint32_t(begin/page_tokens)),data);
    }
}

inline void import_layer(const std::string &slot,uint32_t layer,ggml_tensor *v,uint32_t width,
                         uint32_t capacity,const std::vector<uint32_t> &cells) {
    require_layout(!cells.empty()&&capacity<=4096&&layer<256&&
        std::all_of(cells.begin(),cells.end(),[&](uint32_t i){return i<capacity;}));
    if(worker()&&deferred.count(layer))throw std::runtime_error("Roots duplicate lazy V layer");
    for(size_t begin=0;begin<cells.size();begin+=page_tokens){
        const auto count=uint32_t(std::min<size_t>(page_tokens,cells.size()-begin));
        page p{page_path(slot,layer,uint32_t(begin/page_tokens)),
            std::vector<uint32_t>(cells.begin()+begin,cells.begin()+begin+count),width};
        // The last page is always resident; the server can re-evaluate the
        // final prompt token without stale deferred data overriding its V.
        if(worker()&&begin+count<cells.size()){
            if(protected_cells.empty())protected_cells.resize(capacity,false);
            for(auto idx:p.cells)protected_cells[idx]=true;
            deferred[layer].push_back(std::move(p));
            continue;
        }
        const auto data=load_page(p.path,bytes_for(width,count));
        for(uint32_t j=0;j<width;++j){
            for(uint32_t i=0;i<count;){
                uint32_t n=1;
                while(i+n<count&&p.cells[i+n]==p.cells[i]+n)++n;
                ggml_backend_tensor_set(v,data.data()+(size_t(j)*count+i)*2,
                    (size_t(j)*capacity+p.cells[i])*2,size_t(n)*2);
                i+=n;
            }
        }
    }
}

// CPU graph reference: V is contiguous [physical cell, value component,
// KV head, 1], W is actual post-softmax [cell, query, attention head, 1].
// A page faults in only if at least one attention weight in it is nonzero.
// All skipped imported values are explicitly zero in the temporary tensor.
// Newly generated values always come from the native resident cache.
inline void value_node(ggml_tensor *dst,int ith,int,void *userdata) {
    if(ith!=0)return;
    try{
        const auto layer=uint32_t(reinterpret_cast<uintptr_t>(userdata));
        const auto *v=dst->src[0],*w=dst->src[1];
        const size_t n=v->ne[0],width=size_t(v->ne[1])*v->ne[2];
        require_layout(v->type==GGML_TYPE_F16&&w->type==GGML_TYPE_F32&&
            ggml_is_contiguous(v)&&ggml_is_contiguous(w)&&w->ne[0]==v->ne[0]&&
            v->ne[3]==1&&w->ne[3]==1&&n<=4096&&ggml_nbytes(dst)==ggml_nbytes(v));
        auto *out=static_cast<uint16_t *>(dst->data);
        const auto *weights=static_cast<const float *>(w->data);
        std::memcpy(out,v->data,ggml_nbytes(v));
        if(!has(layer))return;
        const auto &pages=deferred.at(layer);
        std::vector<bool> needed(pages.size(),false);
        for(size_t p=0;p<pages.size();++p){
            const auto &page=pages[p];
            require_layout(page.width==width);
            for(auto cell:page.cells){
                if(cell>=n)continue;
                for(int64_t row=0;row<w->ne[1]*w->ne[2];++row){
                    if(weights[size_t(row)*n+cell]!=0.0f){needed[p]=true;break;}
                }
                if(needed[p])break;
            }
            if(needed[p])request_page(page.path);
        }
        for(size_t p=0;p<pages.size();++p){
            const auto &page=pages[p];
            const auto count=page.cells.size();
            std::vector<uint8_t> data;
            if(needed[p])data=load_page(page.path,bytes_for(page.width,uint32_t(count)));
            for(size_t j=0;j<width;++j){
                for(size_t i=0;i<count;++i){
                    if(page.cells[i]>=n)continue;
                    uint16_t x=0;
                    if(needed[p])std::memcpy(&x,data.data()+(j*count+i)*2,2);
                    out[j*n+page.cells[i]]=x;
                }
            }
        }
    }catch(const std::exception &e){
        std::fprintf(stderr,"roots-kv-pages: %s\n",e.what());std::abort();
    }
}
}
