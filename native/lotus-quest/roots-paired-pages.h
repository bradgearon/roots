// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#pragma once
#include "roots-kv-pages.h"
#include "llama-io.h"
#include <limits>

namespace roots_paired_pages {
using namespace roots_kv_pages;
constexpr uint32_t paired_magic=0x31504b52; // RKP1
constexpr uint32_t meta_magic=0x314d4b52; // RKM1
inline bool gpu_mode(){return std::strcmp(mode(),"owner-gpu")==0||std::strcmp(mode(),"worker-gpu")==0;}
inline bool gpu_worker(){return std::strcmp(mode(),"worker-gpu")==0;}
inline size_t pair_bytes(uint32_t kw,uint32_t vw,uint32_t n){
    require_layout(kw>0&&vw>0&&kw<=32768&&vw<=32768&&n>0&&n<=page_tokens);
    size_t bytes=(size_t(kw)+vw)*n*2;
    require_layout(bytes<=max_page_bytes);return bytes;
}
template<class Ranges>
inline std::vector<uint32_t> cell_list(const Ranges &ranges){
    std::vector<uint32_t> cells;
    for(const auto &r:ranges)for(uint32_t i=r.first;i<r.second;++i)cells.push_back(i);
    require_layout(!cells.empty()&&cells.size()<=4096);return cells;
}
inline void read_rows(ggml_tensor *t,uint32_t width,const std::vector<uint32_t>&cells,
                      size_t begin,uint32_t count,uint8_t *dst){
    const size_t row=size_t(width)*2;
    for(uint32_t i=0;i<count;){
        uint32_t n=1;
        while(i+n<count&&cells[begin+i+n]==cells[begin+i]+n)++n;
        ggml_backend_tensor_get(t,dst+size_t(i)*row,size_t(cells[begin+i])*row,size_t(n)*row);
        i+=n;
    }
}
inline void write_rows(ggml_tensor *t,uint32_t width,const std::vector<uint32_t>&cells,
                       size_t begin,uint32_t count,const uint8_t *src){
    const size_t row=size_t(width)*2;
    for(uint32_t i=0;i<count;){
        uint32_t n=1;
        while(i+n<count&&cells[begin+i+n]==cells[begin+i]+n)++n;
        ggml_backend_tensor_set(t,src+size_t(i)*row,size_t(cells[begin+i])*row,size_t(n)*row);
        i+=n;
    }
}
inline void check_tensors(ggml_tensor *k,ggml_tensor *v,uint32_t kw,uint32_t vw){
    require_layout(k&&v&&k->type==GGML_TYPE_F16&&v->type==GGML_TYPE_F16&&
        k->ne[0]==kw&&v->ne[0]==vw&&k->nb[1]==size_t(kw)*2&&v->nb[1]==size_t(vw)*2);
}
inline std::vector<uint16_t> extrema(const uint8_t *data,uint32_t kw,uint32_t count){
    std::vector<uint16_t> out(size_t(kw)*2);
    for(uint32_t d=0;d<kw;++d){
        float lo=std::numeric_limits<float>::infinity(),hi=-lo;
        uint16_t lob=0,hib=0;
        for(uint32_t t=0;t<count;++t){
            uint16_t b;std::memcpy(&b,data+(size_t(t)*kw+d)*2,2);
            const float value=ggml_fp16_to_fp32(b);
            require_layout(std::isfinite(value));
            if(value<lo){lo=value;lob=b;}if(value>hi){hi=value;hib=b;}
        }
        out[d]=lob;out[kw+d]=hib;
    }
    return out;
}
template<class Ranges>
inline void export_layer(llama_io_write_i &io,const std::string &slot,uint32_t layer,
    ggml_tensor *k,ggml_tensor *v,uint32_t kw,uint32_t vw,const Ranges &ranges){
    check_tensors(k,v,kw,vw);
    auto cells=cell_list(ranges);
    // The GPU page pool lives in another DLL. Restore the immutable
    // imported rows from the verified local files before serialization.
    // The sparse kernel still uses its original registry and page pool.
    if(gpu_worker()&&has(layer)){
        for(const auto &p:deferred.at(layer)){
            require_layout(p.width==kw&&!p.cells.empty()&&
                std::all_of(p.cells.begin(),p.cells.end(),[&](uint32_t i){
                    return i<uint32_t(k->ne[1])&&i<uint32_t(v->ne[1]);}));
            uint32_t count=uint32_t(p.cells.size());
            const auto bytes=load_page(p.path,pair_bytes(kw,vw,count));
            write_rows(k,kw,p.cells,0,count,bytes.data());
            write_rows(v,vw,p.cells,0,count,bytes.data()+size_t(kw)*count*2);
        }
        std::fputs("roots-kv-prefix-export-v1 materialized K/V\n",stderr);
    }
    fs::create_directories(page_dir(slot));
    // The core holds only descriptors and exact FP16 extrema, never K/V rows.
    uint32_t header[]={paired_magic,layer,kw,vw,uint32_t(cells.size())};
    io.write(header,sizeof(header));
    for(size_t begin=0;begin<cells.size();begin+=page_tokens){
        uint32_t count=uint32_t(std::min<size_t>(page_tokens,cells.size()-begin));
        std::vector<uint8_t> data(pair_bytes(kw,vw,count));
        read_rows(k,kw,cells,begin,count,data.data());
        read_rows(v,vw,cells,begin,count,data.data()+size_t(kw)*count*2);
        auto summary=extrema(data.data(),kw,count);
        io.write(summary.data(),summary.size()*2);
        write_page(page_path(slot,layer,uint32_t(begin/page_tokens)),data);
    }
}
inline void import_layer(llama_io_read_i &io,const std::string &slot,uint32_t layer,
    ggml_tensor *k,ggml_tensor *v,uint32_t kw,uint32_t vw,uint32_t capacity,
    const std::vector<uint32_t>&cells){
    check_tensors(k,v,kw,vw);
    require_layout(!cells.empty()&&capacity<=4096&&layer<256&&
        std::all_of(cells.begin(),cells.end(),[&](uint32_t i){return i<capacity;}));
    uint32_t header[5];io.read(header,sizeof(header));
    require_layout(header[0]==paired_magic&&header[1]==layer&&header[2]==kw&&
        header[3]==vw&&header[4]==cells.size());
    std::vector<uint16_t> summary(size_t(kw)*2);
    std::vector<uint16_t> summaries;
    const uint32_t deferred_count=uint32_t((cells.size()-1)/page_tokens);
    for(size_t begin=0;begin<cells.size();begin+=page_tokens){
        uint32_t count=uint32_t(std::min<size_t>(page_tokens,cells.size()-begin));
        io.read(summary.data(),summary.size()*2);
        for(uint32_t i=0;i<kw;++i){
            float a=ggml_fp16_to_fp32(summary[i]),b=ggml_fp16_to_fp32(summary[kw+i]);
            require_layout(std::isfinite(a)&&std::isfinite(b)&&a<=b);
        }
        if(gpu_worker()&&begin+count<cells.size()){
            // Physical cells are assigned by native restore, not assumed
            // equal to original logical token positions.
            if(protected_cells.empty())protected_cells.resize(capacity,false);
            for(uint32_t i=0;i<count;++i)protected_cells[cells[begin+i]]=true;
            deferred[layer].push_back(page{page_path(slot,layer,uint32_t(begin/page_tokens)),
                std::vector<uint32_t>(cells.begin()+begin,cells.begin()+begin+count),kw});
            summaries.insert(summaries.end(),summary.begin(),summary.end());
            continue;
        }
        // Last page stays in the ordinary native cache; the server can
        // reevaluate the final prompt token and append generated tokens.
        const auto data=load_page(page_path(slot,layer,uint32_t(begin/page_tokens)),pair_bytes(kw,vw,count));
        require_layout(extrema(data.data(),kw,count)==summary);
        write_rows(k,kw,cells,begin,count,data.data());
        write_rows(v,vw,cells,begin,count,data.data()+size_t(kw)*count*2);
    }
    if(gpu_worker()){
        // Local, trusted metadata for the CUDA backend DLL; no paths from
        // the network. Published only after verified native restore.
        const auto dir=page_dir(slot);
        const auto dst=dir/("gpu-layer-"+std::to_string(layer)+".meta");
        auto tmp=dst;tmp+=".tmp";
        const uint32_t meta[]={meta_magic,kw,vw,capacity,deferred_count};
        std::ofstream f(tmp,std::ios::binary|std::ios::trunc);
        f.write(reinterpret_cast<const char *>(meta),sizeof(meta));
        f.write(reinterpret_cast<const char *>(cells.data()),size_t(deferred_count)*page_tokens*4);
        f.write(reinterpret_cast<const char *>(summaries.data()),summaries.size()*2);
        f.close();if(!f)throw std::runtime_error("Roots GPU page metadata write failed");
        fs::rename(tmp,dst);
    }
}
inline void cpu_forbidden(ggml_tensor *,int,int,void *){
    std::fputs("roots-kv-cuda: CUDA paging op was assigned to CPU; use explicit CPU fallback mode\n",stderr);
    std::abort();
}
}
