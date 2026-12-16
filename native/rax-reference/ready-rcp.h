#pragma once
#include "ready-rcp-reader.h"
#include "../memory-fabric/transfer-compression/compression-assembly.h"
#include <cstring>
#include <stdexcept>
#include <vector>
namespace roots::rax2::rcp_ready {
namespace rcp=roots::memory::compression;
using Words=std::vector<std::uint32_t>;
inline std::uint64_t measure(const Words& words){
    const auto n=rcp::word(words.size());
    const auto pages=rcp::page_count(n);
    std::uint64_t payload=0;
    for(rcp::word p=0;p<pages;++p){
        const auto first=p*rcp::page_words,len=rcp::page_length(n,p);
        auto mm=std::minmax_element(words.begin()+first,words.begin()+first+len);
        payload+=rcp::payload_words(len,rcp::width_for(*mm.second-*mm.first));
    }
    return 4+rcp::stored_bytes(pages,rcp::word(payload));
}
inline Words transpose(const Words& src){
    if(src.empty()||src.size()%q4k_words)throw std::invalid_argument("RCP Q4_K block geometry");
    Words out(src.size());const auto n=src.size()/q4k_words;
    for(std::size_t b=0;b<n;++b)for(std::size_t w=0;w<q4k_words;++w)out[w*n+b]=src[b*q4k_words+w];
    return out;
}
inline void decode(const void* src,std::size_t stored_bytes,void* dst,std::size_t logical_bytes){
    if(!src||!dst||!stored_bytes||stored_bytes%4||!logical_bytes||logical_bytes%4||
        logical_bytes/4>rcp::max_words||stored_bytes>logical_bytes)
        throw std::invalid_argument("ready RCP extent");
    if(stored_bytes==logical_bytes){std::memcpy(dst,src,logical_bytes);return;}
    const auto* words=static_cast<const std::uint32_t*>(src);
    auto* output=static_cast<std::uint32_t*>(dst);
    for(std::uint32_t i=0;i<logical_bytes/4;++i)
        if(!read_word(words,stored_bytes/4,std::uint32_t(logical_bytes/4),i,output[i]))
            throw std::runtime_error("ready RCP directory");
}
inline Words encode(Words original){
    if(original.empty()||original.size()>rcp::max_words||original.size()%q4k_words)
        throw std::invalid_argument("ready RCP Q4_K extent");
    const auto raw_bytes=original.size()*4;
    auto transposed=transpose(original);
    const auto raw_order=measure(original),plane_order=measure(transposed);
    if(std::min(raw_order,plane_order)>=raw_bytes)return original;
    const bool plane=plane_order<raw_order;
    const auto& source=plane?transposed:original;
    const auto image=rcp::execute(rcp::pack_u32{rcp::word(source.size())},source);
    Words out;out.reserve(std::size_t((4+image.bytes())/4));out.push_back(plane?1:0);
    for(const auto& d:image.desc){out.push_back(d.base);out.push_back(d.width);}
    out.insert(out.end(),image.offset.begin(),image.offset.end());
    out.insert(out.end(),image.payload.begin(),image.payload.end());
    if(out.size()>=original.size()||out.size()*4!=std::min(raw_order,plane_order))
        throw std::runtime_error("ready RCP measured size");
    Words restored(original.size());
    decode(out.data(),out.size()*4,restored.data(),restored.size()*4);
    if(restored!=original)throw std::runtime_error("ready RCP bitwise roundtrip");
    return out;
}
} // namespace roots::rax2::rcp_ready
