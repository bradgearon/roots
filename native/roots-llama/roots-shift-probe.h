#pragma once
#include "../memory-fabric/transfer-compression/compression-assembly.h"
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>

namespace roots::llama_adapter {
namespace rcp=roots::memory::compression;
// RCP1 CPU oracle, sampled on the original packed GGUF bytes. This is
// a transport candidate, not an arithmetic format for GGML weights.
// It uses base subtraction and shift/OR packing, and rejects expansion.
inline void probe_shift_storage(const std::filesystem::path& path){
    using clock=std::chrono::steady_clock;
    const uint64_t size=std::filesystem::file_size(path);
    constexpr uint64_t block=4ull*1024*1024;
    if(size<4)throw std::invalid_argument("shift probe needs at least one word");
    const auto n=std::min(size,block)&~uint64_t(3);
    std::ifstream in(path,std::ios::binary);
    if(!in)throw std::runtime_error("shift probe source unavailable");
    std::vector<rcp::word> input(static_cast<size_t>(n/4));
    uint64_t logical=0,encoded=0,accepted=0,raw=0;
    double pack_ms=0,unpack_ms=0;
    for(uint64_t i=0;i<5;++i){
        // Avoid size*i overflow and include the file tail.
        const auto span=size-n;
        const auto offset=((span/4*i+(span%4)*i/4)&~uint64_t(3));
        if(i&&span==0)break;
        in.seekg(static_cast<std::streamoff>(offset));
        if(!in.read(reinterpret_cast<char*>(input.data()),static_cast<std::streamsize>(n)))
            throw std::runtime_error("short shift probe read");
        const auto t=clock::now();
        auto image=rcp::execute(rcp::pack_u32{static_cast<rcp::word>(input.size())},input);
        pack_ms+=std::chrono::duration<double,std::milli>(clock::now()-t).count();
        const auto u=clock::now();
        auto decoded=rcp::execute(rcp::unpack_u32{0,rcp::page_count(image.words)},image);
        unpack_ms+=std::chrono::duration<double,std::milli>(clock::now()-u).count();
        if(decoded!=input)throw std::runtime_error("RCP1 shift round trip mismatch");
        logical+=n;
        // Include descriptors and offsets. The future wire container
        // adds framing/integrity overhead; do not treat this as wire size.
        if(image.bytes()<n){encoded+=image.bytes();accepted+=n;}
        else{encoded+=n;raw+=n;}
    }
    std::cout<<"roots_shift_probe validated=yes sampled_bytes="<<logical
        <<" candidate_bytes="<<encoded<<" accepted_bytes="<<accepted<<" raw_fallback_bytes="<<raw
        <<" ratio="<<double(encoded)/logical<<" pack_ms="<<pack_ms<<" unpack_ms="<<unpack_ms
        <<" pack_GBps="<<(pack_ms>0?logical/pack_ms/1e6:0)
        <<" unpack_GBps="<<(unpack_ms>0?logical/unpack_ms/1e6:0)
        <<" sampled_only=yes wire_format=no"<<std::endl;
}
}
