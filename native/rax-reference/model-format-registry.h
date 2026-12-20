#pragma once
// Disk format registry. Do not cast a private on-disk ID to ggml_type.
// Prism format definitions: PrismML-Eng/llama.cpp prism branch,
// ggml-common.h (a9f22ca9), ggml-quants.c (62badbae).
// The Q2_0 bridge is lossless at the decoded weight level, not a new
// RAX projection kernel. The pinned upstream owns Hadamard graph ops.
#include "ggml.h"
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <limits>
namespace roots::formats {
struct Format {
    const char* name;
    unsigned values,bytes;
    bool native,bridge;
    explicit operator bool()const noexcept{return values&&bytes;}
};
inline Format format(std::uint32_t id){
    if(id==142)return {"PQ2_0",128,34,false,true};
    if(id==143)return {"PTQ1_0",128,28,false,true};
    if(id>=GGML_TYPE_COUNT)return {"unknown",0,0,false,false};
    const auto* t=ggml_get_type_traits(static_cast<ggml_type>(id));
    if(!t||t->blck_size<=0||!t->type_size)return {"reserved",0,0,false,false};
    return {t->type_name,static_cast<unsigned>(t->blck_size),static_cast<unsigned>(t->type_size),true,false};
}
inline std::uint64_t multiply(std::uint64_t a,std::uint64_t b){
    if(b&&a>UINT64_MAX/b)throw std::runtime_error("GGUF extent overflow");
    return a*b;
}
inline std::uint64_t add(std::uint64_t a,std::uint64_t b){
    if(a>UINT64_MAX-b)throw std::runtime_error("GGUF extent overflow");
    return a+b;
}
inline std::uint64_t align(std::uint64_t n,unsigned a){
    if(!a||(a&(a-1)))throw std::runtime_error("invalid GGUF alignment");
    return add(n,(a-n%a)%a);
}
struct PrismBlock {
    std::array<std::uint8_t,128> codes{}; // 0=-1, 1=0, 2=+1, 3=+2
    std::array<std::uint8_t,2> scale{}; // original FP16 bytes, not re-quantized
};
inline PrismBlock decode_prism(unsigned type,const std::uint8_t* p){
    PrismBlock out;
    if(type==142){
        out.scale={p[0],p[1]};
        for(unsigned i=0;i<128;++i)out.codes[i]=(p[2+i/4]>>(2*(i%4)))&3;
    }else if(type==143){
        out.scale={p[26],p[27]};
        constexpr unsigned pow3[]={1,3,9,27,81};
        unsigned at=0;
        // PTQ's 24 qs bytes are interleaved as a 16-byte group then 8.
        // Multiplication wraps modulo 256 before the high-byte extraction.
        for(unsigned base:{0u,16u}){
            const unsigned width=base?8:16;
            for(unsigned n=0;n<5;++n)
                for(unsigned m=0;m<width;++m)
                    out.codes[at++]=(unsigned(std::uint8_t(p[base+m]*pow3[n]))*3)>>8;
        }
        for(unsigned n=0;n<4;++n)for(unsigned h=0;h<2;++h)
            out.codes[at++]=(unsigned(std::uint8_t(p[24+h]*pow3[n]))*3)>>8;
    }else throw std::runtime_error("unsupported Prism block");
    return out;
}
inline void repack_q2(unsigned type,const std::uint8_t* source,std::uint8_t* target){
    const auto b=decode_prism(type,source);
    // Upstream Q2_0: two group-64 blocks, 18 bytes each.
    // Copy the same scale twice and preserve each integer code, including
    // PQ2_0 code 3. Never assume the checkpoint is strictly ternary.
    for(unsigned group=0;group<2;++group){
        auto* q=target+group*18;
        q[0]=b.scale[0];q[1]=b.scale[1];std::memset(q+2,0,16);
        for(unsigned i=0;i<64;++i)q[2+i/4]|=std::uint8_t(b.codes[group*64+i]<<(2*(i%4)));
    }
}
}
