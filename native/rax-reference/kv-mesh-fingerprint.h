#pragma once
#include "kv-mesh-memo-record.h"
#if defined(__CUDACC__)
#define ROOTS_MESH_HD __host__ __device__
#else
#define ROOTS_MESH_HD
#endif
namespace roots::rax2::kv_mesh::memo {
// Ordered, non-cryptographic numeric byte vector. Each word updates
// two independent stripes; each stripe preserves its own word order.
// Unsigned wraparound is intentional. No SHA rounds or message schedule.
// A fingerprint match is probabilistic, not a proof of byte equality.
struct VectorWords {
    std::uint32_t v[8]={0x243f6a88u,0x85a308d3u,0x13198a2eu,0x03707344u,
        0xa4093822u,0x299f31d0u,0x082efa98u,0xec4e6c89u};
    std::uint32_t count=0;
    ROOTS_MESH_HD static inline std::uint32_t rot(std::uint32_t x,unsigned n)noexcept{
        return (x<<n)|(x>>(32-n));
    }
    ROOTS_MESH_HD inline void word(std::uint32_t x)noexcept{
        const unsigned i=count&3u,j=4u+((count+(count>>2))&3u);
        v[i]=(v[i]^x)*0x9e3779b1u;
        v[j]=rot(v[j]+x,13)*0x85ebca77u;
        ++count;
    }
    ROOTS_MESH_HD inline void digest(const Digest& value)noexcept{
        for(unsigned i=0;i<8;++i)word(value.words[i]);
    }
    ROOTS_MESH_HD static inline std::uint32_t avalanche(std::uint32_t x)noexcept{
        x^=x>>16;x*=0x85ebca6bu;x^=x>>13;x*=0xc2b2ae35u;return x^(x>>16);
    }
    ROOTS_MESH_HD inline Digest finish()const noexcept{
        Digest out{};
        for(unsigned i=0;i<8;++i)
            out.words[i]=avalanche(v[i]^rot(v[(i+3)&7u],11)^count*0x9e3779b1u^i);
        return out;
    }
};
ROOTS_MESH_HD inline bool fingerprint_equal(const Digest& a,const Digest& b)noexcept{
    std::uint32_t difference=0;
    for(unsigned i=0;i<8;++i)difference|=a.words[i]^b.words[i];
    return difference==0;
}
ROOTS_MESH_HD inline Digest masked_row_fingerprint()noexcept{
    VectorWords h;h.word(0x524f5731u);h.word(0xfc00u);return h.finish();
}
}
#undef ROOTS_MESH_HD
