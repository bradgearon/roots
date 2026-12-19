#pragma once
// Ordered numeric fingerprints over native input words, not SHA.
#include "kv-mesh-fingerprint.h"
namespace roots::rax2::kv_mesh::memo {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ inline bool equal(const Digest& a,const Digest& b){
    return fingerprint_equal(a,b);
}
__device__ inline unsigned bucket(const Digest& d,unsigned n){
    return ((d.words[0]^d.words[3]^d.words[7])%(n/ways))*ways;
}
// Read only the visible native rows, never uncommitted padding. Each
// thread hashes one row; combine in canonical token order in thread zero.
// All four query heads share one content digest.
template<int D,bool Quant> __device__ void row_digest(const Params& p,int kh,int token,Digest& out){
    VectorWords hash;hash.word(0x524f5731u);
    const auto bits=p.mask?reinterpret_cast<const unsigned short*>(p.mask)[token]:0u;
    hash.word(bits);
    if(bits!=0xfc00u){
        constexpr int bytes=Quant?D/32*q8_block_bytes:D*2;
        const auto* k=reinterpret_cast<const unsigned short*>(p.k.data+std::size_t(kh)*p.k.head_stride+
            std::size_t(token)*p.k.token_stride);
        const auto* v=reinterpret_cast<const unsigned short*>(p.v.data+std::size_t(kh)*p.v.head_stride+
            std::size_t(token)*p.v.token_stride);
        for(int i=0;i<bytes/2;i+=2){
            unsigned x=k[i],y=v[i];
            if(i+1<bytes/2){x|=unsigned(k[i+1])<<16;y|=unsigned(v[i+1])<<16;}
            hash.word(x);hash.word(y);
        }
    }
    out=hash.finish();
}
// Masked rows have a fixed digest and never read backing bytes.
template<int D,bool Quant> __device__ bool cached_row_digest(const Params& p,int kh,int token,
        unsigned group,RowCache cache,Digest& out,bool& reused){
    reused=false;
    const unsigned bits=p.mask?reinterpret_cast<const unsigned short*>(p.mask)[token]:0u;
    if(bits==0xfc00u){
        out=masked_row_fingerprint();
        return false;
    }
    // One disjoint slot per query group and physical row. The owner
    // publishes new generations before graph execution, including replay.
    // Nonbinary masks retain the full direct hash path.
    const unsigned cached=cache.cached_cells?cache.cached_cells:cache.cells;
    if(!Quant&&!bits&&cache.generations&&cache.rows&&unsigned(token)<cache.cells&&
        unsigned(token)<cached&&group<cache.groups){
        const auto generation=cache.generations[token];
        if(generation){
            auto& entry=cache.rows[std::size_t(group)*cached+token];
            if(entry.generation==generation){out=entry.digest;reused=true;return false;}
            row_digest<D,Quant>(p,kh,token,out);
            entry.digest=out;entry.generation=generation;
            return true;
        }
    }
    row_digest<D,Quant>(p,kh,token,out);return true;
}
#endif
}
