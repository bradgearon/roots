#pragma once
// Exact native input identity: SHA256 over a domain-separated tree of
// visible raw row bits, exact mask/query bits, and numerical tile route.
// No address, token-ID approximation or hash-only 32-bit lookup.
#include "kv-mesh-memo-record.h"
namespace roots::rax2::kv_mesh::memo {
// Device globals must be visible in NVCC's host pass: its generated
// registration stub references this symbol even without __CUDA_ARCH__.
static __device__ __constant__ unsigned sha_k[64]={
0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
struct ShaWords {
    unsigned h[8]={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    unsigned w[16];unsigned used=0,total=0;
    __device__ static unsigned rr(unsigned x,unsigned n){return (x>>n)|(x<<(32-n));}
    __device__ void block(){
        unsigned a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],z=h[7];
        #pragma unroll 16
        for(unsigned i=0;i<64;++i){
            const unsigned j=i&15;
            if(i>=16){
                const auto x=w[(i-15)&15],y=w[(i-2)&15];
                w[j]+=(rr(x,7)^rr(x,18)^(x>>3))+w[(i-7)&15]+(rr(y,17)^rr(y,19)^(y>>10));
            }
            const auto t=z+(rr(e,6)^rr(e,11)^rr(e,25))+((e&f)^(~e&g))+sha_k[i]+w[j];
            const auto u=(rr(a,2)^rr(a,13)^rr(a,22))+((a&b)^(a&c)^(b&c));
            z=g;g=f;f=e;e=d+t;d=c;c=b;b=a;a=t+u;
        }
        h[0]+=a;h[1]+=b;h[2]+=c;h[3]+=d;h[4]+=e;h[5]+=f;h[6]+=g;h[7]+=z;
        used=0;
    }
    __device__ void word(unsigned x){w[used++]=x;++total;if(used==16)block();}
    __device__ void digest(const Digest& d){for(unsigned i=0;i<8;++i)word(d.words[i]);}
    __device__ Digest finish(){
        const unsigned bits=total*32;word(0x80000000u);
        while(used!=14)word(0);
        word(0);word(bits);
        Digest d{};for(unsigned i=0;i<8;++i)d.words[i]=h[i];return d;
    }
};
__device__ inline bool equal(const Digest& a,const Digest& b){
    for(unsigned i=0;i<8;++i)if(a.words[i]!=b.words[i])return false;
    return true;
}
__device__ inline unsigned bucket(const Digest& d,unsigned n){
    return ((d.words[0]^d.words[3]^d.words[7])%(n/ways))*ways;
}
// Read only the visible native rows, never uncommitted padding. Each
// thread hashes one row; combine in canonical token order in thread zero.
// All four query heads share one content digest.
template<int D,bool Quant> __device__ void row_digest(const Params& p,int kh,int token,Digest& out){
    ShaWords sha;sha.word(0x524f5731u);
    const auto bits=p.mask?reinterpret_cast<const unsigned short*>(p.mask)[token]:0u;
    sha.word(bits);
    if(bits!=0xfc00u){
        constexpr int bytes=Quant?D/32*q8_block_bytes:D*2;
        const auto* k=reinterpret_cast<const unsigned short*>(p.k.data+std::size_t(kh)*p.k.head_stride+
            std::size_t(token)*p.k.token_stride);
        const auto* v=reinterpret_cast<const unsigned short*>(p.v.data+std::size_t(kh)*p.v.head_stride+
            std::size_t(token)*p.v.token_stride);
        for(int i=0;i<bytes/2;i+=2){
            unsigned x=k[i],y=v[i];
            if(i+1<bytes/2){x|=unsigned(k[i+1])<<16;y|=unsigned(v[i+1])<<16;}
            sha.word(x);sha.word(y);
        }
    }
    out=sha.finish();
}
// Masked rows have a fixed digest and never read backing bytes.
template<int D,bool Quant> __device__ bool cached_row_digest(const Params& p,int kh,int token,
        unsigned group,RowCache cache,Digest& out,bool& reused){
    reused=false;
    const unsigned bits=p.mask?reinterpret_cast<const unsigned short*>(p.mask)[token]:0u;
    if(bits==0xfc00u){
        out={{0xe41ba2e9u,0x97e640c3u,0xeefdc051u,0x86b75c2cu,0xf46a20f6u,0xe7b6f1a2u,0x706c425fu,0x463393b9u}};
        return false;
    }
    // One disjoint slot per query group and physical row. The owner
    // publishes new generations before graph execution, including replay.
    // Nonbinary masks retain the full direct hash path.
    if(!Quant&&!bits&&cache.generations&&cache.rows&&unsigned(token)<cache.cells&&group<cache.groups){
        const auto generation=cache.generations[token];
        if(generation){
            auto& entry=cache.rows[std::size_t(group)*cache.cells+token];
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
