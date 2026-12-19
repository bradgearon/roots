#pragma once
#include <cuda_fp16.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
namespace roots::rax2::kv_mesh::tma::detail {
// Native warp tensor scoring: A is a 16-token K tile, B is up to
// eight Q columns (unused columns zero). Split F32 Q into two F16
// components rather than silently discarding its low bits. Accumulate
// the two products independently in F32. This is a distinct numerical
// route and must pass model parity; the scalar route remains available.
__device__ __forceinline__ void mma_pair(float (&c)[4],unsigned a0,unsigned a1,unsigned a2,unsigned a3,
        unsigned b0,unsigned b1){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
template<int D,int Tile>
__device__ __forceinline__ void mma_scores(const unsigned char* k,const __half* qhi,const __half* qlo,
        int group,int lane,float* scores){
    const int g=lane>>2,c=2*(lane&3);
    const auto* key=reinterpret_cast<const __half*>(k);
    float hi[4]={},lo[4]={};
    #pragma unroll 2
    for(int d=0;d<D;d+=16){
        const auto* ka=key+g*D+d+c;
        const unsigned a0=*reinterpret_cast<const unsigned*>(ka);
        const unsigned a2=*reinterpret_cast<const unsigned*>(ka+8);
        unsigned a1=0,a3=0;
        if constexpr(Tile==16){
            a1=*reinterpret_cast<const unsigned*>(ka+8*D);
            a3=*reinterpret_cast<const unsigned*>(ka+8*D+8);
        }
        unsigned b0=0,b1=0,b2=0,b3=0;
        if(g<group){
            const auto* h=qhi+g*D+d+c;
            const auto* l=qlo+g*D+d+c;
            b0=*reinterpret_cast<const unsigned*>(h);b1=*reinterpret_cast<const unsigned*>(h+8);
            b2=*reinterpret_cast<const unsigned*>(l);b3=*reinterpret_cast<const unsigned*>(l+8);
        }
        mma_pair(hi,a0,a1,a2,a3,b0,b1);
        mma_pair(lo,a0,a1,a2,a3,b2,b3);
    }
    #pragma unroll
    for(int i=0;i<4;++i){
        const int row=g+(i>=2?8:0),head=c+(i&1);
        if(row<Tile&&head<group)scores[head*Tile+row]=hi[i]+lo[i];
    }
}
// V^T [D,16] times W [16,group], using the same m16n8k16
// fragment ABI as scoring. Native V is token-major F16; gather two
// token components for each dimension without a global transpose.
__device__ __forceinline__ unsigned pack_pair(__half x,__half y){
    return unsigned(__half_as_ushort(x))|(unsigned(__half_as_ushort(y))<<16);
}
template<int D>
__device__ __forceinline__ void mma_values(const unsigned char* v,const __half* whi,
        const __half* wlo,int group,int lane,float* result){
    const int g=lane>>2,c=2*(lane&3);
    const auto* value=reinterpret_cast<const __half*>(v);
    unsigned b0=0,b1=0,b2=0,b3=0;
    if(g<group){
        const auto* high=whi+g*16+c;
        const auto* low=wlo+g*16+c;
        b0=pack_pair(high[0],high[1]);b1=pack_pair(high[8],high[9]);
        b2=pack_pair(low[0],low[1]);b3=pack_pair(low[8],low[9]);
    }
    #pragma unroll 2
    for(int d=0;d<D;d+=16){
        const int dim=d+g;
        const unsigned a0=pack_pair(value[c*D+dim],value[(c+1)*D+dim]);
        const unsigned a1=pack_pair(value[c*D+dim+8],value[(c+1)*D+dim+8]);
        const unsigned a2=pack_pair(value[(c+8)*D+dim],value[(c+9)*D+dim]);
        const unsigned a3=pack_pair(value[(c+8)*D+dim+8],value[(c+9)*D+dim+8]);
        float hi[4]={},lo[4]={};
        mma_pair(hi,a0,a1,a2,a3,b0,b1);
        mma_pair(lo,a0,a1,a2,a3,b2,b3);
        #pragma unroll
        for(int i=0;i<4;++i){
            const int row=dim+(i>=2?8:0),head=c+(i&1);
            if(head<group)result[head*D+row]=hi[i]+lo[i];
        }
    }
}
}
#endif
