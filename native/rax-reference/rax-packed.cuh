#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
namespace roots::rax2::packed_cuda {
__device__ __forceinline__ unsigned load4(const std::uint8_t* p){
    return unsigned(p[0])|(unsigned(p[1])<<8)|(unsigned(p[2])<<16)|(unsigned(p[3])<<24);
}
__device__ __forceinline__ float scale16(const std::uint8_t* p){
    return __half2float(__ushort_as_half(static_cast<unsigned short>(unsigned(p[0])|(unsigned(p[1])<<8))));
}
// One descriptor for each supported exact GGML block layout.
template<int T> struct QSpec{
    static_assert(T==2||T==3||T==6||T==7||T==8||T==12||T==13||T==14);
    static constexpr unsigned stride=T==2?18:T==3?20:T==6?22:T==7?24:T==8?34:T==12?144:T==13?176:210;
    static constexpr unsigned groups=T==12||T==13?8:T==14?16:1;
    static constexpr unsigned gw=T==14?16:32;
    static constexpr unsigned n=groups*gw;
    static constexpr bool offset=T!=8;
};
__device__ __forceinline__ unsigned spread4(unsigned h){
    // Four adjacent bits -> bit 4 of each signed-byte DP4A lane.
    return ((h&1u)<<4)|((h&2u)<<11)|((h&4u)<<18)|((h&8u)<<25);
}
template<int T> __device__ __forceinline__ unsigned codes4(const std::uint8_t* p,unsigned g,unsigned j){
    if constexpr(T==8)return load4(p+2+4*j);
    else if constexpr(T==2||T==3||T==6||T==7){
        constexpr unsigned off=T==2?2:T==3?4:T==6?6:8;
        unsigned q=(load4(p+off+4*(j%4))>>(4*(j/4)))&0x0f0f0f0fu;
        if constexpr(T==6||T==7){
            constexpr unsigned hi=T==6?2:4;
            q|=spread4((load4(p+hi)>>(4*j))&15u);
        }
        return q;
    }else if constexpr(T==12||T==13){
        constexpr unsigned off=T==12?16:48;
        unsigned q=(load4(p+off+(g/2)*32+4*j)>>((g%2)*4))&0x0f0f0f0fu;
        if constexpr(T==13)q|=((load4(p+16+4*j)>>g)&0x01010101u)<<4;
        return q;
    }else{
        unsigned h=g/8,k=(g%8)/2,side=g%2;
        const auto* ql=p+h*64+(k%2)*32+side*16;
        const auto* qh=p+128+h*32+side*16;
        unsigned lo=(load4(ql+4*j)>>(k>=2?4:0))&0x0f0f0f0fu;
        unsigned hi=((load4(qh+4*j)>>(2*k))&0x03030303u)<<4;
        return lo|hi;
    }
}
template<int T> __device__ __forceinline__ float finish_group(const std::uint8_t* p,unsigned g,int dot,int sum){
    if constexpr(T==8)return scale16(p)*float(dot);
    else if constexpr(T==2||T==6)return scale16(p)*float(dot-(T==2?8:16)*sum);
    else if constexpr(T==3||T==7)return scale16(p)*float(dot)+scale16(p+2)*float(sum);
    else if constexpr(T==12||T==13){
        const auto* s=p+4;unsigned d,m;
        if(g<4){d=s[g]&63;m=s[g+4]&63;}
        else{d=(s[g+4]&15)|((s[g-4]>>6)<<4);m=(s[g+4]>>4)|((s[g]>>6)<<4);}
        return scale16(p)*float(int(d)*dot)-scale16(p+2)*float(int(m)*sum);
    }else{
        int sc=int(p[192+g]);if(sc>=128)sc-=256;
        return scale16(p+208)*float(sc*(dot-32*sum));
    }
}
} // namespace roots::rax2::packed_cuda
