#pragma once
// CPU counterpart to the desktop RAX digit8_residual route. Quantize an
// activation group once, reuse both digits across all packed output rows.
// Based on the RAX Plan contract and GGML's block-wise integer dot strategy.
// No expanded weight array or new model runtime.
#include "rax-packed-cpu.h"
#include "route-profile.h"
#include <chrono>
#include <cfenv>
#include <map>
#include <tuple>
#include <optional>
#include <cstdlib>
#include <string_view>
#include <iostream>
#if defined(__aarch64__) && defined(__linux__) && defined(__clang__)
#include <sys/auxv.h>
#define ROOTS_RAX_ARM_DOT 1
#endif
namespace roots::rax2::cpu {
struct DigitWorkspace{
    std::vector<int8_t> hi,lo;
    std::vector<float> scale;
    std::vector<int16_t> hi_sum,lo_sum;
#ifdef __aarch64__
    static bool vector_group(const unsigned char* x,unsigned g,int8_t* hi,int8_t* lo,float& scale,int16_t& hs,int16_t& ls){
        auto absmax=vdupq_n_f32(0);
        auto invalid=vdupq_n_u32(0);
        const auto exponent=vdupq_n_u32(0x7f800000u);
        for(unsigned j=0;j<g;j+=4){
            float32x4_t v;std::memcpy(&v,x+j*4,16);
            invalid=vorrq_u32(invalid,vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v),exponent),exponent));
            absmax=vmaxq_f32(absmax,vabsq_f32(v));
        }
        if(vmaxvq_u32(invalid))return false;
        const float peak=vmaxvq_f32(absmax),s=peak*(1.f/127.f),small=s*(1.f/128.f);
        if(peak>0&&(!s||!small||!std::isfinite(1.f/s)||!std::isfinite(1.f/small)))return false;
        scale=s;
        if(!s){std::memset(hi,0,g);std::memset(lo,0,g);hs=ls=0;return true;}
        const float inv=1.f/s,inv_small=1.f/small;
        const auto lower=vdupq_n_f32(-127.f),upper=vdupq_n_f32(127.f);
        auto sh=vdupq_n_s32(0),sl=vdupq_n_s32(0);
        auto clamp=[&](float32x4_t v){return vminq_f32(upper,vmaxq_f32(lower,v));};
        auto pack=[](const int32x4_t (&d)[4]){
            return vcombine_s8(vmovn_s16(vcombine_s16(vmovn_s32(d[0]),vmovn_s32(d[1]))),
                               vmovn_s16(vcombine_s16(vmovn_s32(d[2]),vmovn_s32(d[3]))));
        };
        for(unsigned j=0;j<g;j+=16){
            int32x4_t q[4],r[4];
            for(unsigned k=0;k<4;++k){
                float32x4_t v;std::memcpy(&v,x+(j+k*4)*4,16);
                q[k]=vcvtnq_s32_f32(clamp(vmulq_n_f32(v,inv)));
                const auto rem=vfmsq_n_f32(v,vcvtq_f32_s32(q[k]),s);
                r[k]=vcvtnq_s32_f32(clamp(vmulq_n_f32(rem,inv_small)));
                sh=vaddq_s32(sh,q[k]);sl=vaddq_s32(sl,r[k]);
            }
            vst1q_s8(hi+j,pack(q));vst1q_s8(lo+j,pack(r));
        }
        hs=int16_t(vaddvq_s32(sh));ls=int16_t(vaddvq_s32(sl));return true;
    }
#endif
    bool prepare(const runtime::Plan& p,std::span<const unsigned char> x,unsigned tokens,bool vectorized=true){
        if(p.route!=runtime::Route::digit8_residual||x.size()!=uint64_t(tokens)*p.cols*4)return false;
        const auto count=size_t(tokens)*p.cols,groups=size_t(tokens)*p.group_count;
        hi.resize(count);lo.resize(count);scale.resize(groups);hi_sum.resize(groups);lo_sum.resize(groups);
        const unsigned g=p.group_width;
#ifdef __aarch64__
        const bool use_vector=vectorized&&(g==16||g==32)&&std::fegetround()==FE_TONEAREST;
#else
        (void)vectorized;
#endif
        for(size_t i=0;i<groups;++i){
            const auto at=i*g;
#ifdef __aarch64__
            if(use_vector){
                if(!vector_group(x.data()+at*4,g,hi.data()+at,lo.data()+at,scale[i],hi_sum[i],lo_sum[i]))return false;
                continue;
            }
#endif
            float max=0;
            for(unsigned j=0;j<g;++j){
                float v=tensor::read_f32(x.data(),at+j);
                if(!std::isfinite(v))return false;
                max=std::max(max,std::abs(v));
            }
            float s=max*(1.f/127.f),small=s*(1.f/128.f);
            if(max>0&&(!s||!small||!std::isfinite(1.f/s)||!std::isfinite(1.f/small)))return false;
            scale[i]=s;int sh=0,sl=0;
            const float inv=s?1.f/s:0,inv_small=small?1.f/small:0;
            for(unsigned j=0;j<g;++j){
                float v=tensor::read_f32(x.data(),at+j);
                int q=s?int(std::nearbyint(std::clamp(v*inv,-127.f,127.f))):0;
                int r=s?int(std::nearbyint(std::clamp(std::fma(-float(q),s,v)*inv_small,-127.f,127.f))):0;
                hi[at+j]=int8_t(q);lo[at+j]=int8_t(r);sh+=q;sl+=r;
            }
            hi_sum[i]=int16_t(sh);lo_sum[i]=int16_t(sl);
        }
        return true;
    }
};
inline bool has_residual_dot()noexcept{
#ifdef ROOTS_RAX_ARM_DOT
    // Linux/AArch64 HWCAP_ASIMDDP, including Android. Do not execute
    // dotprod instructions on a CPU that did not advertise the feature.
    return (getauxval(AT_HWCAP)&(1ul<<20))!=0;
#else
    return false;
#endif
}
inline bool has_residual_i8mm()noexcept{
#ifdef ROOTS_RAX_ARM_DOT
    // Linux/Android HWCAP2_I8MM. SDOT remains the fallback for odd rows.
    const auto* off=std::getenv("ROOTS_RAX_CPU_I8MM");
    return has_residual_dot()&&(getauxval(AT_HWCAP2)&(1ul<<13))!=0&&(!off||std::string_view(off)!="0");
#else
    return false;
#endif
}
#ifdef ROOTS_RAX_ARM_DOT
struct ResidualGroup{int8x16_t q0,q1;float scale,bias;};
template<unsigned Type>
inline ResidualGroup unpack_residual_group(const unsigned char* w,unsigned g,float d){
    float scale=d,bias=0;
    int8x16_t q0=vdupq_n_s8(0),q1=vdupq_n_s8(0);
    if constexpr(Type==2||Type==3){
        auto q=vld1q_u8(w+(Type==2?2:4));
        q0=vreinterpretq_s8_u8(vandq_u8(q,vdupq_n_u8(15)));
        q1=vreinterpretq_s8_u8(vshrq_n_u8(q,4));
        if constexpr(Type==2){q0=vsubq_s8(q0,vdupq_n_s8(8));q1=vsubq_s8(q1,vdupq_n_s8(8));}
        else bias=packed_half(w+2);
    }else if constexpr(Type==8){
        q0=vld1q_s8(reinterpret_cast<const int8_t*>(w+2));
        q1=vld1q_s8(reinterpret_cast<const int8_t*>(w+18));
    }else if constexpr(Type==12||Type==13){
        const auto* s=w+4;
        unsigned sc=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
        unsigned mn=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
        scale=d*sc;bias=-packed_half(w+2)*mn;
        auto a=vld1q_u8(w+(Type==12?16:48)+(g/2)*32);
        auto z=vld1q_u8(w+(Type==12?16:48)+(g/2)*32+16);
        a=g%2?vshrq_n_u8(a,4):vandq_u8(a,vdupq_n_u8(15));
        z=g%2?vshrq_n_u8(z,4):vandq_u8(z,vdupq_n_u8(15));
        if constexpr(Type==13){
            auto ah=vshlq_u8(vld1q_u8(w+16),vdupq_n_s8(-int(g)));
            auto zh=vshlq_u8(vld1q_u8(w+32),vdupq_n_s8(-int(g)));
            a=vorrq_u8(a,vshlq_n_u8(vandq_u8(ah,vdupq_n_u8(1)),4));
            z=vorrq_u8(z,vshlq_n_u8(vandq_u8(zh,vdupq_n_u8(1)),4));
        }
        q0=vreinterpretq_s8_u8(a);q1=vreinterpretq_s8_u8(z);
    }else if constexpr(Type==14){
        const unsigned h=g/8,k=(g%8)/2,j=g%2;
        auto low=vld1q_u8(w+h*64+(k%2)*32+j*16);
        low=k<2?vandq_u8(low,vdupq_n_u8(15)):vshrq_n_u8(low,4);
        auto high=vld1q_u8(w+128+h*32+j*16);
        high=vandq_u8(vshlq_u8(high,vdupq_n_s8(-int(k*2))),vdupq_n_u8(3));
        q0=vreinterpretq_s8_u8(vorrq_u8(low,vshlq_n_u8(high,4)));
        int sc=int(w[192+g]);if(sc>=128)sc-=256;
        scale=d*sc;q0=vsubq_s8(q0,vdupq_n_s8(32));
    }
    return {q0,q1,scale,bias};
}
template<unsigned Type,unsigned Tile>
__attribute__((target("dotprod"),noinline))
inline void residual_row(const runtime::Plan& p,const unsigned char* weights,
        const DigitWorkspace& ws,unsigned token,float (&out)[Tile]){
    constexpr unsigned gw=Type==14?16:32;
    constexpr unsigned block=Type>=12?256:32;
    constexpr unsigned stride=Type==2?18:Type==3?20:Type==8?34:Type==12?144:Type==13?176:210;
    constexpr unsigned groups=block/gw;
    float acc[Tile]{};
    for(unsigned b=0;b<p.cols/block;++b){
        const auto* w=weights+size_t(b)*stride;
        const float d=Type==14?packed_half(w+208):packed_half(w);
        for(unsigned g=0;g<groups;++g){
            const auto packed=unpack_residual_group<Type>(w,g,d);
            const auto q0=packed.q0,q1=packed.q1;
            const float scale=packed.scale,bias=packed.bias;
            const auto gi=b*groups+g;
            for(unsigned t=0;t<Tile;++t){
                const auto group=size_t(token+t)*p.group_count+gi;
                const auto at=group*gw;float s=ws.scale[group];
                if(s==0)continue;
                auto a=vdotq_s32(vdupq_n_s32(0),q0,vld1q_s8(ws.hi.data()+at));
                auto z=vdotq_s32(vdupq_n_s32(0),q0,vld1q_s8(ws.lo.data()+at));
                if constexpr(gw==32){
                    a=vdotq_s32(a,q1,vld1q_s8(ws.hi.data()+at+16));
                    z=vdotq_s32(z,q1,vld1q_s8(ws.lo.data()+at+16));
                }
                // Both digit products are bounded signed integers. Fuse
                // their radix before reducing, avoiding a second horizontal
                // reduction. Center symmetric formats in the code lanes.
                const float dot=float(vaddvq_s32(vaddq_s32(vshlq_n_s32(a,7),z)))*(1.f/128.f);
                if constexpr(Type==2||Type==8||Type==14)acc[t]=std::fma(s,scale*dot,acc[t]);
                else{
                    const float sum=float(int(ws.hi_sum[group])*128+int(ws.lo_sum[group]))*(1.f/128.f);
                    acc[t]=std::fma(s,std::fma(scale,dot,bias*sum),acc[t]);
                }
            }
        }
    }
    for(unsigned t=0;t<Tile;++t)out[t]=acc[t];
}
template<unsigned Type> inline void residual_rows(const runtime::Plan& p,
        const unsigned char* w,unsigned char* y,unsigned tokens,DigitWorkspace& ws,RowWorkers& workers){
    workers.rows(p.rows,[&](unsigned first,unsigned last){
        for(unsigned row=first;row<last;++row){
            const auto* weight=w+size_t(row)*p.expert_bytes/p.rows;
            unsigned t=0;
            for(;t+4<=tokens;t+=4){
                float r[4];residual_row<Type,4>(p,weight,ws,t,r);
                for(unsigned j=0;j<4;++j)tensor::write_f32(y,uint64_t(t+j)*p.rows+row,r[j]);
            }
            for(;t<tokens;++t){
                float r[1];residual_row<Type,1>(p,weight,ws,t,r);
                tensor::write_f32(y,uint64_t(t)*p.rows+row,r[0]);
            }
        }
    });
}
// SMMLA consumes two contiguous 8-byte rows and two contiguous
// 8-byte columns. Pack the high/low activation digits as the two rows,
// and two different output weight rows as columns. Integer dot sums
// and the per-group floating-point accumulation order match SDOT.
template<unsigned Type,unsigned Tile>
__attribute__((target("i8mm"),noinline))
inline void residual_pair(const runtime::Plan& p,const unsigned char* weights0,const unsigned char* weights1,
        const DigitWorkspace& ws,unsigned token,float (&out)[Tile][2]){
    constexpr unsigned gw=Type==14?16:32,block=Type>=12?256:32;
    constexpr unsigned stride=Type==2?18:Type==3?20:Type==8?34:Type==12?144:Type==13?176:210;
    constexpr unsigned groups=block/gw;
    float acc[Tile][2]{};
    for(unsigned b=0;b<p.cols/block;++b){
        const auto* wa=weights0+size_t(b)*stride;const auto* wb=weights1+size_t(b)*stride;
        const float da=Type==14?packed_half(wa+208):packed_half(wa);
        const float db=Type==14?packed_half(wb+208):packed_half(wb);
        for(unsigned g=0;g<groups;++g){
            const auto a=unpack_residual_group<Type>(wa,g,da),z=unpack_residual_group<Type>(wb,g,db);
            const auto w00=vcombine_s8(vget_low_s8(a.q0),vget_low_s8(z.q0));
            const auto w01=vcombine_s8(vget_high_s8(a.q0),vget_high_s8(z.q0));
            const auto w10=vcombine_s8(vget_low_s8(a.q1),vget_low_s8(z.q1));
            const auto w11=vcombine_s8(vget_high_s8(a.q1),vget_high_s8(z.q1));
            for(unsigned t=0;t<Tile;++t){
                const auto group=size_t(token+t)*p.group_count+b*groups+g;
                const auto at=group*gw;const float s=ws.scale[group];
                if(s==0)continue;
                auto hi=ws.hi.data()+at,lo=ws.lo.data()+at;
                auto dot=vmmlaq_s32(vdupq_n_s32(0),vcombine_s8(vld1_s8(hi),vld1_s8(lo)),w00);
                dot=vmmlaq_s32(dot,vcombine_s8(vld1_s8(hi+8),vld1_s8(lo+8)),w01);
                if constexpr(gw==32){
                    dot=vmmlaq_s32(dot,vcombine_s8(vld1_s8(hi+16),vld1_s8(lo+16)),w10);
                    dot=vmmlaq_s32(dot,vcombine_s8(vld1_s8(hi+24),vld1_s8(lo+24)),w11);
                }
                const auto combined=vadd_s32(vshl_n_s32(vget_low_s32(dot),7),vget_high_s32(dot));
                const float d0=float(vget_lane_s32(combined,0))*(1.f/128.f);
                const float d1=float(vget_lane_s32(combined,1))*(1.f/128.f);
                if constexpr(Type==2||Type==8||Type==14){
                    acc[t][0]=std::fma(s,a.scale*d0,acc[t][0]);
                    acc[t][1]=std::fma(s,z.scale*d1,acc[t][1]);
                }else{
                    const float sum=float(int(ws.hi_sum[group])*128+int(ws.lo_sum[group]))*(1.f/128.f);
                    acc[t][0]=std::fma(s,std::fma(a.scale,d0,a.bias*sum),acc[t][0]);
                    acc[t][1]=std::fma(s,std::fma(z.scale,d1,z.bias*sum),acc[t][1]);
                }
            }
        }
    }
    for(unsigned t=0;t<Tile;++t){out[t][0]=acc[t][0];out[t][1]=acc[t][1];}
}
template<unsigned Type> inline void residual_i8mm_rows(const runtime::Plan& p,
        const unsigned char* w,unsigned char* y,unsigned tokens,DigitWorkspace& ws,RowWorkers& workers){
    const auto stride=p.expert_bytes/p.rows;
    workers.rows((p.rows+1)/2,[&](unsigned first,unsigned last){
        for(unsigned pair=first;pair<last;++pair){
            const unsigned row=pair*2;
            const auto* a=w+size_t(row)*stride;
            unsigned t=0;
            if(row+1==p.rows){
                for(;t<tokens;++t){float v[1];residual_row<Type,1>(p,a,ws,t,v);tensor::write_f32(y,uint64_t(t)*p.rows+row,v[0]);}
                continue;
            }
            const auto* b=a+stride;
            for(;t+4<=tokens;t+=4){
                float v[4][2];residual_pair<Type,4>(p,a,b,ws,t,v);
                for(unsigned j=0;j<4;++j)for(unsigned k=0;k<2;++k)tensor::write_f32(y,uint64_t(t+j)*p.rows+row+k,v[j][k]);
            }
            for(;t<tokens;++t){
                float v[1][2];residual_pair<Type,1>(p,a,b,ws,t,v);
                for(unsigned k=0;k<2;++k)tensor::write_f32(y,uint64_t(t)*p.rows+row+k,v[0][k]);
            }
        }
    });
}
#endif
inline bool submit_residual(const runtime::Plan& plan,std::span<const unsigned char> w,
        std::span<const unsigned char> x,std::span<unsigned char> y,unsigned tokens,
        DigitWorkspace& workspace,RowWorkers& workers,bool i8mm=false){
#ifdef ROOTS_RAX_ARM_DOT
    if(!has_residual_dot()||(i8mm&&!has_residual_i8mm()))return false;
    runtime::Plan p;
    if(!runtime::prepare_plan(p,plan.type,plan.rows,plan.cols,1,runtime::Route::digit8_residual)||
       w.size()!=p.weight_bytes||!tokens||tokens>2048||y.size()!=uint64_t(tokens)*p.rows*4)return false;
    if(p.type!=2&&p.type!=3&&p.type!=8&&p.type!=12&&p.type!=13&&p.type!=14)return false;
    if(!workspace.prepare(p,x,tokens))return false;
    switch(p.type){
        case 2:if(i8mm)residual_i8mm_rows<2>(p,w.data(),y.data(),tokens,workspace,workers);else residual_rows<2>(p,w.data(),y.data(),tokens,workspace,workers);break;
        case 3:if(i8mm)residual_i8mm_rows<3>(p,w.data(),y.data(),tokens,workspace,workers);else residual_rows<3>(p,w.data(),y.data(),tokens,workspace,workers);break;
        case 8:if(i8mm)residual_i8mm_rows<8>(p,w.data(),y.data(),tokens,workspace,workers);else residual_rows<8>(p,w.data(),y.data(),tokens,workspace,workers);break;
        case 12:if(i8mm)residual_i8mm_rows<12>(p,w.data(),y.data(),tokens,workspace,workers);else residual_rows<12>(p,w.data(),y.data(),tokens,workspace,workers);break;
        case 13:if(i8mm)residual_i8mm_rows<13>(p,w.data(),y.data(),tokens,workspace,workers);else residual_rows<13>(p,w.data(),y.data(),tokens,workspace,workers);break;
        case 14:if(i8mm)residual_i8mm_rows<14>(p,w.data(),y.data(),tokens,workspace,workers);else residual_rows<14>(p,w.data(),y.data(),tokens,workspace,workers);break;
    }
    return true;
#else
    (void)plan;(void)w;(void)x;(void)y;(void)tokens;(void)workspace;(void)workers;(void)i8mm;return false;
#endif
}
// Owner-local measured route. Residual activation coding is approximate;
// admit only after an FP32 comparison and a measured latency improvement.
class AdaptiveProjection {
    DigitWorkspace workspace_;
    std::vector<unsigned char> reference_,i8mm_compare_;
    route_profile::Routes i8mm_routes_;
    uint64_t i8mm_calls_=0;
    std::map<std::tuple<unsigned,unsigned,unsigned,unsigned>,bool> routes_;
    uint64_t residual_calls_=0,qualified_=0;
    bool stable_=false;
    bool residual_fast(const runtime::Plan& p,std::span<const unsigned char> w,std::span<const unsigned char> x,
                       std::span<unsigned char> y,unsigned tokens,RowWorkers& workers,double* measured=nullptr){
        using clock=std::chrono::steady_clock;
        auto sdot=[&]{return submit_residual(p,w,x,y,tokens,workspace_,workers);};
        auto timed=[&](auto&& fn){
            if(!measured)return fn();
            const auto start=clock::now();const bool ok=fn();
            *measured=std::chrono::duration<double,std::milli>(clock::now()-start).count();
            return ok;
        };
        if(!has_residual_i8mm()||p.rows<2)return timed(sdot);
        const auto key=std::make_tuple(p.type,p.rows,p.cols,tokens==1?1u:tokens<=4?4u:32u);
        auto found=i8mm_routes_.find(key);
        if(found!=i8mm_routes_.end()){
            if(found->second&&timed([&]{return submit_residual(p,w,x,y,tokens,workspace_,workers,true);})){++i8mm_calls_;return true;}
            return timed(sdot);
        }
        if(i8mm_routes_.size()>=route_profile::max_routes)return timed(sdot);
        auto start=clock::now();if(!sdot())return false;
        const auto sdot_ms=std::chrono::duration<double,std::milli>(clock::now()-start).count();
        i8mm_compare_.resize(y.size());start=clock::now();
        const bool ran=submit_residual(p,w,x,i8mm_compare_,tokens,workspace_,workers,true);
        const auto candidate_ms=std::chrono::duration<double,std::milli>(clock::now()-start).count();
        const bool parity=ran&&!std::memcmp(y.data(),i8mm_compare_.data(),y.size());
        const bool use=parity&&candidate_ms<sdot_ms*.95;
        if(measured)*measured=use?candidate_ms:sdot_ms;
        i8mm_routes_.emplace(key,use);
        if(use){std::memcpy(y.data(),i8mm_compare_.data(),y.size());++i8mm_calls_;}
        std::clog<<"roots_rax_i8mm_kernel="<<(use?"selected":"sdot_fallback")<<" type="<<p.type<<" rows="<<p.rows
                 <<" cols="<<p.cols<<" tokens="<<tokens<<" sdot_ms="<<sdot_ms<<" candidate_ms="<<candidate_ms
                 <<" bit_parity="<<(parity?"yes":"no")<<std::endl;
        return true;
    }
    unsigned route_bucket(unsigned tokens)const{unsigned bucket=1;if(!stable_)while(bucket<tokens)bucket*=2;return bucket;}
    bool candidate_shape(const runtime::Plan& p,unsigned tokens)const{
        return has_residual_dot()&&uint64_t(p.rows)*p.cols*(stable_?1:tokens)>=262144;
    }
public:
    void stable_routes(bool enabled){if(stable_!=enabled){stable_=enabled;routes_.clear();}}
    const route_profile::Routes& routes()const{return routes_;}
    bool restore_routes(const route_profile::Routes& routes){
        for(auto& [k,fast]:routes){
            if(!route_profile::valid(k))return false;
            auto [type,rows,cols,tokens]=k;
            if(fast&&(!has_residual_dot()||(type!=2&&type!=3&&type!=8&&type!=12&&type!=13&&type!=14)))return false;
        }
        if(!stable_)routes_=routes;
        else{
            // Probe profiles can contain several batch buckets. Prefer
            // the first (single-token) measurement for each family; never
            // change its numerical route just because the batch changes.
            routes_.clear();
            for(auto& [k,fast]:routes){auto [type,rows,cols,tokens]=k;routes_.try_emplace(std::make_tuple(type,rows,cols,1),fast);}
        }
        return true;
    }
    uint64_t i8mm_calls()const{return i8mm_calls_;}
    uint64_t residual_calls()const{return residual_calls_;}uint64_t qualified()const{return qualified_;}
    // A reduced set of independent token rows must retain the original
    // numerical route; requalifying against its smaller batch could select
    // a different approximation. A missing decision is not yet memoable.
    std::optional<bool> qualified_route(const runtime::Plan& p,unsigned tokens)const{
        if(!candidate_shape(p,tokens))return false;
        const auto bucket=route_bucket(tokens);
        auto it=routes_.find(std::make_tuple(p.type,p.rows,p.cols,bucket));
        if(it!=routes_.end())return it->second;
        if(routes_.size()>=route_profile::max_routes)return false;
        return std::nullopt;
    }
    bool run_selected(const runtime::Plan& p,std::span<const unsigned char> w,std::span<const unsigned char> x,
                      std::span<unsigned char> y,unsigned tokens,RowWorkers& workers,bool residual){
        if(residual){if(!residual_fast(p,w,x,y,tokens,workers))return false;++residual_calls_;}
        else submit_fp32(p,w,x,y,tokens,workers);
        return true;
    }
    bool run(const runtime::Plan& p,std::span<const unsigned char> w,std::span<const unsigned char> x,
             std::span<unsigned char> y,unsigned tokens,RowWorkers& workers){
        auto exact=[&]{submit_fp32(p,w,x,y,tokens,workers);};
        if(!candidate_shape(p,tokens)){exact();return false;}
        // The exact same packed arithmetic is used at every length in a
        // power-of-two batch bucket (single-token decode is independent).
        // Qualify one full real shape per bucket instead of evaluating
        // every matrix twice whenever a sentence is one token longer.
        const auto bucket=route_bucket(tokens);
        auto key=std::make_tuple(p.type,p.rows,p.cols,bucket);auto it=routes_.find(key);
        if(it!=routes_.end()){
            if(it->second&&residual_fast(p,w,x,y,tokens,workers)){++residual_calls_;return true;}
            exact();return false;
        }
        if(routes_.size()>=route_profile::max_routes){exact();return false;}
        using clock=std::chrono::steady_clock;
        auto start=clock::now();exact();auto cpu=std::chrono::duration<double,std::milli>(clock::now()-start).count();
        reference_.assign(y.begin(),y.end());
        double candidate=0;bool valid=residual_fast(p,w,x,y,tokens,workers,&candidate);
        double energy=0,error=0,peak=0,maxerror=0;
        if(valid)for(size_t j=0;j<y.size()/4;++j){
            double a=tensor::read_f32(reference_.data(),j),b=tensor::read_f32(y.data(),j),d=a-b;
            if(!std::isfinite(a)||!std::isfinite(b)){valid=false;break;}
            energy+=a*a;error+=d*d;peak=std::max(peak,std::abs(a));maxerror=std::max(maxerror,std::abs(d));
        }
        valid=valid&&maxerror<=0.0001+0.00025*peak&&error<=1e-8*energy+1e-10*(y.size()/4);
        if(valid)++qualified_;
        const bool use=valid&&candidate<cpu*.95;
        routes_.emplace(key,use);
        if(use)++residual_calls_;else std::memcpy(y.data(),reference_.data(),y.size());
        std::clog<<"roots_rax_cpu_kernel="<<(use?"digit8_residual":"fp32")
                 <<" type="<<p.type<<" rows="<<p.rows<<" cols="<<p.cols<<" tokens="<<tokens
                 <<" reference_ms="<<cpu<<" candidate_ms="<<candidate<<" parity="<<(valid?"yes":"no")<<std::endl;
        return use;
    }
};
}
