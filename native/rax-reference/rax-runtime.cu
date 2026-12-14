#include "rax-runtime.h"
#include "rax-packed.cuh"
#include <cmath>
#include <limits>
namespace roots::rax2::runtime {
using namespace roots::rax2::packed_cuda;
static constexpr bool shared_policy(Route r){return r==Route::q8_1_shared||r==Route::q8_1_paired;}
static constexpr bool q8_policy(Route r){return r==Route::q8_1_compat||r==Route::q8_1_ordered||shared_policy(r);}
bool prepare(Plan& out,std::uint32_t type,std::uint32_t rows,std::uint32_t cols,std::uint32_t experts,Route route) noexcept {
    out={};
    unsigned block=32,stride=0,gw=32;
    switch(type){
        case 2:stride=18;break;case 3:stride=20;break;case 6:stride=22;break;
        case 7:stride=24;break;case 8:stride=34;break;
        case 12:block=256;stride=144;break;case 13:block=256;stride=176;break;
        case 14:block=256;stride=210;gw=16;break;default:return false;
    }
    if(!rows||rows>65536||!cols||cols>65536||cols%block||!experts||experts>1024||
       (route!=Route::fp32&&route!=Route::digit8&&route!=Route::digit8_residual&&!q8_policy(route)))return false;
    if(shared_policy(route)&&type!=12&&type!=13)return false;
    if(q8_policy(route)){
        if(type!=6&&type!=8&&type!=12&&type!=13&&type!=14)return false;
        gw=32;
    }
    std::uint64_t one=std::uint64_t(rows)*(cols/block)*stride;
    if(one>std::numeric_limits<std::size_t>::max()/experts)return false;
    out.type=type;out.rows=rows;out.cols=cols;out.experts=experts;out.route=route;
    out.group_width=gw;out.group_count=cols/gw;out.packed_words=cols/4;
    out.expert_bytes=std::size_t(one);out.weight_bytes=out.expert_bytes*experts;
    if(q8_policy(route)){
        out.scale_offset=cols;
        out.workspace_bytes=std::size_t(cols)+std::size_t(cols/32)*sizeof(float2);
        if(shared_policy(route))out.workspace_bytes+=std::size_t(cols/32)*4*sizeof(std::int16_t);
    }else if(route!=Route::fp32){
        out.low_offset=route==Route::digit8_residual?cols:0;
        out.scale_offset=std::size_t(cols)*(route==Route::digit8_residual?2:1);
        out.workspace_bytes=out.scale_offset+std::size_t(out.group_count)*sizeof(float);
    }
    return true;
}
namespace {
__device__ __forceinline__ unsigned byte4(int x){return unsigned(x)&255u;}
__device__ __forceinline__ unsigned join4(unsigned code){
    unsigned a=__shfl_sync(0xffffffffu,code,0,4);
    unsigned b=__shfl_sync(0xffffffffu,code,1,4);
    unsigned c=__shfl_sync(0xffffffffu,code,2,4);
    unsigned d=__shfl_sync(0xffffffffu,code,3,4);
    return a|(b<<8)|(c<<16)|(d<<24);
}
// One lane per activation; independently quantize each weight-scale group.
// q0 ~= x/s; q1 ~= (x-q0*s)/(s/128). The second digit is a residual,
// not a change to the stored model weights.
template<unsigned G,bool RES> __global__ void prepare_digits(const float* x,unsigned cols,std::uint32_t* hi,std::uint32_t* lo,float* scales){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    float v=i<cols?x[i]:0.0f;
    unsigned bad=!isfinite(v);
    float m=bad?0.0f:fabsf(v);
    for(unsigned step=G/2;step;step>>=1){
        m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,step,G));
        bad|=__shfl_xor_sync(0xffffffffu,bad,step,G);
    }
    float s=m*(1.0f/127.0f);
    // Underflow and nonfinite groups take the FP32 route inside the
    // projection. Never convert a NaN/Inf to an integer.
    if(bad||(m>0.0f&&(s==0.0f||(RES&&s*(1.0f/128.0f)==0.0f))))s=-1.0f;
    int q=0,r=0;
    if(s>0.0f){
        q=__float2int_rn(fminf(127.0f,fmaxf(-127.0f,v/s)));
        if constexpr(RES){
            float residual=fmaf(-float(q),s,v);
            r=__float2int_rn(fminf(127.0f,fmaxf(-127.0f,residual/(s*(1.0f/128.0f)))));
        }
    }
    unsigned h=join4(byte4(q)),l=0;
    if constexpr(RES)l=join4(byte4(r));
    if(i<cols){
        if(i%4==0){hi[i/4]=h;if constexpr(RES)lo[i/4]=l;}
        if(i%G==0)scales[i/G]=s;
    }
}
template<int T> __device__ __forceinline__ float float_group(const std::uint8_t* p,unsigned g,float dot,float sum){
    if constexpr(T==8)return scale16(p)*dot;
    else if constexpr(T==2||T==6)return scale16(p)*fmaf(-(T==2?8.0f:16.0f),sum,dot);
    else if constexpr(T==3||T==7)return fmaf(scale16(p),dot,scale16(p+2)*sum);
    else if constexpr(T==12||T==13){
        const auto* q=p+4;unsigned d,m;
        if(g<4){d=q[g]&63;m=q[g+4]&63;}
        else{d=(q[g+4]&15)|((q[g-4]>>6)<<4);m=(q[g+4]>>4)|((q[g]>>6)<<4);}
        return fmaf(scale16(p)*float(d),dot,-scale16(p+2)*float(m)*sum);
    }else{
        int sc=int(p[192+g]);if(sc>=128)sc-=256;
        return scale16(p+208)*float(sc)*fmaf(-32.0f,sum,dot);
    }
}
template<int T> __device__ __forceinline__ float direct_group(const std::uint8_t* p,unsigned g,const float* x){
    using S=QSpec<T>;float dot=0,sum=0;
    for(unsigned j=0;j<S::gw/4;++j){
        unsigned q=codes4<T>(p,g,j);
        #pragma unroll
        for(unsigned k=0;k<4;++k){
            int code=int((q>>(8*k))&255u);
            if constexpr(T==8)if(code>=128)code-=256;
            float a=x[4*j+k];dot=fmaf(float(code),a,dot);
            if constexpr(S::offset)sum+=a;
        }
    }
    return float_group<T>(p,g,dot,sum);
}
template<int T,int DIGITS> __global__ void projection(const std::uint8_t* w,const float* x,
            const std::uint32_t* hi,const std::uint32_t* lo,const float* scales,
            float* y,unsigned rows,unsigned blocks){
    using S=QSpec<T>;
    unsigned row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    if(row>=rows)return;
    float v=0;
    for(unsigned gi=lane;gi<blocks*S::groups;gi+=32){
        unsigned k=gi/S::groups,g=gi%S::groups;
        const auto* p=w+(std::size_t(row)*blocks+k)*S::stride;
        if constexpr(DIGITS==0)v+=direct_group<T>(p,g,x+std::size_t(gi)*S::gw);
        else{
            float s=scales[gi];
            if(s<0.0f){v+=direct_group<T>(p,g,x+std::size_t(gi)*S::gw);continue;}
            if(s==0.0f)continue;
            int d0=0,d1=0,s0=0,s1=0;
            for(unsigned j=0;j<S::gw/4;++j){
                unsigned q=codes4<T>(p,g,j);
                unsigned a=hi[std::size_t(gi)*(S::gw/4)+j];
                d0=__dp4a(int(q),int(a),d0);
                if constexpr(S::offset)s0=__dp4a(int(a),0x01010101,s0);
                if constexpr(DIGITS==2){
                    unsigned b=lo[std::size_t(gi)*(S::gw/4)+j];
                    d1=__dp4a(int(q),int(b),d1);
                    if constexpr(S::offset)s1=__dp4a(int(b),0x01010101,s1);
                }
            }
            float z=finish_group<T>(p,g,d0,s0);
            if constexpr(DIGITS==2)z=fmaf(finish_group<T>(p,g,d1,s1),1.0f/128.0f,z);
            v=fmaf(z,s,v);
        }
    }
    for(unsigned step=16;step;step>>=1)v+=__shfl_down_sync(0xffffffffu,v,step);
    if(!lane)y[row]=v;
}
// Q8_1-compatible activation ABI: original x sum and scale rounded
// to half, but stored as floats here to simplify addressing. Codes use
// the unrounded scale and round-to-nearest-away-from-zero (not RN-even).
// Same 32-wide activation groups for both Q6_K 16-wide weight groups.
// Formula follows pinned b11960 CUDA MMVQ quantize_q8_1 / vecdotq.
// No promise of identical floating reduction order.
template<bool ORDERED,bool SHARED=false> __global__ void prepare_q8_1(const float* x,unsigned cols,std::uint32_t* q,float2* ds,std::int16_t* sums){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    float v=i<cols?x[i]:0.0f;
    unsigned bad=!isfinite(v);
    float a=bad?0.0f:fabsf(v),sum=bad?0.0f:v;
    for(unsigned k=16;k;k>>=1){
        a=fmaxf(a,__shfl_xor_sync(0xffffffffu,a,k));
        sum+=__shfl_xor_sync(0xffffffffu,sum,k);
        bad|=__shfl_xor_sync(0xffffffffu,bad,k);
    }
    float d=ORDERED?a*(1.0f/127.0f):a/127.0f;
    float hd=__half2float(__float2half_rn(d)),hs=__half2float(__float2half_rn(sum));
    // For values outside the normal finite Q8_1 range use the original
    // FP32 group. This is an explicit exception to stock semantics.
    bool fallback=bad||!isfinite(hd)||!isfinite(hs)||(a>0&&d==0);
    int z=0;
    if(!fallback&&a>0){
        float ratio=ORDERED?__fdividef(v,d):v/d;
        z=int(roundf(fminf(127.0f,fmaxf(-127.0f,ratio))));
    }
    unsigned packed=join4(byte4(z));
    if constexpr(SHARED){
        // Each partial pairs four adjacent lanes with the four lanes
        // 16 positions away. Bound: 8*127=1016, exactly fits int16.
        int s=z;
        s+=__shfl_xor_sync(0xffffffffu,s,1);
        s+=__shfl_xor_sync(0xffffffffu,s,2);
        s+=__shfl_xor_sync(0xffffffffu,s,16);
        if(i<cols&&(i%32)<16&&i%4==0)sums[(i/32)*4+(i%32)/4]=static_cast<std::int16_t>(s);
    }
    if(i<cols){
        if(i%4==0)q[i/4]=packed;
        if(i%32==0)ds[i/32]=make_float2(fallback?-1.0f:hd,fallback?0.0f:hs);
    }
}
template<int T> __device__ __forceinline__ float q8_1_group(const std::uint8_t* p,unsigned g,int dot,int sum,float2 ds){
    if constexpr(T==6){
        // GGML Q5_0 subtracts 16 * original FP32 activation sum
        // (half-rounded), not 16 * sum(integer codes) * rounded scale.
        return scale16(p)*fmaf(float(dot),ds.x,-16.0f*ds.y);
    }else if constexpr(T==8){
        return (scale16(p)*ds.x)*float(dot);
    }else if constexpr(T==12||T==13){
        const auto* s=p+4;unsigned d,m;
        if(g<4){d=s[g]&63;m=s[g+4]&63;}
        else{d=(s[g+4]&15)|((s[g-4]>>6)<<4);m=(s[g+4]>>4)|((s[g]>>6)<<4);}
        return fmaf(scale16(p),ds.x*float(int(d)*dot),-scale16(p+2)*(ds.x*float(int(m)*sum)));
    }else if constexpr(T==14){
        int sc=int(p[192+g]);if(sc>=128)sc-=256;
        return scale16(p+208)*(ds.x*float(sc*(dot-32*sum)));
    }else return 0.0f; // unsupported by prepare()
}
template<int T> __global__ void projection_q8_1(const std::uint8_t* w,const float* x,
        const std::uint32_t* q,const float2* ds,float* y,unsigned rows,unsigned blocks){
    using S=QSpec<T>;
    unsigned row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    if(row>=rows)return;
    float v=0;
    for(unsigned gi=lane;gi<blocks*S::groups;gi+=32){
        unsigned k=gi/S::groups,g=gi%S::groups;
        const auto* p=w+(std::size_t(row)*blocks+k)*S::stride;
        const auto* a=q+std::size_t(gi)*(S::gw/4);
        float2 scale=ds[gi/(32/S::gw)];
        if(scale.x<0){
            v+=direct_group<T>(p,g,x+std::size_t(gi)*S::gw);continue;
        }
        int dot=0,sum=0;
        for(unsigned j=0;j<S::gw/4;++j){
            dot=__dp4a(int(codes4<T>(p,g,j)),int(a[j]),dot);
            if constexpr(T==12||T==13||T==14)sum=__dp4a(int(a[j]),0x01010101,sum);
        }
        v+=q8_1_group<T>(p,g,dot,sum,scale);
    }
    for(unsigned step=16;step;step>>=1)v+=__shfl_down_sync(0xffffffffu,v,step);
    if(!lane)y[row]=v;
}
// Reproduce the generic NVIDIA MMVQ numerical schedule for an
// unfused, single-column matvec (pinned b11960). Each logical thread
// owns two packed 32-bit words for each of its partial groups. Keep
// separate accumulators for the affine scale and minimum terms until
// the same reduction boundary as the reference. Four warps contribute
// to one output row, including small-K shapes. No dense weight staging.
template<int T,bool SHARED=false,bool PAIRED=false> __device__ __forceinline__ float ordered_partial(
        const std::uint8_t* p,unsigned part,const std::uint32_t* a,
        const float2* ds,const float* x,const std::int16_t* sums){
    if constexpr(T==8||T==6){
        if(ds[0].x<0.0f)return part?0.0f:direct_group<T>(p,0,x);
        int dot=0;
        if constexpr(T==8){
            unsigned j=2*part;
            dot=__dp4a(int(codes4<T>(p,0,j)),int(a[j]),0);
            dot=__dp4a(int(codes4<T>(p,0,j+1)),int(a[j+1]),dot);
            return (scale16(p)*ds[0].x)*float(dot);
        }else{
            unsigned j=2*part;
            for(unsigned k=0;k<2;++k){
                dot=__dp4a(int(codes4<T>(p,0,j+k)),int(a[j+k]),dot);
                dot=__dp4a(int(codes4<T>(p,0,j+k+4)),int(a[j+k+4]),dot);
            }
            // Each of the two partial sums carries half the full 16*x sum correction.
            return scale16(p)*(float(dot)*ds[0].x-8.0f*ds[0].y);
        }
    }else if constexpr(T==12||T==13){
        unsigned g0=2*(part/4),j=part%4;
        // For even g0 and g0+1, qs is the same two packed words.
        // Q5_K's qh words are likewise shared. Load each once, then
        // obtain both groups by shift/mask. No weight transposition.
        // Q4_K/Q5_K strides and these offsets are multiples of four;
        // submit_impl checks the base address. Read-only aligned loads.
        unsigned packed0=0,packed1=0,high0=0,high1=0;
        if constexpr(PAIRED){
            static_assert(SHARED);
            constexpr unsigned off=T==12?16:48;
            const auto* qs=reinterpret_cast<const unsigned*>(p+off+(g0/2)*32);
            packed0=__ldg(qs+j);
            packed1=__ldg(qs+j+4);
            if constexpr(T==13){
                const auto* qh=reinterpret_cast<const unsigned*>(p+16);
                high0=__ldg(qh+j);
                high1=__ldg(qh+j+4);
            }
        }
        float scaled_dot=0.0f,scaled_min=0.0f,exception=0.0f;
        for(unsigned i=0;i<2;++i){
            unsigned g=g0+i;
            if(ds[g].x<0.0f){
                if(!j)exception+=direct_group<T>(p,g,x+32*g);
                continue;
            }
            unsigned u=a[8*g+j],v=a[8*g+j+4];
            unsigned q0,q1;
            if constexpr(PAIRED){
                q0=(packed0>>(4*i))&0x0f0f0f0fu;
                q1=(packed1>>(4*i))&0x0f0f0f0fu;
                if constexpr(T==13){
                    q0|=((high0>>g)&0x01010101u)<<4;
                    q1|=((high1>>g)&0x01010101u)<<4;
                }
            }else{
                q0=codes4<T>(p,g,j);q1=codes4<T>(p,g,j+4);
            }
            int dot=__dp4a(int(q0),int(u),0);
            dot=__dp4a(int(q1),int(v),dot);
            int sum;
            if constexpr(SHARED)sum=int(sums[4*g+j]);
            else{
                sum=__dp4a(0x01010101,int(u),0);
                sum=__dp4a(0x01010101,int(v),sum);
            }
            const auto* s=p+4;unsigned d,m;
            if(g<4){d=s[g]&63;m=s[g+4]&63;}
            else{d=(s[g+4]&15)|((s[g-4]>>6)<<4);m=(s[g+4]>>4)|((s[g]>>6)<<4);}
            scaled_dot+=ds[g].x*float(int(d)*dot);
            scaled_min+=ds[g].x*float(int(m)*sum);
        }
        if(exception!=0.0f)return scale16(p)*scaled_dot-scale16(p+2)*scaled_min+exception;
        return scale16(p)*scaled_dot-scale16(p+2)*scaled_min;
    }else if constexpr(T==14){
        unsigned g0=8*(part/8)+2*((part%8)/4)+(part%4)/2;
        unsigned j=2*(part%2);
        float scaled_dot=0.0f,exception=0.0f;
        for(unsigned i=0;i<2;++i){
            unsigned g=g0+4*i;
            if(ds[g/2].x<0.0f){
                if(!j)exception+=direct_group<T>(p,g,x+16*g);
                continue;
            }
            int dot=0;
            for(unsigned k=0;k<2;++k){
                unsigned u=a[4*g+j+k];
                dot=__dp4a(int(codes4<T>(p,g,j+k)),int(u),dot);
                dot=__dp4a(int(0xe0e0e0e0u),int(u),dot);
            }
            int sc=int(p[192+g]);if(sc>=128)sc-=256;
            scaled_dot+=ds[g/2].x*float(sc*dot);
        }
        if(exception!=0.0f)return scale16(p+208)*scaled_dot+exception;
        return scale16(p+208)*scaled_dot;
    }else return 0.0f;
}
template<int T,bool SHARED=false,bool PAIRED=false> __global__ void projection_ordered(const std::uint8_t* w,const float* x,
        const std::uint32_t* q,const float2* ds,float* y,unsigned rows,unsigned blocks,const std::int16_t* sums){
    using S=QSpec<T>;
    constexpr unsigned PARTS=T==6?2:T==8?4:16;
    constexpr unsigned STEP=128/PARTS;
    unsigned row=blockIdx.x,tid=threadIdx.x,lane=tid%32,part=tid%PARTS;
    if(row>=rows)return;
    float v=0;
    for(unsigned b=tid/PARTS;b<blocks;b+=STEP){
        const auto* p=w+(std::size_t(row)*blocks+b)*S::stride;
        v+=ordered_partial<T,SHARED,PAIRED>(p,part,q+std::size_t(b)*(S::n/4),
                                ds+std::size_t(b)*(S::n/32),x+std::size_t(b)*S::n,
                                SHARED?sums+std::size_t(b)*(S::n/8):nullptr);
    }
    __shared__ float partials[96];
    if(tid>=32)partials[tid-32]=v;
    __syncthreads();
    if(tid>=32)return;
    v+=partials[lane];
    v+=partials[lane+32];
    v+=partials[lane+64];
    for(unsigned step=16;step;step>>=1)v+=__shfl_xor_sync(0xffffffffu,v,step);
    if(!lane)y[row]=v;
}
template<int T> cudaError_t launch(const Plan& p,const std::uint8_t* w,const float* x,float* y,std::uint8_t* scratch,cudaStream_t stream,bool reuse){
    using S=QSpec<T>;unsigned blocks=p.cols/S::n;
    const dim3 grid((p.rows+3)/4),threads(128);
    if(p.route==Route::fp32){
        projection<T,0><<<grid,threads,0,stream>>>(w,x,nullptr,nullptr,nullptr,y,p.rows,blocks);
    }else if(q8_policy(p.route)){
        auto* q=reinterpret_cast<std::uint32_t*>(scratch+p.high_offset);
        auto* ds=reinterpret_cast<float2*>(scratch+p.scale_offset);
        if(shared_policy(p.route)){
            if constexpr(T==12||T==13){
                auto* sums=reinterpret_cast<std::int16_t*>(ds+p.cols/32);
                if(!reuse){
                    prepare_q8_1<true,true><<<(p.cols+127)/128,128,0,stream>>>(x,p.cols,q,ds,sums);
                    auto err=cudaPeekAtLastError();if(err!=cudaSuccess)return err;
                }
                if(p.route==Route::q8_1_paired)projection_ordered<T,true,true><<<p.rows,128,0,stream>>>(w,x,q,ds,y,p.rows,blocks,sums);
                else projection_ordered<T,true><<<p.rows,128,0,stream>>>(w,x,q,ds,y,p.rows,blocks,sums);
            }else return cudaErrorInvalidValue;
        }else if(p.route==Route::q8_1_ordered){
            prepare_q8_1<true><<<(p.cols+127)/128,128,0,stream>>>(x,p.cols,q,ds,nullptr);
            auto err=cudaPeekAtLastError();if(err!=cudaSuccess)return err;
            projection_ordered<T><<<p.rows,128,0,stream>>>(w,x,q,ds,y,p.rows,blocks,nullptr);
        }else{
            prepare_q8_1<false><<<(p.cols+127)/128,128,0,stream>>>(x,p.cols,q,ds,nullptr);
            auto err=cudaPeekAtLastError();if(err!=cudaSuccess)return err;
            projection_q8_1<T><<<grid,threads,0,stream>>>(w,x,q,ds,y,p.rows,blocks);
        }
    }else{
        auto* hi=reinterpret_cast<std::uint32_t*>(scratch+p.high_offset);
        auto* lo=p.route==Route::digit8_residual?reinterpret_cast<std::uint32_t*>(scratch+p.low_offset):nullptr;
        auto* scales=reinterpret_cast<float*>(scratch+p.scale_offset);
        unsigned tiles=(p.cols+127)/128;
        if(p.route==Route::digit8_residual)prepare_digits<S::gw,true><<<tiles,128,0,stream>>>(x,p.cols,hi,lo,scales);
        else prepare_digits<S::gw,false><<<tiles,128,0,stream>>>(x,p.cols,hi,lo,scales);
        auto err=cudaPeekAtLastError();if(err!=cudaSuccess)return err;
        if(p.route==Route::digit8_residual)projection<T,2><<<grid,threads,0,stream>>>(w,x,hi,lo,scales,y,p.rows,blocks);
        else projection<T,1><<<grid,threads,0,stream>>>(w,x,hi,nullptr,scales,y,p.rows,blocks);
    }
    return cudaPeekAtLastError();
}
bool span_ok(const void* p,std::size_t n,std::size_t align){
    if(!n)return true;
    auto a=reinterpret_cast<std::uintptr_t>(p);
    return a&&a%align==0&&n<=std::numeric_limits<std::uintptr_t>::max()-a;
}
bool overlaps(const void* a,std::size_t n,const void* b,std::size_t m){
    if(!n||!m)return false;
    auto x=reinterpret_cast<std::uintptr_t>(a),y=reinterpret_cast<std::uintptr_t>(b);
    return x<y+m&&y<x+n;
}
} // namespace
static cudaError_t submit_impl(const Plan& p,unsigned expert,const void* weights,std::size_t weight_bytes,
                   const float* x,std::size_t input_bytes,float* y,std::size_t output_bytes,
                   void* scratch,std::size_t scratch_bytes,cudaStream_t stream,bool reuse) noexcept {
    if(reuse&&!shared_policy(p.route))return cudaErrorInvalidValue;
    Plan canonical;
    if(!prepare(canonical,p.type,p.rows,p.cols,p.experts,p.route)||!(canonical==p)||expert>=p.experts||
       weight_bytes<p.weight_bytes||input_bytes<std::size_t(p.cols)*4||output_bytes<std::size_t(p.rows)*4||scratch_bytes<p.workspace_bytes)
        return cudaErrorInvalidValue;
    const auto xn=std::size_t(p.cols)*4,yn=std::size_t(p.rows)*4,sn=p.workspace_bytes;
    if(!span_ok(weights,p.weight_bytes,p.route==Route::q8_1_paired?alignof(unsigned):1)||!span_ok(x,xn,4)||!span_ok(y,yn,4)||!span_ok(scratch,sn,q8_policy(p.route)?alignof(float2):4)||
       overlaps(y,yn,weights,p.weight_bytes)||overlaps(y,yn,x,xn)||
       overlaps(scratch,sn,weights,p.weight_bytes)||overlaps(scratch,sn,x,xn)||overlaps(scratch,sn,y,yn))
        return cudaErrorInvalidValue;
    const auto* w=static_cast<const std::uint8_t*>(weights)+std::size_t(expert)*p.expert_bytes;
    auto* s=static_cast<std::uint8_t*>(scratch);
    switch(p.type){
        case 2:return launch<2>(p,w,x,y,s,stream,reuse);case 3:return launch<3>(p,w,x,y,s,stream,reuse);
        case 6:return launch<6>(p,w,x,y,s,stream,reuse);case 7:return launch<7>(p,w,x,y,s,stream,reuse);
        case 8:return launch<8>(p,w,x,y,s,stream,reuse);case 12:return launch<12>(p,w,x,y,s,stream,reuse);
        case 13:return launch<13>(p,w,x,y,s,stream,reuse);case 14:return launch<14>(p,w,x,y,s,stream,reuse);
        default:return cudaErrorInvalidValue;
    }
}
cudaError_t submit(const Plan& p,unsigned expert,const void* weights,std::size_t weight_bytes,
                   const float* x,std::size_t input_bytes,float* y,std::size_t output_bytes,
                   void* scratch,std::size_t scratch_bytes,cudaStream_t stream) noexcept {
    return submit_impl(p,expert,weights,weight_bytes,x,input_bytes,y,output_bytes,scratch,scratch_bytes,stream,false);
}
cudaError_t submit_prepared(const Plan& p,unsigned expert,const void* weights,std::size_t weight_bytes,
                   const float* x,std::size_t input_bytes,float* y,std::size_t output_bytes,
                   void* scratch,std::size_t scratch_bytes,cudaStream_t stream) noexcept {
    return submit_impl(p,expert,weights,weight_bytes,x,input_bytes,y,output_bytes,scratch,scratch_bytes,stream,true);
}
} // namespace roots::rax2::runtime
