#include "rax-runtime.h"
#include "sparse-packed-delta.h"
#include "hierarchical-memo.h"
#include "ready-rcp-reader.h"
#include "operation-memo-layout.h"
#include "generic-operation-memo.cuh"
#include "rax-packed.cuh"
#if defined(ROOTS_RAX_NATIVE_CACHE)
#include "native-executable-cache.cuh"
#endif
#include <cmath>
#include <limits>
namespace roots::rax2::runtime {
using namespace roots::rax2::packed_cuda;
static constexpr bool shared_policy(Route r){return r==Route::q8_1_shared||r==Route::q8_1_paired;}
static constexpr bool q8_policy(Route r){return r==Route::q8_1_compat||r==Route::q8_1_ordered||shared_policy(r);}
bool prepare(Plan& out,std::uint32_t type,std::uint32_t rows,std::uint32_t cols,std::uint32_t experts,Route route) noexcept {
    static_assert(sizeof(float2)==2*sizeof(float));
    return prepare_plan(out,type,rows,cols,experts,route);
}
bool prepare_routed(RoutedPlan& out,std::uint32_t type,std::uint32_t rows,
        std::uint32_t cols,std::uint32_t experts,std::uint32_t slots,
        std::uint32_t input_vectors,Route route) noexcept {
    out={};Plan p;
    if((!shared_policy(route)&&route!=Route::q8_1_ordered)||!prepare(p,type,rows,cols,experts,route)||
       !slots||slots>experts||slots>max_routed_slots||(input_vectors!=1&&input_vectors!=slots))return false;
    // Matrix dimensions and the CUDA grid-Y limit bound these
    // products; check size_t before converting.
    std::uint64_t sizes[]={std::uint64_t(cols)*input_vectors*4,
        std::uint64_t(rows)*slots*4,std::uint64_t(slots)*4,
        std::uint64_t(slots)*4,std::uint64_t(p.workspace_bytes)*input_vectors};
    for(auto n:sizes)if(n>std::numeric_limits<std::size_t>::max())return false;
    out.matrix=p;out.slots=slots;out.input_vectors=input_vectors;
    out.input_bytes=std::size_t(sizes[0]);out.output_bytes=std::size_t(sizes[1]);
    out.id_bytes=std::size_t(sizes[2]);out.status_bytes=std::size_t(sizes[3]);
    out.workspace_bytes=std::size_t(sizes[4]);return true;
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
template<bool ORDERED,bool SHARED=false,bool ROUTED=false> __global__ void prepare_q8_1(const float* x,unsigned cols,std::uint32_t* q,float2* ds,std::int16_t* sums,const std::uint32_t* memo_hit){
    if(memo_hit&&*memo_hit)return;
    if constexpr(ROUTED){
        static_assert(SHARED||ORDERED);
        // Per-vector slices: cols code bytes, cols/32 float2 metadata,
        // cols/32 * 4 int16 sums. K block geometry aligns each slice.
        std::size_t slot=blockIdx.y, stride=std::size_t(cols)*(SHARED?6:5)/4;
        x+=slot*cols;
        q=reinterpret_cast<std::uint32_t*>(reinterpret_cast<std::uint8_t*>(q)+slot*stride);
        ds=reinterpret_cast<float2*>(reinterpret_cast<std::uint8_t*>(ds)+slot*stride);
        if constexpr(SHARED)sums=reinterpret_cast<std::int16_t*>(reinterpret_cast<std::uint8_t*>(sums)+slot*stride);
    }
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
// The stock Q8_0 MMVQ loop inlines d8_0*d8_1*dot into its
// accumulator, with CUDA FMA contraction enabled. The exceptional-input
// branch in ordered_partial can hide the final multiply from contraction.
// Specify the rounded scale product and the single-rounded accumulation
// explicitly; keep the original exceptional-input path and other formats.
// This helper is also extracted into the shape-specialized NVRTC source.
template<int T,bool SHARED=false,bool PAIRED=false> __device__ __forceinline__ float ordered_accumulate(
        float acc,const std::uint8_t* p,unsigned part,const std::uint32_t* a,
        const float2* ds,const float* x,const std::int16_t* sums){
    if constexpr(T==8){
        if(ds[0].x>=0.0f){
            const unsigned j=2*part;
            int dot=__dp4a(int(codes4<T>(p,0,j)),int(a[j]),0);
            dot=__dp4a(int(codes4<T>(p,0,j+1)),int(a[j+1]),dot);
            const float scale=__fmul_rn(scale16(p),ds[0].x);
            return __fmaf_rn(scale,float(dot),acc);
        }
    }
    if constexpr(T==14){
        // Match the two inner MMVQ Q6_K scale accumulations and the
        // outer block FMA explicitly. Keep exceptional inputs on the
        // original reference path rather than changing their semantics.
        const unsigned g0=8*(part/8)+2*((part%8)/4)+(part%4)/2;
        const unsigned j=2*(part%2);
        if(ds[g0/2].x>=0.0f&&ds[(g0+4)/2].x>=0.0f){
            float scaled=0.0f;
            #pragma unroll
            for(unsigned i=0;i<2;++i){
                const unsigned g=g0+4*i;
                int dot=0;
                #pragma unroll
                for(unsigned k=0;k<2;++k){
                    const unsigned u=a[4*g+j+k];
                    dot=__dp4a(int(codes4<T>(p,g,j+k)),int(u),dot);
                    dot=__dp4a(int(0xe0e0e0e0u),int(u),dot);
                }
                int sc=int(p[192+g]);if(sc>=128)sc-=256;
                scaled=__fmaf_rn(ds[g/2].x,float(sc*dot),scaled);
            }
            return __fmaf_rn(scale16(p+208),scaled,acc);
        }
    }
    return acc+ordered_partial<T,SHARED,PAIRED>(p,part,a,ds,x,sums);
}
template<int T,bool SHARED=false,bool PAIRED=false> __global__ void projection_ordered(const std::uint8_t* w,const float* x,
        const std::uint32_t* q,const float2* ds,float* y,unsigned rows,unsigned blocks,const std::int16_t* sums,const std::uint32_t* memo_hit=nullptr){
    if(memo_hit&&*memo_hit)return;
    using S=QSpec<T>;
    constexpr unsigned PARTS=T==6?2:T==8?4:16;
    constexpr unsigned STEP=128/PARTS;
    unsigned row=blockIdx.x,tid=threadIdx.x,lane=tid%32,part=tid%PARTS;
    if(row>=rows)return;
    float v=0;
    for(unsigned b=tid/PARTS;b<blocks;b+=STEP){
        const auto* p=w+(std::size_t(row)*blocks+b)*S::stride;
        v=ordered_accumulate<T,SHARED,PAIRED>(v,p,part,q+std::size_t(b)*(S::n/4),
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
// Q/K/V producers share a single prepared activation and one flattened
// launch grid, but every output row retains the canonical ordered sum.
struct QkvGroupDevice{
    const std::uint8_t* weights[3]{};
    float* outputs[3]{};
    unsigned rows[3]{},count=0;
};
template<int T,bool SHARED,bool PAIRED>
__global__ void projection_qkv_group(QkvGroupDevice group,const float* x,
        const std::uint32_t* q,const float2* ds,unsigned blocks,const std::int16_t* sums){
    using S=QSpec<T>;
    constexpr unsigned PARTS=T==6?2:T==8?4:16,STEP=128/PARTS;
    unsigned row=blockIdx.x,g=0;
    while(g<group.count&&row>=group.rows[g]){row-=group.rows[g];++g;}
    if(g>=group.count)return;
    const auto* w=group.weights[g];
    const unsigned tid=threadIdx.x,lane=tid%32,part=tid%PARTS;
    float v=0;
    for(unsigned b=tid/PARTS;b<blocks;b+=STEP){
        const auto* p=w+(std::size_t(row)*blocks+b)*S::stride;
        v=ordered_accumulate<T,SHARED,PAIRED>(v,p,part,q+std::size_t(b)*(S::n/4),
            ds+std::size_t(b)*(S::n/32),x+std::size_t(b)*S::n,
            SHARED?sums+std::size_t(b)*(S::n/8):nullptr);
    }
    __shared__ float partials[96];
    if(tid>=32)partials[tid-32]=v;
    __syncthreads();
    if(tid>=32)return;
    v+=partials[lane];v+=partials[lane+32];v+=partials[lane+64];
    for(unsigned step=16;step;step>>=1)v+=__shfl_xor_sync(0xffffffffu,v,step);
    if(!lane)group.outputs[g][row]=v;
}
// One block per output row and routed slot. All threads in a block
// observe the same immutable ID, including the invalid-ID branch.
// Preserve the verified single-vector ordered reduction schedule.
template<int T,bool PAIRED,bool INDIRECT,bool SHARED> __global__ void projection_routed(
        const std::uint8_t* weights,const ExpertRegion* table,const float* inputs,const std::int32_t* ids,
        float* outputs,std::uint32_t* status,const std::uint8_t* scratch,
        unsigned rows,unsigned cols,unsigned experts,unsigned input_vectors,
        std::size_t expert_bytes,std::size_t scratch_stride,const std::uint32_t* memo_hit){
    using S=QSpec<T>;
    static_assert(T==6||T==8||T==12||T==13||T==14);
    constexpr unsigned PARTS=T==6?2:T==8?4:16,STEP=128/PARTS;
    unsigned row=blockIdx.x,slot=blockIdx.y,tid=threadIdx.x,lane=tid%32,part=tid%PARTS;
    const int id=ids[slot];
    unsigned error=(id>=0&&unsigned(id)<experts)?0u:1u;
    if(memo_hit&&*memo_hit){
        // Lookup already copied an exact previously successful result.
        // Still audit ordered IDs. No weight or scratch reads on hits.
        if(!tid&&!row)status[slot]=error;
        if(error&&!tid)outputs[std::size_t(slot)*rows+row]=__int_as_float(0x7fc00000);
        return;
    }
    const std::uint8_t* w=nullptr;
    if(!error){
        if constexpr(INDIRECT){
            const auto region=table[unsigned(id)];
            // Arithmetic guards only. The fabric owner proves that
            // nonzero published addresses refer to live allocations.
            if(!region.address||region.address%4||region.length<expert_bytes||
               region.length>~std::uint64_t(0)-region.address)error=2;
            else w=reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(region.address));
        }else w=weights+std::size_t(id)*expert_bytes;
    }
    if(!tid&&!row)status[slot]=error;
    float* y=outputs+std::size_t(slot)*rows;
    if(error){
        if(!tid)y[row]=__int_as_float(0x7fc00000);
        return;
    }
    const unsigned input_slot=input_vectors==1?0:slot;
    const auto* x=inputs+std::size_t(input_slot)*cols;
    const auto* s=scratch+std::size_t(input_slot)*scratch_stride;
    const auto* q=reinterpret_cast<const std::uint32_t*>(s);
    const auto* ds=reinterpret_cast<const float2*>(s+cols);
    const auto* sums=SHARED?reinterpret_cast<const std::int16_t*>(ds+cols/32):nullptr;
    const unsigned blocks=cols/S::n;
    float v=0;
    for(unsigned b=tid/PARTS;b<blocks;b+=STEP){
        const auto* p=w+(std::size_t(row)*blocks+b)*S::stride;
        v=ordered_accumulate<T,SHARED,PAIRED>(v,p,part,q+std::size_t(b)*(S::n/4),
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
// One cache bank for each active expert; match the prior expert identity
// before assigning new banks. Slot order remains exactly the router's order.
// Tags are zero for invalid/uninitialized banks. Weight location may change,
// but each immutable model expert's bytes must not.
__global__ void partial_route_map(const ExpertRegion* table,const std::int32_t* ids,
        unsigned experts,unsigned slots,std::size_t one,unsigned* tags,unsigned* mapping,
        unsigned* reused,unsigned* used,unsigned* reuse_count,unsigned long long* counts,const unsigned* memo_hit){
    if((memo_hit&&*memo_hit)||blockIdx.x||threadIdx.x)return;
    for(unsigned i=0;i<slots;++i){used[i]=0;mapping[i]=0xffffffffu;reused[i]=0;}
    unsigned n=0;
    for(unsigned i=0;i<slots;++i){
        const int id=ids[i];
        if(id<0||unsigned(id)>=experts)continue;
        const auto r=table[unsigned(id)];
        if(!r.address||r.address%4||r.length<one||r.length>~std::uint64_t(0)-r.address)continue;
        const auto tag=unsigned(id)+1;
        for(unsigned j=0;j<slots;++j)if(!used[j]&&tags[j]==tag){
            mapping[i]=j;used[j]=1;reused[i]=1;++n;break;
        }
    }
    unsigned free=0;
    for(unsigned i=0;i<slots;++i)if(mapping[i]==0xffffffffu){
        while(used[free])++free;
        mapping[i]=free;used[free]=1;
        const int id=ids[i];unsigned tag=0;
        if(id>=0&&unsigned(id)<experts){
            const auto r=table[unsigned(id)];
            if(r.address&&!(r.address%4)&&r.length>=one&&r.length<=~std::uint64_t(0)-r.address)tag=unsigned(id)+1;
        }
        tags[free]=tag;
    }
    *reuse_count=n;counts[3]+=n;counts[4]+=slots;
}
// Compare packed signed codes once per activation word, not per output
// row. No FP32 identity assumption; the current scale is applied below.
__global__ void partial_activation_delta(const unsigned* q,unsigned* old,
        unsigned* delta,unsigned* mode,const unsigned* reuse_count,unsigned long long* counts,const unsigned* memo_hit){
    if(memo_hit&&*memo_hit)return;
    const auto i=threadIdx.x,b=blockIdx.x,at=b*64+i;
    const auto value=q[at];const auto diff=roots::rax2::sparse_delta::difference(old[at],value);
    old[at]=value;delta[at]=diff.packed;mode[at]=diff.mode;
    __syncthreads();
    const auto n=*reuse_count;
    const auto m=(i%8<4)?roots::rax2::hierarchical::pair_mode(mode[at],mode[at+4]):2u;
    const unsigned unchanged=__syncthreads_count(m==0),changed=__syncthreads_count(m==1);
    if(!i&&n){
        atomicAdd(counts,static_cast<unsigned long long>(unchanged)*n);
        atomicAdd(counts+1,static_cast<unsigned long long>(changed)*n);
        atomicAdd(counts+2,32ull*n);
    }
}
template<int T> __device__ __forceinline__ float ordered_partial_cached(
        const std::uint8_t* p,unsigned part,const unsigned* a,const float2* ds,
        const float* x,const std::int16_t* sums,const unsigned* delta,const unsigned* modes,
        roots::rax2::hierarchical::Dots* record,bool reuse){
    const unsigned g0=2*(part/4),j=part%4;
    roots::rax2::hierarchical::Dots saved{};
    if(reuse)saved=*record;
    float scaled_dot=0.0f,scaled_min=0.0f,exception=0.0f;
    #pragma unroll
    for(unsigned i=0;i<2;++i){
        const unsigned g=g0+i,k=8*g+j;
        const unsigned m=reuse?roots::rax2::hierarchical::pair_mode(modes[k],modes[k+4]):2;
        int dot=saved.value[i];
        if(m==2){
            dot=__dp4a(int(codes4<T>(p,g,j)),int(a[k]),0);
            dot=__dp4a(int(codes4<T>(p,g,j+4)),int(a[k+4]),dot);
        }else if(m==1){
            if(modes[k])dot=__dp4a(int(codes4<T>(p,g,j)),int(delta[k]),dot);
            else dot=__dp4a(int(codes4<T>(p,g,j+4)),int(delta[k+4]),dot);
        }
        saved.value[i]=static_cast<std::int16_t>(dot);
        if(ds[g].x<0.0f){
            if(!j)exception+=direct_group<T>(p,g,x+32*g);
            continue;
        }
        const int sum=int(sums[4*g+j]);
        const auto* s=p+4;unsigned d,z;
        if(g<4){d=s[g]&63;z=s[g+4]&63;}
        else{d=(s[g+4]&15)|((s[g-4]>>6)<<4);z=(s[g+4]>>4)|((s[g]>>6)<<4);}
        scaled_dot+=ds[g].x*float(int(d)*dot);
        scaled_min+=ds[g].x*float(int(z)*sum);
    }
    *record=saved;
    if(exception!=0.0f)return scale16(p)*scaled_dot-scale16(p+2)*scaled_min+exception;
    return scale16(p)*scaled_dot-scale16(p+2)*scaled_min;
}
template<int T> __global__ void projection_routed_partial(const ExpertRegion* table,
        const float* x,const std::int32_t* ids,float* y,unsigned* status,
        const unsigned* q,const float2* ds,const std::int16_t* sums,unsigned rows,
        unsigned cols,unsigned experts,std::size_t one,const unsigned* mapping,
        const unsigned* reused,const unsigned* delta,const unsigned* modes,
        roots::rax2::hierarchical::Dots* dots,const unsigned* memo_hit){
    const unsigned row=blockIdx.x,slot=blockIdx.y,tid=threadIdx.x,lane=tid%32,part=tid%16;
    const int id=ids[slot];unsigned error=(id>=0&&unsigned(id)<experts)?0u:1u;
    if(memo_hit&&*memo_hit){
        if(!tid&&!row)status[slot]=error;
        if(error&&!tid)y[std::size_t(slot)*rows+row]=__int_as_float(0x7fc00000);
        return;
    }
    const std::uint8_t* w=nullptr;
    if(!error){
        const auto r=table[unsigned(id)];
        if(!r.address||r.address%4||r.length<one||r.length>~std::uint64_t(0)-r.address)error=2;
        else w=reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(r.address));
    }
    if(!tid&&!row)status[slot]=error;
    auto* out=y+std::size_t(slot)*rows;
    if(error){if(!tid)out[row]=__int_as_float(0x7fc00000);return;}
    const unsigned blocks=cols/256;float v=0.0f;
    const auto bank=mapping[slot];
    for(unsigned b=tid/16;b<blocks;b+=8){
        const auto index=((std::size_t(bank)*rows+row)*blocks+b)*16+part;
        const auto* p=w+(std::size_t(row)*blocks+b)*QSpec<T>::stride;
        v+=ordered_partial_cached<T>(p,part,q+std::size_t(b)*64,ds+std::size_t(b)*8,
            x+std::size_t(b)*256,sums+std::size_t(b)*32,delta+std::size_t(b)*64,
            modes+std::size_t(b)*64,dots+index,reused[slot]!=0);
    }
    __shared__ float partials[96];
    if(tid>=32)partials[tid-32]=v;
    __syncthreads();
    if(tid>=32)return;
    v+=partials[lane];v+=partials[lane+32];v+=partials[lane+64];
    for(unsigned step=16;step;step>>=1)v+=__shfl_xor_sync(0xffffffffu,v,step);
    if(!lane)out[row]=v;
}
template<int T> cudaError_t launch_routed_partial(const RoutedPlan& p,const ExpertRegion* table,
        const float* x,const std::int32_t* ids,float* y,unsigned* status,std::uint8_t* scratch,
        RoutedPartialMemo cache,cudaStream_t stream,const unsigned* memo_hit){
    const auto& m=p.matrix;const auto l=roots::rax2::hierarchical::layout(m.rows,m.cols,p.slots);
    auto* c=static_cast<std::uint8_t*>(cache.data);
    auto word=[&](std::size_t offset){return reinterpret_cast<unsigned*>(c+offset);};
    auto* q=reinterpret_cast<unsigned*>(scratch+m.high_offset);
    auto* ds=reinterpret_cast<float2*>(scratch+m.scale_offset);
    auto* sums=reinterpret_cast<std::int16_t*>(ds+m.cols/32);
    prepare_q8_1<true,true,true><<<dim3((m.cols+127)/128,1),128,0,stream>>>(x,m.cols,q,ds,sums,memo_hit);
    auto err=cudaPeekAtLastError();if(err!=cudaSuccess)return err;
    auto* counts=reinterpret_cast<unsigned long long*>(c);
    auto* reused_count=word(sizeof(roots::rax2::hierarchical::Counters));
    partial_route_map<<<1,1,0,stream>>>(table,ids,m.experts,p.slots,m.expert_bytes,word(l.tags),
        word(l.mapping),word(l.reused),word(l.used),reused_count,counts,memo_hit);
    err=cudaPeekAtLastError();if(err!=cudaSuccess)return err;
    partial_activation_delta<<<m.cols/256,64,0,stream>>>(q,word(l.previous),word(l.delta),word(l.mode),reused_count,counts,memo_hit);
    err=cudaPeekAtLastError();if(err!=cudaSuccess)return err;
    projection_routed_partial<T><<<dim3(m.rows,p.slots),128,0,stream>>>(table,x,ids,y,status,q,ds,sums,
        m.rows,m.cols,m.experts,m.expert_bytes,word(l.mapping),word(l.reused),word(l.delta),word(l.mode),
        reinterpret_cast<roots::rax2::hierarchical::Dots*>(c+l.dots),memo_hit);
    return cudaPeekAtLastError();
}
template<int T,bool INDIRECT> cudaError_t launch_routed(const RoutedPlan& p,const std::uint8_t* w,
        const ExpertRegion* table,const float* x,const std::int32_t* ids,float* y,std::uint32_t* status,
        std::uint8_t* scratch,cudaStream_t stream,const std::uint32_t* memo_hit=nullptr,
        RoutedPreparation* preparation=nullptr){
    const auto& m=p.matrix;
    if(preparation){preparation->materialized=false;preparation->reused=false;}
#if defined(ROOTS_RAX_NATIVE_CACHE)
    auto* executable=native_cache::find(p,INDIRECT,stream);
    // Do not bypass preparation when a sibling consumes or shares it.
    // A prepared tile-four program can reuse the same scratch after prep.
    if(!preparation&&executable&&native_cache::execute(*executable,p,w,table,x,ids,y,status,scratch,memo_hit,stream,true))
        return cudaSuccess;
#endif
    auto* q=reinterpret_cast<std::uint32_t*>(scratch+m.high_offset);
    auto* ds=reinterpret_cast<float2*>(scratch+m.scale_offset);
    auto* sums=reinterpret_cast<std::int16_t*>(ds+m.cols/32);
    if(!preparation||!preparation->reuse){
        dim3 prep((m.cols+127)/128,p.input_vectors);
        // If a sibling may consume this scratch, produce it even when
        // this projection hits its result memo. Never advertise scratch
        // that was skipped by a device-side hit.
        const auto* preparation_gate=preparation?nullptr:memo_hit;
        if(shared_policy(m.route))prepare_q8_1<true,true,true><<<prep,128,0,stream>>>(x,m.cols,q,ds,sums,preparation_gate);
        else prepare_q8_1<true,false,true><<<prep,128,0,stream>>>(x,m.cols,q,ds,nullptr,preparation_gate);
        auto err=cudaPeekAtLastError();if(err!=cudaSuccess)return err;
    }
    if(preparation){preparation->materialized=true;preparation->reused=preparation->reuse;}
    dim3 grid(m.rows,p.slots);
#if defined(ROOTS_RAX_NATIVE_CACHE)
    if(executable&&native_cache::execute(*executable,p,w,table,x,ids,y,status,scratch,memo_hit,stream,false,true))
        return cudaSuccess;
    if(executable&&native_cache::execute(*executable,p,w,table,x,ids,y,status,scratch,memo_hit,stream))
        return cudaSuccess;
#endif
    if(m.route==Route::q8_1_paired)
        projection_routed<T,true,INDIRECT,true><<<grid,128,0,stream>>>(w,table,x,ids,y,status,scratch,
            m.rows,m.cols,m.experts,p.input_vectors,m.expert_bytes,m.workspace_bytes,memo_hit);
    else if(shared_policy(m.route))projection_routed<T,false,INDIRECT,true><<<grid,128,0,stream>>>(w,table,x,ids,y,status,scratch,
            m.rows,m.cols,m.experts,p.input_vectors,m.expert_bytes,m.workspace_bytes,memo_hit);
    else projection_routed<T,false,INDIRECT,false><<<grid,128,0,stream>>>(w,table,x,ids,y,status,scratch,
            m.rows,m.cols,m.experts,p.input_vectors,m.expert_bytes,m.workspace_bytes,memo_hit);
    const auto result=cudaPeekAtLastError();
#if defined(ROOTS_RAX_NATIVE_CACHE)
    if(result==cudaSuccess&&executable)
        native_cache::qualify(*executable,p,w,table,x,ids,y,status,scratch,memo_hit,stream);
#endif
    return result;
}
template<int T,bool SHARED=false,bool PAIRED=false>
cudaError_t launch_ordered_dense(const Plan& p,const std::uint8_t* w,const float* x,
        float* y,std::uint8_t* scratch,cudaStream_t stream,const std::uint32_t* memo_hit){
#if defined(ROOTS_RAX_NATIVE_CACHE)
    const auto native=native_cache::dense_plan(p);
    auto* executable=native_cache::find(native,false,stream,true);
    // Q8_0's alternate executable shares already prepared activations
    // across four output rows. Never dispatch it before preparation.
    if constexpr(T==8){
        if(executable&&native_cache::execute(*executable,native,w,nullptr,x,nullptr,y,nullptr,scratch,memo_hit,stream,true))
            return cudaSuccess;
    }
    if(executable&&native_cache::execute(*executable,native,w,nullptr,x,nullptr,y,nullptr,scratch,memo_hit,stream))
        return cudaSuccess;
#endif
    const auto* q=reinterpret_cast<const std::uint32_t*>(scratch+p.high_offset);
    const auto* ds=reinterpret_cast<const float2*>(scratch+p.scale_offset);
    const auto* sums=SHARED?reinterpret_cast<const std::int16_t*>(ds+p.cols/32):nullptr;
    projection_ordered<T,SHARED,PAIRED><<<p.rows,128,0,stream>>>(w,x,q,ds,y,p.rows,p.cols/QSpec<T>::n,sums,memo_hit);
    const auto result=cudaPeekAtLastError();
#if defined(ROOTS_RAX_NATIVE_CACHE)
    if(result==cudaSuccess&&executable)native_cache::qualify_dense(*executable,native,w,x,y,scratch,memo_hit,stream);
#endif
    return result;
}
template<int T> cudaError_t launch(const Plan& p,const std::uint8_t* w,const float* x,float* y,std::uint8_t* scratch,cudaStream_t stream,bool reuse,const std::uint32_t* memo_hit=nullptr,bool materialize=false){
    using S=QSpec<T>;unsigned blocks=p.cols/S::n;
    const dim3 grid((p.rows+3)/4),threads(128);
    if(p.route==Route::fp32){
        projection<T,0><<<grid,threads,0,stream>>>(w,x,nullptr,nullptr,nullptr,y,p.rows,blocks);
    }else if(q8_policy(p.route)){
#if defined(ROOTS_RAX_NATIVE_CACHE)
        // A qualified fused executable prepares activations inside the CTA;
        // shared/prepared callers retain their existing scratch contract.
        if(T!=8&&!reuse&&!materialize&&p.route!=Route::q8_1_compat&&p.cols<=8192&&p.rows>=4&&native_cache::fusion_enabled()){
            const auto native=native_cache::dense_plan(p);
            auto* executable=native_cache::find(native,false,stream,true);
            if(executable&&native_cache::execute(*executable,native,w,nullptr,x,nullptr,y,nullptr,scratch,memo_hit,stream,true))
                return cudaSuccess;
        }
#endif
        auto* q=reinterpret_cast<std::uint32_t*>(scratch+p.high_offset);
        auto* ds=reinterpret_cast<float2*>(scratch+p.scale_offset);
        if(shared_policy(p.route)){
            if constexpr(T==12||T==13){
                auto* sums=reinterpret_cast<std::int16_t*>(ds+p.cols/32);
                if(!reuse){
                    prepare_q8_1<true,true><<<(p.cols+127)/128,128,0,stream>>>(x,p.cols,q,ds,sums,memo_hit);
                    auto err=cudaPeekAtLastError();if(err!=cudaSuccess)return err;
                }
                if(p.route==Route::q8_1_paired)return launch_ordered_dense<T,true,true>(p,w,x,y,scratch,stream,memo_hit);
                return launch_ordered_dense<T,true>(p,w,x,y,scratch,stream,memo_hit);
            }else return cudaErrorInvalidValue;
        }else if(p.route==Route::q8_1_ordered){
            if(!reuse){
    prepare_q8_1<true><<<(p.cols+127)/128,128,0,stream>>>(x,p.cols,q,ds,nullptr,memo_hit);
                auto err=cudaPeekAtLastError();if(err!=cudaSuccess)return err;
            }
            return launch_ordered_dense<T>(p,w,x,y,scratch,stream,memo_hit);
        }else{
            if(!reuse){
    prepare_q8_1<false><<<(p.cols+127)/128,128,0,stream>>>(x,p.cols,q,ds,nullptr,nullptr);
                auto err=cudaPeekAtLastError();if(err!=cudaSuccess)return err;
            }
            projection_q8_1<T><<<grid,threads,0,stream>>>(w,x,q,ds,y,p.rows,blocks);
        }
    }else{
        auto* hi=reinterpret_cast<std::uint32_t*>(scratch+p.high_offset);
        auto* lo=p.route==Route::digit8_residual?reinterpret_cast<std::uint32_t*>(scratch+p.low_offset):nullptr;
        auto* scales=reinterpret_cast<float*>(scratch+p.scale_offset);
        unsigned tiles=(p.cols+127)/128;
        if(!reuse){
            if(p.route==Route::digit8_residual)prepare_digits<S::gw,true><<<tiles,128,0,stream>>>(x,p.cols,hi,lo,scales);
            else prepare_digits<S::gw,false><<<tiles,128,0,stream>>>(x,p.cols,hi,lo,scales);
            auto err=cudaPeekAtLastError();if(err!=cudaSuccess)return err;
        }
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
                   void* scratch,std::size_t scratch_bytes,cudaStream_t stream,bool reuse,const generic_memo::View* memo=nullptr,unsigned tensor=0,bool materialize=false) noexcept {
    if(reuse&&!prepared_layout(p.route)&&!(p.type==8&&(p.route==Route::q8_1_compat||p.route==Route::digit8||p.route==Route::digit8_residual)))return cudaErrorInvalidValue;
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
    const std::uint32_t* gate=nullptr;
    if(memo){
        if(reuse||expert||p.experts!=1||(p.route!=Route::q8_1_ordered&&!shared_policy(p.route))||
           !memo->eligible(p.cols,p.rows))return cudaErrorInvalidValue;
        auto err=generic_memo::lookup(*memo,tensor,2,x,p.cols,y,p.rows,stream);
        if(err!=cudaSuccess)return err;
        gate=memo->state;
    }
    cudaError_t result=cudaErrorInvalidValue;
    switch(p.type){
        case 2:result=launch<2>(p,w,x,y,s,stream,reuse,gate,materialize);break;
        case 3:result=launch<3>(p,w,x,y,s,stream,reuse,gate,materialize);break;
        case 6:result=launch<6>(p,w,x,y,s,stream,reuse,gate,materialize);break;
        case 7:result=launch<7>(p,w,x,y,s,stream,reuse,gate,materialize);break;
        case 8:result=launch<8>(p,w,x,y,s,stream,reuse,gate,materialize);break;
        case 12:result=launch<12>(p,w,x,y,s,stream,reuse,gate,materialize);break;
        case 13:result=launch<13>(p,w,x,y,s,stream,reuse,gate,materialize);break;
        case 14:result=launch<14>(p,w,x,y,s,stream,reuse,gate,materialize);break;
        default:return cudaErrorInvalidValue;
    }
    if(result==cudaSuccess&&memo)return generic_memo::save(*memo,tensor,2,x,p.cols,y,p.rows,stream);
    return result;
}
cudaError_t submit_qkv_group(const QkvProjection* projections,unsigned count,
        const float* input,void* scratch,std::size_t scratch_bytes,cudaStream_t stream) noexcept{
    if(!projections||count<2||count>3||!stream)return cudaErrorInvalidValue;
    const auto& first=projections[0].plan;
    if(!prepared_layout(first.route)||!routed_quant_supported(first.type)||
       !first.cols||first.experts!=1)return cudaErrorInvalidValue;
    const auto xn=std::size_t(first.cols)*4,sn=first.workspace_bytes;
    if(scratch_bytes<sn||!span_ok(input,xn,4)||!span_ok(scratch,sn,alignof(float2))||
        overlaps(input,xn,scratch,sn))return cudaErrorInvalidValue;
    QkvGroupDevice group{};group.count=count;
    unsigned total=0;
    for(unsigned i=0;i<count;++i){
        const auto& item=projections[i];const auto& p=item.plan;
        Plan canonical{};
        if(p.type!=first.type||p.route!=first.route||p.experts!=1||
            !prepared_compatible(first,p)||!prepare(canonical,p.type,p.rows,p.cols,1,p.route)||canonical!=p||
            !span_ok(item.weights,p.weight_bytes,p.route==Route::q8_1_paired?4:1)||
            !span_ok(item.output,std::size_t(p.rows)*4,4)||total>UINT32_MAX-p.rows)return cudaErrorInvalidValue;
        const auto yn=std::size_t(p.rows)*4;
        if(overlaps(item.output,yn,input,xn)||overlaps(item.output,yn,scratch,sn)||
            overlaps(item.weights,p.weight_bytes,scratch,sn))return cudaErrorInvalidValue;
        for(unsigned j=0;j<count;++j){
            const auto& other=projections[j];
            if(overlaps(item.output,yn,other.weights,other.plan.weight_bytes)||
                (i!=j&&overlaps(item.output,yn,other.output,std::size_t(other.plan.rows)*4)))return cudaErrorInvalidValue;
        }
        group.weights[i]=static_cast<const std::uint8_t*>(item.weights);
        group.outputs[i]=item.output;group.rows[i]=p.rows;total+=p.rows;
    }
    auto* bytes=static_cast<std::uint8_t*>(scratch);
    auto* q=reinterpret_cast<std::uint32_t*>(bytes+first.high_offset);
    auto* ds=reinterpret_cast<float2*>(bytes+first.scale_offset);
    const bool shared=shared_policy(first.route);
    auto* sums=shared?reinterpret_cast<std::int16_t*>(ds+first.cols/32):nullptr;
    if(shared)prepare_q8_1<true,true><<<(first.cols+127)/128,128,0,stream>>>(input,first.cols,q,ds,sums,nullptr);
    else prepare_q8_1<true><<<(first.cols+127)/128,128,0,stream>>>(input,first.cols,q,ds,nullptr,nullptr);
    auto rc=cudaPeekAtLastError();if(rc!=cudaSuccess)return rc;
    switch(first.type){
        case 6:projection_qkv_group<6,false,false><<<total,128,0,stream>>>(group,input,q,ds,first.cols/QSpec<6>::n,nullptr);break;
        case 8:projection_qkv_group<8,false,false><<<total,128,0,stream>>>(group,input,q,ds,first.cols/QSpec<8>::n,nullptr);break;
        case 14:projection_qkv_group<14,false,false><<<total,128,0,stream>>>(group,input,q,ds,first.cols/QSpec<14>::n,nullptr);break;
        case 12:
            if(first.route==Route::q8_1_paired)projection_qkv_group<12,true,true><<<total,128,0,stream>>>(group,input,q,ds,first.cols/QSpec<12>::n,sums);
            else if(shared)projection_qkv_group<12,true,false><<<total,128,0,stream>>>(group,input,q,ds,first.cols/QSpec<12>::n,sums);
            else projection_qkv_group<12,false,false><<<total,128,0,stream>>>(group,input,q,ds,first.cols/QSpec<12>::n,nullptr);
            break;
        case 13:
            if(first.route==Route::q8_1_paired)projection_qkv_group<13,true,true><<<total,128,0,stream>>>(group,input,q,ds,first.cols/QSpec<13>::n,sums);
            else if(shared)projection_qkv_group<13,true,false><<<total,128,0,stream>>>(group,input,q,ds,first.cols/QSpec<13>::n,sums);
            else projection_qkv_group<13,false,false><<<total,128,0,stream>>>(group,input,q,ds,first.cols/QSpec<13>::n,nullptr);
            break;
        default:return cudaErrorInvalidValue;
    }
    return cudaPeekAtLastError();
}
// Exact sparsity in integer activation-code space. Maintain a compact
// per-row/part dot dictionary. Reuse unchanged words even if their
// floating-point activation scale changed; apply a signed integer delta
// only to changed packed words. A wide delta is recomputed, not clipped.
using roots::rax2::sparse_delta::Q6Partial;
__global__ void q6_delta_mask(const std::uint32_t* q,const float2* ds,
    std::uint32_t* old_q,std::uint32_t* delta_q,unsigned char* modes,
    unsigned char* valid,unsigned char* mask,unsigned long long* counts,
    const std::uint32_t* memo_hit){
    if(memo_hit&&*memo_hit)return;
    const unsigned b=blockIdx.x,i=threadIdx.x,qi=b*64+i;
    const bool was_valid=valid[b]!=0;
    const auto value=q[qi];
    const auto delta=was_valid?roots::rax2::sparse_delta::difference(old_q[qi],value):
        roots::rax2::sparse_delta::Word{0,2};
    old_q[qi]=value;delta_q[qi]=delta.packed;modes[qi]=static_cast<unsigned char>(delta.mode);
    const bool bad=__syncthreads_or(i<8&&ds[b*8+i].x<0.0f);
    // A wide difference recomputes its entire two-word integer dot.
    // Account both words, not merely the one whose delta overflowed.
    const bool recompute=delta.mode==2||modes[qi^1u]==2;
    const unsigned unchanged=__syncthreads_count(delta.mode==0&&!recompute);
    const unsigned updates=__syncthreads_count(delta.mode==1&&!recompute);
    if(!i){
        mask[b]=bad?2:!was_valid?3:unchanged==64?0:1;valid[b]=!bad;
        atomicAdd(counts+(bad?2:unchanged==64?1:0),1ull);
        if(!bad){
            atomicAdd(counts+3,static_cast<unsigned long long>(updates));
            atomicAdd(counts+4,static_cast<unsigned long long>(unchanged));
            atomicAdd(counts+5,static_cast<unsigned long long>(64-unchanged-updates));
        }
    }
}
__device__ __forceinline__ int q6_word_dot(const std::uint8_t* p,unsigned g,unsigned j,unsigned a,int dot){
    dot=__dp4a(int(codes4<14>(p,g,j)),int(a),dot);
    return __dp4a(int(0xe0e0e0e0u),int(a),dot);
}
__global__ void projection_q6_delta(const std::uint8_t* w,const float* x,
    const std::uint32_t* q,const float2* ds,float* y,unsigned rows,unsigned blocks,
    const unsigned char* mask,const std::uint32_t* delta_q,const unsigned char* modes,
    Q6Partial* partial_cache,const std::uint32_t* memo_hit){
    if(memo_hit&&*memo_hit)return;
    const unsigned row=blockIdx.x,tid=threadIdx.x,lane=tid%32,part=tid%16;
    if(row>=rows)return;
    float v=0.0f;
    for(unsigned b=tid/16;b<blocks;b+=8){
        const auto index=(std::size_t(row)*blocks+b)*16+part;
        const auto* a=q+std::size_t(b)*64;
        const auto* d=ds+std::size_t(b)*8;
        const auto* dw=delta_q+std::size_t(b)*64;
        const auto* mode=modes+std::size_t(b)*64;
        const unsigned state=mask[b];
        const auto* p=w+(std::size_t(row)*blocks+b)*QSpec<14>::stride;
        if(state==2){
            v=ordered_accumulate<14>(v,p,part,a,d,x+std::size_t(b)*256,nullptr);
            continue;
        }
        Q6Partial saved{};
        if(state!=3)saved=partial_cache[index];
        else saved.scale=std::uint16_t(unsigned(p[208])|(unsigned(p[209])<<8));
        const unsigned g0=8*(part/8)+2*((part%8)/4)+(part%4)/2,j=2*(part%2);
        float scaled=0.0f;
        #pragma unroll
        for(unsigned i=0;i<2;++i){
            const unsigned g=g0+4*i,k0=4*g+j;
            int dot=saved.dots[i];
            if(state==3||mode[k0]==2||mode[k0+1]==2){
                dot=q6_word_dot(p,g,j,a[k0],0);
                dot=q6_word_dot(p,g,j+1,a[k0+1],dot);
                saved.dots[i]=static_cast<std::int16_t>(dot);
            }else if(state==1){
                if(mode[k0])dot=q6_word_dot(p,g,j,dw[k0],dot);
                if(mode[k0+1])dot=q6_word_dot(p,g,j+1,dw[k0+1],dot);
                saved.dots[i]=static_cast<std::int16_t>(dot);
            }
            if(state==3){
                int sc=int(p[192+g]);if(sc>=128)sc-=256;
                saved.scales[i]=static_cast<std::int8_t>(sc);
            }
            scaled=__fmaf_rn(d[g/2].x,float(int(saved.scales[i])*dot),scaled);
        }
        // Preserve the canonical outer block FMA and reduction schedule.
        if(state!=0)partial_cache[index]=saved;
        const float scale=__half2float(__ushort_as_half(saved.scale));
        v=__fmaf_rn(scale,scaled,v);
    }
    __shared__ float partials[96];
    if(tid>=32)partials[tid-32]=v;
    __syncthreads();
    if(tid>=32)return;
    v+=partials[lane];v+=partials[lane+32];v+=partials[lane+64];
    for(unsigned step=16;step;step>>=1)v+=__shfl_xor_sync(0xffffffffu,v,step);
    if(!lane)y[row]=v;
}
static std::size_t q6_delta_partial_offset(const Plan& p) noexcept{
    return (sizeof(SparseQ6Stats)+2*std::size_t(p.cols)+p.cols/4+2*(p.cols/256)+7)&~std::size_t(7);
}
std::size_t sparse_q6_cache_bytes(const Plan& p) noexcept{
    Plan canonical{};
    if(p.type!=14||p.experts!=1||p.route!=Route::q8_1_ordered||
        !prepare(canonical,p.type,p.rows,p.cols,1,p.route)||canonical!=p)return 0;
    const auto offset=q6_delta_partial_offset(p);
    const auto count=std::uint64_t(p.rows)*(p.cols/256)*16;
    if(count>(SIZE_MAX-offset)/sizeof(Q6Partial))return 0;
    return offset+std::size_t(count)*sizeof(Q6Partial);
}
cudaError_t submit_sparse_q6(const Plan& p,const void* weights,std::size_t weight_bytes,
    const float* x,std::size_t input_bytes,float* y,std::size_t output_bytes,
    void* scratch,std::size_t scratch_bytes,void* cache,std::size_t cache_bytes,
    cudaStream_t stream,generic_memo::View memo,unsigned tensor) noexcept{
    const auto cn=sparse_q6_cache_bytes(p),xn=std::size_t(p.cols)*4,yn=std::size_t(p.rows)*4,sn=p.workspace_bytes;
    if(!cn||cache_bytes<cn||weight_bytes<p.weight_bytes||input_bytes<xn||output_bytes<yn||scratch_bytes<sn||
        !span_ok(weights,p.weight_bytes,4)||!span_ok(x,xn,4)||!span_ok(y,yn,4)||
        !span_ok(scratch,sn,8)||!span_ok(cache,cn,8)||
        overlaps(y,yn,weights,p.weight_bytes)||overlaps(y,yn,x,xn)||
        overlaps(scratch,sn,weights,p.weight_bytes)||overlaps(scratch,sn,x,xn)||overlaps(scratch,sn,y,yn)||
        overlaps(cache,cn,weights,p.weight_bytes)||overlaps(cache,cn,x,xn)||overlaps(cache,cn,y,yn)||overlaps(cache,cn,scratch,sn))
        return cudaErrorInvalidValue;
    const std::uint32_t* gate=nullptr;
    if(tensor){
        if(!memo.eligible(p.cols,p.rows))return cudaErrorInvalidValue;
        auto err=generic_memo::lookup(memo,tensor,2,x,p.cols,y,p.rows,stream);
        if(err!=cudaSuccess)return err;gate=memo.state;
    }
    auto* scratch_base=static_cast<std::uint8_t*>(scratch);
    auto* q=reinterpret_cast<std::uint32_t*>(scratch_base+p.high_offset);
    auto* ds=reinterpret_cast<float2*>(scratch_base+p.scale_offset);
    auto* bytes=static_cast<std::uint8_t*>(cache);
    auto* previous=bytes+sizeof(SparseQ6Stats);
    auto* old_q=reinterpret_cast<std::uint32_t*>(previous);
    auto* delta_q=reinterpret_cast<std::uint32_t*>(previous+p.cols);
    auto* modes=previous+2*std::size_t(p.cols);
    auto* valid=modes+p.cols/4;auto* mask=valid+p.cols/256;
    auto* partial=reinterpret_cast<Q6Partial*>(bytes+q6_delta_partial_offset(p));
    prepare_q8_1<true><<<(p.cols+127)/128,128,0,stream>>>(x,p.cols,q,ds,nullptr,gate);
    auto err=cudaPeekAtLastError();if(err!=cudaSuccess)return err;
    q6_delta_mask<<<p.cols/256,64,0,stream>>>(q,ds,old_q,delta_q,modes,valid,mask,reinterpret_cast<unsigned long long*>(cache),gate);
    err=cudaPeekAtLastError();if(err!=cudaSuccess)return err;
    projection_q6_delta<<<p.rows,128,0,stream>>>(static_cast<const std::uint8_t*>(weights),x,q,ds,y,p.rows,p.cols/256,mask,delta_q,modes,partial,gate);
    err=cudaPeekAtLastError();
    if(err==cudaSuccess&&tensor)return generic_memo::save(memo,tensor,2,x,p.cols,y,p.rows,stream);
    return err;
}
ComputeCompileResult compile_compute_kernel(const RoutedPlan& p,bool indirect,
    bool dense,bool stock_glu_math,unsigned sm) noexcept {
#if defined(ROOTS_RAX_NATIVE_CACHE)
    try{
        const auto& m=p.matrix;
        RoutedPlan canonical{};
        if(!sm||!prepare_routed(canonical,m.type,m.rows,m.cols,m.experts,p.slots,p.input_vectors,m.route)||
           canonical!=p||(dense&&(indirect||m.experts!=1||p.slots!=1||p.input_vectors!=1))||
           (stock_glu_math&&(!dense||(m.type!=8&&m.type!=14)||m.route!=Route::q8_1_ordered)))
            return ComputeCompileResult::failed;
        // Same shape identity and generated device source as live dispatch.
        // Explicit compilation needs no stream, context, weights or activations.
        const native_cache::Shape shape{m.type,m.rows,m.cols,m.experts,p.slots,p.input_vectors,
            unsigned(m.route),sm,indirect,dense,m.expert_bytes,m.workspace_bytes,stock_glu_math};
        const auto root=native_cache::directory();
        if(root.empty())return ComputeCompileResult::failed;
        const auto name=native_cache::key(shape);
        const auto path=root/(name+".rax");
        if(!native_cache::load(path,name).empty())return ComputeCompileResult::disk_hit;
        auto image=native_cache::compile(shape);
        if(image.empty())return ComputeCompileResult::failed;
        if(native_cache::save(path,name,image))return ComputeCompileResult::compiled;
        // Another compiler process may have published this key concurrently.
        if(!native_cache::load(path,name).empty())return ComputeCompileResult::disk_hit;
        return ComputeCompileResult::failed;
    }catch(...){return ComputeCompileResult::failed;}
#else
    (void)p;(void)indirect;(void)dense;(void)stock_glu_math;(void)sm;
    return ComputeCompileResult::unavailable;
#endif
}
void native_compute_report() noexcept {
#if defined(ROOTS_RAX_NATIVE_CACHE)
    native_cache::report();
#endif
}
const char* native_cache_take_executable() noexcept {
#if defined(ROOTS_RAX_NATIVE_CACHE)
    const auto* result=native_cache::last_executable;
    native_cache::last_executable=nullptr;
    return result;
#else
    return nullptr;
#endif
}
std::uint64_t native_cache_revision() noexcept {
#if defined(ROOTS_RAX_NATIVE_CACHE)
    if(native_cache::enabled())return native_cache::revision().load(std::memory_order_acquire);
#endif
    return 0;
}
bool native_cache_needs_direct() noexcept {
#if defined(ROOTS_RAX_NATIVE_CACHE)
    return native_cache::needs_direct();
#else
    return false;
#endif
}
cudaError_t submit(const Plan& p,unsigned expert,const void* weights,std::size_t weight_bytes,
                   const float* x,std::size_t input_bytes,float* y,std::size_t output_bytes,
                   void* scratch,std::size_t scratch_bytes,cudaStream_t stream) noexcept {
    return submit_impl(p,expert,weights,weight_bytes,x,input_bytes,y,output_bytes,scratch,scratch_bytes,stream,false);
}
// The reference activation is separate from the group executable.
static __global__ void glu_reference(const float* a,const float* b,float* y,unsigned rows,unsigned activation){
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<rows){
        const float x=a[i];
        const float v=activation==1?x/(1.0f+expf(-x)):
            0.5f*x*(1.0f+tanhf(0.79788456080286535587989211986876f*x*(1.0f+0.044715f*x*x)));
        y[i]=b[i]*v;
    }
}
bool try_submit_glu_pair(const Plan& p,const void* gate,const void* up,const float* x,float* y,
        void* workspace,std::size_t bytes,unsigned activation,cudaStream_t stream,bool stock_math) noexcept{
#if defined(ROOTS_RAX_NATIVE_CACHE)
    Plan canonical{};
    if((p.type!=8&&p.type!=14)||p.experts!=1||p.route!=Route::q8_1_ordered||
       activation<1||activation>2||!prepare(canonical,p.type,p.rows,p.cols,1,p.route)||canonical!=p||
       bytes<p.workspace_bytes||!span_ok(gate,p.weight_bytes,4)||!span_ok(up,p.weight_bytes,4)||
       !span_ok(x,std::size_t(p.cols)*4,4)||!span_ok(y,std::size_t(p.rows)*4,4)||
       !span_ok(workspace,p.workspace_bytes,8))return false;
    const std::size_t xn=std::size_t(p.cols)*4,yn=std::size_t(p.rows)*4,sn=p.workspace_bytes;
    if(overlaps(y,yn,gate,p.weight_bytes)||overlaps(y,yn,up,p.weight_bytes)||overlaps(y,yn,x,xn)||
       overlaps(workspace,sn,gate,p.weight_bytes)||overlaps(workspace,sn,up,p.weight_bytes)||
       overlaps(workspace,sn,x,xn)||overlaps(workspace,sn,y,yn))return false;
    const auto native=native_cache::dense_plan(p);
    auto* split=native_cache::find(native,false,stream,true);
    if(!split||!split->qualified)return false;
    auto* e=stock_math?native_cache::find(native,false,stream,true,true):split;
    if(!e||!e->glu_function||(stock_math&&!e->glu_reference_function)||e->glu_failed[activation-1])return false;
    auto& exact=e->glu_exact[activation-1];
    cudaStreamCaptureStatus capture{};
    if(exact<2&&(cudaStreamIsCapturing(stream,&capture)!=cudaSuccess||capture!=cudaStreamCaptureStatusNone))return false;
    auto* scratch=static_cast<std::uint8_t*>(workspace);
    auto* q=reinterpret_cast<std::uint32_t*>(scratch+p.high_offset);
    auto* ds=reinterpret_cast<float2*>(scratch+p.scale_offset);
    prepare_q8_1<true><<<(p.cols+127)/128,128,0,stream>>>(x,p.cols,q,ds,nullptr,nullptr);
    if(cudaPeekAtLastError()!=cudaSuccess)return false;
    auto launch_group=[&](float* dest){
        const auto* gw=static_cast<const std::uint8_t*>(gate);
        const auto* uw=static_cast<const std::uint8_t*>(up);
        const auto* sc=static_cast<const std::uint8_t*>(scratch);
        void* args[]={&gw,&uw,&x,&dest,&sc,&activation};
        return cuLaunchKernel(e->glu_function,p.rows,1,1,128,1,1,0,
            reinterpret_cast<CUstream>(stream),args,nullptr)==CUDA_SUCCESS;
    };
    if(exact<2){
        // Two independent samples; compare every float bit with separate
        // ordered native projections plus the original activation formula.
        void* tmp=nullptr;
        if(cudaMallocAsync(&tmp,4*yn+sizeof(unsigned),stream)!=cudaSuccess){(void)cudaGetLastError();return false;}
        auto* a=static_cast<float*>(tmp);auto* b=a+p.rows;auto* ref=b+p.rows;auto* got=ref+p.rows;
        auto* bad=reinterpret_cast<unsigned*>(got+p.rows);
        bool ok=cudaMemsetAsync(bad,0,4,stream)==cudaSuccess;
        auto single=[&](const void* w,float* out){
            return native_cache::launch(*split,native,static_cast<const std::uint8_t*>(w),nullptr,x,nullptr,out,nullptr,scratch,nullptr,stream,false)==CUDA_SUCCESS;
        };
        ok=ok&&single(gate,a)&&single(up,b);
        if(ok){
            if(stock_math){
                void* args[]={&a,&b,&ref,&activation};
                ok=cuLaunchKernel(e->glu_reference_function,(p.rows+255)/256,1,1,256,1,1,0,
                    reinterpret_cast<CUstream>(stream),args,nullptr)==CUDA_SUCCESS;
            }else{
                glu_reference<<<(p.rows+255)/256,256,0,stream>>>(a,b,ref,p.rows,activation);
                ok=cudaPeekAtLastError()==cudaSuccess;
            }
        }
        ok=ok&&launch_group(got);
        unsigned diff=1;
        if(ok){native_cache::compare<<<(p.rows+255)/256,256,0,stream>>>(ref,got,nullptr,nullptr,p.rows,0,nullptr,bad);
            ok=cudaPeekAtLastError()==cudaSuccess&&cudaMemcpyAsync(&diff,bad,4,cudaMemcpyDeviceToHost,stream)==cudaSuccess;}
        const bool retired=cudaStreamSynchronize(stream)==cudaSuccess;
        (void)cudaFreeAsync(tmp,stream);
        if(!ok||!retired||diff){
            e->glu_failed[activation-1]=1;
            std::fprintf(stderr,"rax_native_group_qualification=failed rows=%u cols=%u type=%u activation=%u math=%s\n",
                p.rows,p.cols,p.type,activation,stock_math?"stock_glu":"precise");return false;
        }
        ++exact;
        if(exact==2){
            native_cache::revision().fetch_add(1,std::memory_order_release);
            std::fprintf(stderr,"rax_native_group_qualification=exact rows=%u cols=%u type=%u activation=%u math=%s\n",p.rows,p.cols,p.type,activation,stock_math?"stock_glu":"precise");
        }
        // Preserve stock on the qualifying invocation.
        return false;
    }
    if(!launch_group(y))return false;
    if(++e->glu_launches==1||e->glu_launches%1024==0)
        std::fprintf(stderr,"rax_native_group_dispatch=yes rows=%u cols=%u type=%u activation=%u launches=%llu math=%s\n",p.rows,p.cols,p.type,activation,static_cast<unsigned long long>(e->glu_launches),stock_math?"stock_glu":"precise");
    return true;
#else
    (void)p;(void)gate;(void)up;(void)x;(void)y;(void)workspace;(void)bytes;(void)activation;(void)stream;(void)stock_math;
    return false;
#endif
}
cudaError_t submit_materialized(const Plan& p,unsigned expert,const void* weights,std::size_t weight_bytes,
                   const float* x,std::size_t input_bytes,float* y,std::size_t output_bytes,
                   void* scratch,std::size_t scratch_bytes,cudaStream_t stream) noexcept {
    if(!p.workspace_bytes)return cudaErrorInvalidValue;
    return submit_impl(p,expert,weights,weight_bytes,x,input_bytes,y,output_bytes,scratch,scratch_bytes,stream,false,nullptr,0,true);
}
cudaError_t submit_memo(const Plan& p,const void* weights,std::size_t weight_bytes,
                   const float* x,std::size_t input_bytes,float* y,std::size_t output_bytes,
                   void* scratch,std::size_t scratch_bytes,cudaStream_t stream,
                   generic_memo::View view,unsigned tensor) noexcept {
    return submit_impl(p,0,weights,weight_bytes,x,input_bytes,y,output_bytes,scratch,scratch_bytes,stream,false,&view,tensor);
}
cudaError_t submit_prepared(const Plan& p,unsigned expert,const void* weights,std::size_t weight_bytes,
                   const float* x,std::size_t input_bytes,float* y,std::size_t output_bytes,
                   void* scratch,std::size_t scratch_bytes,cudaStream_t stream) noexcept {
    return submit_impl(p,expert,weights,weight_bytes,x,input_bytes,y,output_bytes,scratch,scratch_bytes,stream,true);
}
std::size_t routed_partial_memo_bytes(const RoutedPlan& p) noexcept{
    RoutedPlan canonical;
    if((p.matrix.type!=12&&p.matrix.type!=13)||p.matrix.route!=Route::q8_1_shared||p.input_vectors!=1||
       !prepare_routed(canonical,p.matrix.type,p.matrix.rows,p.matrix.cols,p.matrix.experts,p.slots,p.input_vectors,p.matrix.route)||
       canonical!=p)return 0;
    return roots::rax2::hierarchical::layout(p.matrix.rows,p.matrix.cols,p.slots).bytes;
}
template<bool INDIRECT> static cudaError_t submit_routed_impl(const RoutedPlan& p,
        const void* weights_or_table,std::size_t supplied_bytes,
        const float* x,std::size_t input_bytes,
        const std::int32_t* ids,std::size_t id_bytes,
        float* y,std::size_t output_bytes,
        std::uint32_t* status,std::size_t status_bytes,
        void* scratch,std::size_t scratch_bytes,cudaStream_t stream,const std::uint32_t* memo_hit=nullptr,
        RoutedPreparation* preparation=nullptr,RoutedPartialMemo partial={}) noexcept {
    if(preparation&&(p.input_vectors!=1||(memo_hit&&!prepared_layout(p.matrix.route))))return cudaErrorInvalidValue;
    if(partial.data&&(!INDIRECT||preparation))return cudaErrorInvalidValue;
    RoutedPlan canonical;const auto& m=p.matrix;
    if(!prepare_routed(canonical,m.type,m.rows,m.cols,m.experts,p.slots,p.input_vectors,m.route)||
       !(canonical==p)||input_bytes<p.input_bytes||
       id_bytes<p.id_bytes||output_bytes<p.output_bytes||status_bytes<p.status_bytes||
       scratch_bytes<p.workspace_bytes)return cudaErrorInvalidValue;
    const std::size_t source_bytes=INDIRECT?std::size_t(m.experts)*sizeof(ExpertRegion):m.weight_bytes;
    if(supplied_bytes<source_bytes)return cudaErrorInvalidValue;
    struct Span{const void* data;std::size_t size,alignment;};
    const Span a[]={{weights_or_table,source_bytes,INDIRECT?alignof(ExpertRegion):(m.route==Route::q8_1_paired?alignof(unsigned):1)},
        {x,p.input_bytes,alignof(float)},{ids,p.id_bytes,alignof(std::int32_t)},
        {y,p.output_bytes,alignof(float)},{status,p.status_bytes,alignof(std::uint32_t)},
        {scratch,p.workspace_bytes,alignof(float2)}};
    for(unsigned i=0;i<6;++i){
        if(!span_ok(a[i].data,a[i].size,a[i].alignment))return cudaErrorInvalidValue;
        // First three buffers read-only. Disallow all overlaps involving
        // any writable span; lengths are canonical, not caller padding.
        for(unsigned j=0;j<i;++j)if(i>=3&&overlaps(a[i].data,a[i].size,a[j].data,a[j].size))
            return cudaErrorInvalidValue;
    }
    if(memo_hit){
        if(!span_ok(memo_hit,4,4))return cudaErrorInvalidValue;
        for(const auto& b:a)if(overlaps(memo_hit,4,b.data,b.size))return cudaErrorInvalidValue;
    }
    const auto* w=INDIRECT?nullptr:static_cast<const std::uint8_t*>(weights_or_table);
    const auto* table=INDIRECT?static_cast<const ExpertRegion*>(weights_or_table):nullptr;
    auto* s=static_cast<std::uint8_t*>(scratch);
    if(partial.data){
        const auto bytes=routed_partial_memo_bytes(p);
        if(!bytes||partial.bytes<bytes||!span_ok(partial.data,bytes,8))return cudaErrorInvalidValue;
        for(const auto& span:a)if(overlaps(partial.data,bytes,span.data,span.size))return cudaErrorInvalidValue;
        if(memo_hit&&overlaps(partial.data,bytes,memo_hit,4))return cudaErrorInvalidValue;
        if(m.type==12)return launch_routed_partial<12>(p,table,x,ids,y,status,s,partial,stream,memo_hit);
        if(m.type==13)return launch_routed_partial<13>(p,table,x,ids,y,status,s,partial,stream,memo_hit);
        return cudaErrorInvalidValue;
    }
    if(m.type==6)return launch_routed<6,INDIRECT>(p,w,table,x,ids,y,status,s,stream,memo_hit,preparation);
    if(m.type==8)return launch_routed<8,INDIRECT>(p,w,table,x,ids,y,status,s,stream,memo_hit,preparation);
    if(m.type==14)return launch_routed<14,INDIRECT>(p,w,table,x,ids,y,status,s,stream,memo_hit,preparation);
    if(m.type==12)return launch_routed<12,INDIRECT>(p,w,table,x,ids,y,status,s,stream,memo_hit,preparation);
    if(m.type==13)return launch_routed<13,INDIRECT>(p,w,table,x,ids,y,status,s,stream,memo_hit,preparation);
    return cudaErrorInvalidValue;
}
cudaError_t submit_routed(const RoutedPlan& p,
        const void* weights,std::size_t weight_bytes,
        const float* x,std::size_t input_bytes,const std::int32_t* ids,std::size_t id_bytes,
        float* y,std::size_t output_bytes,std::uint32_t* status,std::size_t status_bytes,
        void* scratch,std::size_t scratch_bytes,cudaStream_t stream) noexcept {
    return submit_routed_impl<false>(p,weights,weight_bytes,x,input_bytes,ids,id_bytes,
        y,output_bytes,status,status_bytes,scratch,scratch_bytes,stream);
}
cudaError_t submit_routed_indirect(const RoutedPlan& p,
        const ExpertRegion* table,std::size_t table_bytes,
        const float* x,std::size_t input_bytes,const std::int32_t* ids,std::size_t id_bytes,
        float* y,std::size_t output_bytes,std::uint32_t* status,std::size_t status_bytes,
        void* scratch,std::size_t scratch_bytes,cudaStream_t stream,RoutedPreparation* preparation) noexcept {
    return submit_routed_impl<true>(p,table,table_bytes,x,input_bytes,ids,id_bytes,
        y,output_bytes,status,status_bytes,scratch,scratch_bytes,stream,nullptr,preparation);
}
cudaError_t submit_routed_indirect_partial(const RoutedPlan& p,
        const ExpertRegion* table,std::size_t table_bytes,const float* x,std::size_t input_bytes,
        const std::int32_t* ids,std::size_t id_bytes,float* y,std::size_t output_bytes,
        std::uint32_t* status,std::size_t status_bytes,void* scratch,std::size_t scratch_bytes,
        RoutedPartialMemo cache,cudaStream_t stream) noexcept{
    if(!cache.data)return cudaErrorInvalidValue;
    return submit_routed_impl<true>(p,table,table_bytes,x,input_bytes,ids,id_bytes,
        y,output_bytes,status,status_bytes,scratch,scratch_bytes,stream,nullptr,nullptr,cache);
}
namespace {
__device__ bool ready_region(ExpertRegion r,std::size_t bytes){
    return r.address&&!(r.address%4)&&r.length&&!(r.length%4)&&r.length<=bytes&&
        r.length<=~std::uint64_t(0)-r.address;
}
__global__ void expand_one_ready(ExpertRegion r,std::uint32_t* out,unsigned words,std::uint32_t* error){
    const auto* src=reinterpret_cast<const std::uint32_t*>(static_cast<std::uintptr_t>(r.address));
    for(unsigned j=blockIdx.x*blockDim.x+threadIdx.x;j<words;j+=blockDim.x*gridDim.x){
        std::uint32_t v=0;
        if(!rcp_ready::read_word(src,r.length/4,words,j,v))atomicOr(error,1u);
        out[j]=v;
    }
}
__global__ void expand_selected_ready(const ExpertRegion* table,ExpertRegion* materialized,
        const std::int32_t* ids,std::uint32_t* staged,unsigned words,unsigned experts,std::uint32_t* error,const std::uint32_t* memo_hit){
    if(memo_hit&&*memo_hit)return;
    const unsigned slot=blockIdx.y;
    const int id=ids[slot];
    if(id<0||unsigned(id)>=experts)return; // stock routed kernel audits invalid IDs
    for(unsigned s=0;s<slot;++s)if(ids[s]==id)return; // one writer per original ID
    const auto r=table[id];const auto bytes=std::uint64_t(words)*4;
    const bool valid=ready_region(r,bytes);
    auto* out=staged+std::size_t(slot)*words;
    if(!blockIdx.x&&!threadIdx.x){
        if(!valid){materialized[id]={};atomicOr(error,1u);}
        else if(r.length==bytes)materialized[id]=r;
        else materialized[id]={std::uint64_t(reinterpret_cast<std::uintptr_t>(out)),bytes};
    }
    if(!valid||r.length==bytes)return;
    const auto* src=reinterpret_cast<const std::uint32_t*>(static_cast<std::uintptr_t>(r.address));
    for(unsigned j=blockIdx.x*blockDim.x+threadIdx.x;j<words;j+=blockDim.x*gridDim.x){
        std::uint32_t v=0;
        if(!rcp_ready::read_word(src,r.length/4,words,j,v))atomicOr(error,1u);
        out[j]=v;
    }
}
}
cudaError_t expand_ready_rcp1(ExpertRegion source,void* output,std::size_t logical_bytes,
        std::uint32_t* error,cudaStream_t stream) noexcept{
    if(!source.address||source.address%4||!source.length||source.length%4||
       !logical_bytes||logical_bytes%4||logical_bytes/4>0xffffffffu||source.length>logical_bytes||
       source.length>UINT64_MAX-source.address||!span_ok(output,logical_bytes,4)||!span_ok(error,4,4)||
       overlaps(output,logical_bytes,reinterpret_cast<const void*>(std::uintptr_t(source.address)),std::size_t(source.length))||
       overlaps(output,logical_bytes,error,4))return cudaErrorInvalidValue;
    expand_one_ready<<<128,256,0,stream>>>(source,static_cast<std::uint32_t*>(output),unsigned(logical_bytes/4),error);
    return cudaPeekAtLastError();
}
cudaError_t submit_routed_indirect_compact(const RoutedPlan& p,const ExpertRegion* table,std::size_t table_bytes,
        const float* x,std::size_t input_bytes,const std::int32_t* ids,std::size_t id_bytes,
        float* y,std::size_t output_bytes,std::uint32_t* status,std::size_t status_bytes,
        void* scratch,std::size_t scratch_bytes,ExpertRegion* materialized,std::size_t materialized_table_bytes,
        void* staged,std::size_t staged_bytes,std::uint32_t* error,cudaStream_t stream,RoutedPreparation* preparation) noexcept{
    RoutedPlan canonical;const auto& m=p.matrix;
    if(!prepare_routed(canonical,m.type,m.rows,m.cols,m.experts,p.slots,p.input_vectors,m.route)||!(p==canonical)||
       p.slots>max_routed_slots||m.expert_bytes%4||m.expert_bytes/4>0xffffffffu||
       m.expert_bytes>SIZE_MAX/p.slots||table_bytes<std::size_t(m.experts)*sizeof(ExpertRegion)||
       materialized_table_bytes<std::size_t(m.experts)*sizeof(ExpertRegion)||staged_bytes<m.expert_bytes*p.slots||
       input_bytes<p.input_bytes||id_bytes<p.id_bytes||output_bytes<p.output_bytes||
       status_bytes<p.status_bytes||scratch_bytes<p.workspace_bytes)return cudaErrorInvalidValue;
    struct Span{const void* ptr;std::size_t bytes,align;};
    const Span spans[]={{table,std::size_t(m.experts)*sizeof(ExpertRegion),8},{x,p.input_bytes,4},{ids,p.id_bytes,4},
        {y,p.output_bytes,4},{status,p.status_bytes,4},{scratch,p.workspace_bytes,8},
        {materialized,std::size_t(m.experts)*sizeof(ExpertRegion),8},{staged,m.expert_bytes*p.slots,4},{error,4,4}};
    for(unsigned i=0;i<9;++i){
        if(!span_ok(spans[i].ptr,spans[i].bytes,spans[i].align))return cudaErrorInvalidValue;
        for(unsigned j=0;j<i;++j)if(i>=3&&overlaps(spans[i].ptr,spans[i].bytes,spans[j].ptr,spans[j].bytes))
            return cudaErrorInvalidValue;
    }
    auto err=cudaMemsetAsync(error,0,4,stream);if(err!=cudaSuccess)return err;
    expand_selected_ready<<<dim3(32,p.slots),256,0,stream>>>(table,materialized,ids,static_cast<std::uint32_t*>(staged),
        unsigned(m.expert_bytes/4),m.experts,error,nullptr);
    err=cudaPeekAtLastError();if(err!=cudaSuccess)return err;
    return submit_routed_indirect(p,materialized,materialized_table_bytes,x,input_bytes,ids,id_bytes,y,output_bytes,
        status,status_bytes,scratch,scratch_bytes,stream,preparation);
}
namespace {
__global__ void operation_memo_lookup(const std::uint32_t* x,const std::uint32_t* ids,
        std::uint32_t* y,unsigned nx,unsigned ni,unsigned ny,
        std::uint32_t* records,unsigned count,std::size_t stride,std::uint32_t* state,std::uint32_t* scores,std::uint32_t retain,
        const std::uint32_t* fingerprints){
    __shared__ std::uint32_t hashes[8],index,first,width,candidates,mismatch,empty,fp;
    const unsigned tid=threadIdx.x,n=nx+ni;
    std::uint32_t h=0;
    for(unsigned i=tid;i<n;i+=256)h^=operation_memo::mix(operation_memo::key_word(x,nx,ids,i),i);
    // XOR is associative and bit-exact: reduce in warps instead of
    // synchronizing the entire CTA at each of eight reduction steps.
    for(unsigned step=16;step;step>>=1)h^=__shfl_xor_sync(0xffffffffu,h,step);
    if((tid&31u)==0)hashes[tid/32]=h;
    __syncthreads();
    if(!tid){
        for(unsigned j=1;j<8;++j)hashes[0]^=hashes[j];
        const auto b=operation_memo::bucket(hashes[0],count);
        first=b.first;width=operation_memo::probe_width(b,count,retain);candidates=0;mismatch=0;empty=count;
        fp=operation_memo::fingerprint(x,nx,ids,ni);
        for(unsigned way=0;way<width;++way){
            const auto at=operation_memo::probe_slot({first,width},way,count);
            const auto header=fingerprints?fingerprints[at]:records[std::size_t(at)*stride];
            if(!header&&empty==count)empty=at;
            if(header==fp)candidates|=1u<<way;
        }
    }
    __syncthreads();
    // Fingerprints are only filters. Verify every exact key word for
    // every candidate. Neither hash nor fingerprint collisions can hit.
    for(unsigned way=0;way<width;++way)if(candidates&(1u<<way)){
        const auto* rec=records+std::size_t(operation_memo::probe_slot({first,width},way,count))*stride;
        if(!tid&&rec[0]!=fp)atomicOr(&mismatch,1u<<way);
        for(unsigned i=tid;i<n;i+=256)
            if(!operation_memo::equal_word(rec,x,nx,ids,i)){
                atomicOr(&mismatch,1u<<way);break;
            }
    }
    __syncthreads();
    if(!tid){
        const auto hits=candidates&~mismatch;
        if(hits){
            index=operation_memo::probe_slot({first,width},unsigned(__ffs(int(hits))-1),count);
            if(retain)operation_memo::priority_reward(scores,index,operation_memo::key_priority(fp));
            else operation_memo::reward(scores,index);
        }else if(retain==operation_memo::lookup_only_admission)
            index=count;
        else if(retain==operation_memo::prefill_admission)
            index=operation_memo::adaptive_slot({first,width},width,count,empty,scores,operation_memo::key_priority(fp),true);
        else if(retain==operation_memo::scan_resistant_admission)
            index=operation_memo::sampled_decode_slot({first,width},width,count,empty,scores,operation_memo::key_priority(fp),hashes[0]);
        else if(retain==operation_memo::adaptive_admission)
            index=operation_memo::adaptive_slot({first,width},width,count,empty,scores,operation_memo::key_priority(fp));
        else if(retain==operation_memo::preserve_admission)
            index=operation_memo::miss_admission(retain,empty,count);
        else if(empty<count)index=empty;
        else if(retain&&scores)index=operation_memo::admission_slot(hashes[0],{first,width},scores,operation_memo::key_priority(fp),count);
        else index=operation_memo::retained_victim(hashes[0],{first,width},scores);
        state[0]=hits!=0;state[1]=index;
    }
    __syncthreads();
    if(candidates&~mismatch){
        const auto* rec=records+std::size_t(index)*stride;
        for(unsigned i=tid;i<ny;i+=256)y[i]=rec[1+n+i];
    }
}
__global__ void operation_memo_store(const std::uint32_t* x,const std::uint32_t* ids,
        const std::uint32_t* y,unsigned nx,unsigned ni,unsigned ny,const std::uint32_t* status,
        const std::uint32_t* error,std::uint32_t* records,unsigned count,std::size_t stride,const std::uint32_t* state,std::uint32_t* scores,std::uint32_t retain,
        std::uint32_t* fingerprints){
    if(state[0]||*error||state[1]>=count)return;
    __shared__ unsigned bad;
    const unsigned tid=threadIdx.x,n=nx+ni;
    if(!tid)bad=0;__syncthreads();
    for(unsigned i=tid;i<ni;i+=256)if(status[i])atomicOr(&bad,1u);
    __syncthreads();if(bad)return;
    auto* rec=records+std::size_t(state[1])*stride;
    // A second, physical-record guard: preserve mode may publish only
    // into an empty slot. Lookup and store share the exclusive stream.
    if(retain==operation_memo::preserve_admission&&rec[0])return;
    if(!tid){rec[0]=0;if(fingerprints)fingerprints[state[1]]=0;}
    __syncthreads();
    for(unsigned i=tid;i<n;i+=256)rec[1+i]=operation_memo::key_word(x,nx,ids,i);
    for(unsigned i=tid;i<ny;i+=256)rec[1+n+i]=y[i];
    // Canonicalize physical padding for deterministic disk checksums.
    for(std::size_t i=std::size_t(1)+n+ny+tid;i<stride;i+=256)rec[i]=0;
    // Records can be mapped pinned RAM. Publish validity only after
    // every thread's system-visible writes; the stream is exclusive.
    __threadfence_system();__syncthreads();
    if(!tid){
        const auto fp=operation_memo::fingerprint(x,nx,ids,ni);
        rec[0]=fp;__threadfence_system();
        if(scores)scores[state[1]]=retain?operation_memo::admitted_priority(operation_memo::key_priority(fp)):0;
        if(fingerprints)fingerprints[state[1]]=fp;
    }
}
}
cudaError_t submit_routed_indirect_memo(const RoutedPlan& p,const ExpertRegion* table,std::size_t table_bytes,
        const float* x,std::size_t input_bytes,const std::int32_t* ids,std::size_t id_bytes,
        float* y,std::size_t output_bytes,std::uint32_t* status,std::size_t status_bytes,
        void* scratch,std::size_t scratch_bytes,OperationMemoView memo,std::uint32_t* state,
        ExpertRegion* materialized,std::size_t materialized_table_bytes,
        void* staged,std::size_t staged_bytes,std::uint32_t* error,cudaStream_t stream,RoutedPartialMemo partial,
        RoutedPreparation* preparation) noexcept{
    RoutedPlan canonical;const auto& m=p.matrix;
    if(!prepare_routed(canonical,m.type,m.rows,m.cols,m.experts,p.slots,p.input_vectors,m.route)||!(p==canonical)||
       !memo.slots||p.input_bytes%4||p.id_bytes%4||p.output_bytes%4||
       input_bytes<p.input_bytes||id_bytes<p.id_bytes||output_bytes<p.output_bytes||
       status_bytes<p.status_bytes||scratch_bytes<p.workspace_bytes||
       table_bytes<std::size_t(m.experts)*sizeof(ExpertRegion))return cudaErrorInvalidValue;
    const auto canonical_stride=operation_memo::record_words(p.input_bytes/4,p.id_bytes/4,p.output_bytes/4);
    const auto stride=memo.stride_words?memo.stride_words:canonical_stride;
    if(!canonical_stride||stride<canonical_stride||stride>SIZE_MAX/4/memo.slots||
        memo.bytes<stride*4*memo.slots)return cudaErrorInvalidValue;
    const bool compact=materialized!=nullptr;
    if(preparation&&(compact||partial.data||p.input_vectors!=1||!prepared_layout(m.route)))
        return cudaErrorInvalidValue;
    if(compact){
        if(m.expert_bytes%4||m.expert_bytes/4>0xffffffffu||m.expert_bytes>SIZE_MAX/p.slots||
            materialized_table_bytes<std::size_t(m.experts)*sizeof(ExpertRegion)||staged_bytes<m.expert_bytes*p.slots)
            return cudaErrorInvalidValue;
    }else if(staged||materialized_table_bytes||staged_bytes)return cudaErrorInvalidValue;
    struct Span{const void* ptr;std::size_t bytes,align;};
    const Span spans[]={{table,std::size_t(m.experts)*sizeof(ExpertRegion),8},{x,p.input_bytes,4},{ids,p.id_bytes,4},
        {y,p.output_bytes,4},{status,p.status_bytes,4},{scratch,p.workspace_bytes,8},
        {memo.records,stride*4*memo.slots,4},{state,8,4},{error,4,4},
        {materialized,compact?std::size_t(m.experts)*sizeof(ExpertRegion):0,8},
        {staged,compact?m.expert_bytes*p.slots:0,4},
        {memo.reuse_scores,memo.reuse_scores?std::size_t(memo.slots)*4:0,4},
        {memo.fingerprints,memo.fingerprints?std::size_t(memo.slots)*4:0,4}};
    for(unsigned i=0;i<sizeof(spans)/sizeof(spans[0]);++i){
        if(!span_ok(spans[i].ptr,spans[i].bytes,spans[i].align))return cudaErrorInvalidValue;
        for(unsigned j=0;j<i;++j)if(i>=3&&overlaps(spans[i].ptr,spans[i].bytes,spans[j].ptr,spans[j].bytes))
            return cudaErrorInvalidValue;
    }
    if(partial.data){
        const auto bytes=routed_partial_memo_bytes(p);
        if(compact||!bytes||partial.bytes<bytes||!span_ok(partial.data,bytes,8))return cudaErrorInvalidValue;
        for(const auto& span:spans)if(overlaps(partial.data,bytes,span.ptr,span.bytes))return cudaErrorInvalidValue;
    }
    auto err=cudaMemsetAsync(error,0,4,stream);if(err!=cudaSuccess)return err;
    const auto* xx=reinterpret_cast<const std::uint32_t*>(x);
    const auto* ii=reinterpret_cast<const std::uint32_t*>(ids);
    auto* yy=reinterpret_cast<std::uint32_t*>(y);
    const unsigned nx=unsigned(p.input_bytes/4),ni=unsigned(p.id_bytes/4),ny=unsigned(p.output_bytes/4);
    operation_memo_lookup<<<1,256,0,stream>>>(xx,ii,yy,nx,ni,ny,memo.records,memo.slots,stride,state,memo.reuse_scores,memo.admission_priority,memo.fingerprints);
    err=cudaPeekAtLastError();if(err!=cudaSuccess)return err;
    if(compact){
        expand_selected_ready<<<dim3(32,p.slots),256,0,stream>>>(table,materialized,ids,static_cast<std::uint32_t*>(staged),
            unsigned(m.expert_bytes/4),m.experts,error,state);
        err=cudaPeekAtLastError();if(err!=cudaSuccess)return err;
    }
    err=submit_routed_impl<true>(p,compact?materialized:table,compact?materialized_table_bytes:table_bytes,
        x,input_bytes,ids,id_bytes,y,output_bytes,status,status_bytes,scratch,scratch_bytes,stream,state,preparation,partial);
    if(err!=cudaSuccess)return err;
    // On a low-yield sampled continuation still perform every exact
    // lookup, but avoid a store launch whose only outcome is rejection.
    if(memo.admission_priority!=operation_memo::lookup_only_admission)
        operation_memo_store<<<1,256,0,stream>>>(xx,ii,yy,nx,ni,ny,status,error,memo.records,memo.slots,stride,state,memo.reuse_scores,memo.admission_priority,memo.fingerprints);
    return cudaPeekAtLastError();
}
} // namespace roots::rax2::runtime
