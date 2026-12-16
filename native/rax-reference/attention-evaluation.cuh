#pragma once
// Native RAX Attention Evaluation: borrowed device operands and scratch.
// The caller owns residency, stream ordering, and capture lifetime.
#include "attention-evaluation.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <limits>

namespace roots::rax2::attention {
struct Plan {
    int tokens=0, query_heads=0, key_heads=0, value_heads=0, mask_heads=0;
    int key_dims=0, value_dims=0;
    std::size_t query_head_stride=0,key_token_stride=0,key_head_stride=0;
    std::size_t value_token_stride=0,value_head_stride=0,mask_head_stride=0;
    float scale=1,softcap=0;
    __host__ __device__ int pages() const noexcept {return tokens>0?1+(tokens-1)/int(page_tokens):0;}
    __host__ __device__ std::size_t state_stride() const noexcept {return std::size_t(value_dims)+2;}
    std::size_t workspace_floats() const noexcept {
        if(tokens<=0||query_heads<=0||value_dims<=0)return 0;
        const auto count=std::size_t(pages())*std::size_t(query_heads);
        const auto width=state_stride();
        return count<=(std::numeric_limits<std::size_t>::max)()/sizeof(float)/width?count*width:0;
    }
    bool valid() const noexcept {
        if(tokens<=0||query_heads<=0||query_heads>65535||key_heads<=0||
           value_heads<=0||mask_heads<=0||query_heads%key_heads||
           query_heads%value_heads||query_heads%mask_heads||
           key_dims<=0||value_dims<=0||key_dims>1024||value_dims>1024||
           !std::isfinite(scale)||!std::isfinite(softcap)||softcap<0)return false;
        if(query_head_stride%4||query_head_stride<std::size_t(key_dims)*4||
           key_token_stride%2||key_head_stride%2||
           value_token_stride%2||value_head_stride%2||mask_head_stride%2||
           key_token_stride<std::size_t(key_dims)*2||
           value_token_stride<std::size_t(value_dims)*2||
           (key_heads>1&&key_head_stride<std::size_t(key_dims)*2)||
           (value_heads>1&&value_head_stride<std::size_t(value_dims)*2)||
           (mask_heads>1&&mask_head_stride<std::size_t(tokens)*2))return false;
        return workspace_floats()!=0;
    }
};
struct Operands {
    const float* query=nullptr;
    const __half* keys=nullptr;
    const __half* values=nullptr;
    const __half* mask=nullptr;
    float* output=nullptr;
};
namespace detail {
inline constexpr int threads=128;
template<class T>
__device__ const T* offset(const T* p,std::size_t bytes) {
    return reinterpret_cast<const T*>(reinterpret_cast<const char*>(p)+bytes);
}
__device__ inline float warp_sum(float x) {
    for(int d=16;d>0;d>>=1)x+=__shfl_down_sync(0xffffffffu,x,d);
    return x;
}
// One block per (query head, logical KV page). Four warps calculate
// independent scores. The block emits an unnormalized (m,D,N) state.
static __global__ void evaluate_pages(Plan p,Operands a,float* states) {
    const int h=int(blockIdx.y),page=int(blockIdx.x),tid=int(threadIdx.x);
    const int lane=tid%32,warp=tid/32;
    const int first=page*int(page_tokens);
    const int count=min(int(page_tokens),p.tokens-first);
    const auto* q=offset(a.query,std::size_t(h)*p.query_head_stride);
    const auto* k=offset(a.keys,std::size_t(h/(p.query_heads/p.key_heads))*p.key_head_stride);
    const auto* v=offset(a.values,std::size_t(h/(p.query_heads/p.value_heads))*p.value_head_stride);
    const auto* mask=offset(a.mask,std::size_t(h%p.mask_heads)*p.mask_head_stride);
    __shared__ float scores[page_tokens],warp_stats[threads/32];
    for(int i=warp;i<count;i+=threads/32){
        const float bias=__half2float(mask[first+i]);
        float s=-CUDART_INF_F;
        // Mask before dereferencing K: masked padding need not be resident.
        if(bias!=-CUDART_INF_F){
            const auto* row=offset(k,std::size_t(first+i)*p.key_token_stride);
            float dot=0;
            for(int j=lane;j<p.key_dims;j+=32)dot=fmaf(q[j],__half2float(row[j]),dot);
            dot=warp_sum(dot);
            if(lane==0){
                s=p.softcap!=0?p.softcap*tanhf(dot*(p.scale/p.softcap)):dot*p.scale;
                s+=bias;
            }
        }
        if(lane==0)scores[i]=s;
    }
    __syncthreads();
    // One score per thread (page_tokens == threads). Parallel warp
    // reductions replace the serial scan and 128 serial exponentials.
    static_assert(page_tokens==threads,"one score per thread");
    const float s=tid<count?scores[tid]:-CUDART_INF_F;
    const int invalid=__syncthreads_or(isnan(s)||s==CUDART_INF_F);
    float mx=s;
    for(int d=16;d>0;d>>=1)mx=fmaxf(mx,__shfl_down_sync(0xffffffffu,mx,d));
    if(lane==0)warp_stats[warp]=mx;
    __syncthreads();
    float maximum=-CUDART_INF_F;
    #pragma unroll
    for(int i=0;i<threads/32;++i)maximum=fmaxf(maximum,warp_stats[i]);
    // All threads must finish reading warp maxima before reusing scratch.
    __syncthreads();
    const float w=maximum==-CUDART_INF_F||s==-CUDART_INF_F?0.0f:expf(s-maximum);
    if(tid<count)scores[tid]=w;
    const float sum=warp_sum(w);
    if(lane==0)warp_stats[warp]=sum;
    __syncthreads();
    float denominator=0.0f;
    #pragma unroll
    for(int i=0;i<threads/32;++i)denominator+=warp_stats[i];
    if(invalid)denominator=CUDART_NAN_F;
    auto* state=states+(std::size_t(h)*p.pages()+page)*p.state_stride();
    if(tid==0){state[0]=maximum;state[1]=denominator;}
    for(int d=tid;d<p.value_dims;d+=threads){
        float n=0;
        if(invalid)n=CUDART_NAN_F;
        else for(int i=0;i<count;++i){
            const float w=scores[i];
            // In particular, never read V for masked/uncommitted padding.
            if(w!=0){
                const auto* row=offset(v,std::size_t(first+i)*p.value_token_stride);
                n=fmaf(w,__half2float(row[d]),n);
            }
        }
        state[d+2]=n;
    }
}
// Merge any number of disjoint page states with a common maximum;
// mathematically equivalent to repeated binary State::merge. No
// normalized page outputs and no context-sized score tensor.
static __global__ void reduce_pages(Plan p,const float* states,float* output) {
    const int h=int(blockIdx.x),tid=int(threadIdx.x);
    const auto* head=states+std::size_t(h)*p.pages()*p.state_stride();
    __shared__ float maximum,denominator;
    __shared__ int invalid;
    if(tid==0){
        maximum=-CUDART_INF_F;denominator=0;invalid=0;
        for(int i=0;i<p.pages();++i){
            const auto* s=head+std::size_t(i)*p.state_stride();
            if(!isfinite(s[1]))invalid=1;
            else if(s[1]>0)maximum=fmaxf(maximum,s[0]);
        }
        for(int i=0;i<p.pages();++i){
            const auto* s=head+std::size_t(i)*p.state_stride();
            if(s[1]>0)denominator+=expf(s[0]-maximum)*s[1];
        }
    }
    __syncthreads();
    for(int d=tid;d<p.value_dims;d+=threads){
        float n=0;
        if(!invalid&&denominator>0){
            for(int i=0;i<p.pages();++i){
                const auto* s=head+std::size_t(i)*p.state_stride();
                if(s[1]>0)n=fmaf(expf(s[0]-maximum),s[d+2],n);
            }
            n/=denominator;
        }else n=CUDART_NAN_F;
        output[std::size_t(h)*p.value_dims+d]=n;
    }
}
} // namespace detail

// No allocation, device synchronization, or host readback. A successful
// submission is asynchronous; errors must not trigger a stock retry.
inline cudaError_t submit(const Plan& p,const Operands& a,float* scratch,
                          std::size_t scratch_floats,cudaStream_t stream) noexcept {
    if(!p.valid()||!a.query||!a.keys||!a.values||!a.mask||!a.output||
       !scratch||scratch_floats<p.workspace_floats())return cudaErrorInvalidValue;
    detail::evaluate_pages<<<dim3(unsigned(p.pages()),unsigned(p.query_heads)),detail::threads,0,stream>>>(p,a,scratch);
    auto rc=cudaGetLastError();
    if(rc!=cudaSuccess)return rc;
    detail::reduce_pages<<<unsigned(p.query_heads),detail::threads,0,stream>>>(p,scratch,a.output);
    return cudaGetLastError();
}
} // namespace roots::rax2::attention
