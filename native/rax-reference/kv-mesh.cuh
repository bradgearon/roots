#pragma once
// Three-stage, GPU-resident KV attention pipeline. No host queues, copies,
// waits, or allocation per tile. The caller owns the resident views and
// stream-ordered partial-state scratch. All three roles stay in one CTA.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cstdint>
#include <cstddef>
#include "mesh-services.h"

namespace roots::rax2::kv_mesh {
enum class Format : int { f16, f32, q8_0 };
// Bound shared-memory usage to about 24 KiB per CTA, while increasing
// pipeline granularity for common attention dimensions.
template<int MaxD> constexpr int tile_width=MaxD<=128?8:MaxD<=256?4:2;
constexpr int slots=3;
constexpr int block_threads=128; // load, two scoring warps, integrate
constexpr int q8_block_bytes=34; // ggml Q8_0: fp16 scale, 32 signed bytes

struct View {
    const char* data;
    std::size_t token_stride, head_stride;
    Format format;
};
// Experimental same-kernel tail producer. Matrix rows use the existing
// quantized View ABI. Memo rows must be independently exact-qualified.
// Production admission must also prove norm, RoPE and KV-write semantics.
struct ProjectedTail {
    const float* activation=nullptr;
    View key_weights{},value_weights{};
    const float* key_memo=nullptr;
    const float* value_memo=nullptr;
    int token=-1,cols=0;
};
struct Params {
    const char* query;
    const char* mask; // optional, contiguous fp16 mask for one query/sequence
    const float* sinks; // optional, one f32 sink logit per query head
    View k,v;
    float* output;
    std::size_t query_head_stride, output_head_stride, mask_head_stride; // bytes
    int dk,dv,tokens,heads,key_heads,value_heads,mask_heads,segments;
    float scale,softcap;
    // Optional device directory produced on this query's ordered stream.
    roots::rax2::mesh::services::VisibilityRange* visibility=nullptr;
    bool matrix_value=false;
};

inline int segment_count(int tokens,int heads,int dv,int sms) {
    if(tokens<=0||heads<=0||dv<=0||sms<=0)return 1;
    return int(roots::rax2::mesh::services::segments(
        {unsigned(tokens),unsigned(heads),0,0,unsigned(dv)},unsigned(heads),
        unsigned(sms)*2,128,0,64,16u*1024u*1024u));
}
inline std::size_t scratch_floats(const Params& p) {
    return p.segments>1?std::size_t(p.heads)*p.segments*(p.dv+2):0;
}

static __device__ __forceinline__ float read_component(
    const View& v,int head,int token,int component) {
    const char* row=v.data+std::size_t(head)*v.head_stride+
        std::size_t(token)*v.token_stride;
    if(v.format==Format::f16)
        return __half2float(reinterpret_cast<const __half*>(row)[component]);
    if(v.format==Format::f32)
        return reinterpret_cast<const float*>(row)[component];
    const char* block=row+std::size_t(component/32)*q8_block_bytes;
    return __half2float(*reinterpret_cast<const __half*>(block))*
        float(reinterpret_cast<const std::int8_t*>(block+sizeof(__half))[component%32]);
}

static __device__ __forceinline__ float projected_component(
    const ProjectedTail& tail,const View& weights,const float* memo,
    int head,int component,int dims,Format cache_format){
    float result=0;
    if(memo)result=memo[std::size_t(head)*dims+component];
    else for(int i=0;i<tail.cols;++i)
        result=fmaf(tail.activation[i],read_component(weights,head,component,i),result);
    return cache_format==Format::f16?__half2float(__float2half_rn(result)):result;
}

// Merge a new one-token/page state into (max, mass, weighted numerator).
// Its numerator is kept relative to its own max; corrections are emitted
// while the pipeline is running. Zero mass is an identity (including an
// entirely masked tile). No page is dropped by an attention heuristic.
static __device__ __forceinline__ void coefficients(
    float old_m,float old_l,float new_m,float new_l,
    float& m,float& a,float& b) {
    m=old_l==0.0f?new_m:fmaxf(old_m,new_m);
    a=old_l==0.0f?0.0f:expf(old_m-m);
    b=new_l==0.0f?0.0f:expf(new_m-m);
}

template<int MaxD,bool Projected=false,bool TileReduce=true>
static __global__ void pipeline(Params p,float* partial,ProjectedTail tail) {
    const int h=int(blockIdx.x), segment=int(blockIdx.y);
    const int kh=h/(p.heads/p.key_heads),vh=h/(p.heads/p.value_heads);
    const char* mask=p.mask?p.mask+std::size_t(h%p.mask_heads)*p.mask_head_stride:nullptr;
    const int lane=int(threadIdx.x)&31, role=int(threadIdx.x)>>5;
    constexpr int tile_tokens=tile_width<MaxD>;
    int begin=int(std::int64_t(p.tokens)*segment/p.segments);
    int end=int(std::int64_t(p.tokens)*(segment+1)/p.segments);
    // Derive the exact visible span on-device on EVERY replay. GGML KV
    // extents contain padding and SWA masks; they are not live-token counts.
    // No host read or cached mask bound may become stale during graph replay.
    __shared__ int first_visible,last_visible;
    if(mask){
        if(threadIdx.x==0){first_visible=end;last_visible=begin-1;}
        __syncthreads();
        int first=end,last=begin-1;
        const auto* row=reinterpret_cast<const __half*>(mask);
        for(std::int64_t i=std::int64_t(begin)+threadIdx.x;i<end;i+=block_threads){
            if(__half2float(row[i])!=-CUDART_INF_F){
                first=min(first,int(i));last=max(last,int(i));
            }
        }
        for(int offset=16;offset>0;offset>>=1){
            first=min(first,__shfl_down_sync(0xffffffffu,first,offset));
            last=max(last,__shfl_down_sync(0xffffffffu,last,offset));
        }
        if(lane==0&&last>=begin){atomicMin(&first_visible,first);atomicMax(&last_visible,last);}
        __syncthreads();
        begin=first_visible;
        end=max(begin,last_visible+1);
    }
    const int tiles=(end-begin)/tile_tokens+((end-begin)%tile_tokens!=0);

    // Three independently owned slots. At clock t the producer writes t,
    // scorers read t-1, and accumulator reads t-2. A block barrier publishes
    // each stage and retires its slot before reuse. No cross-CTA spin waits.
    __shared__ float keys[slots][tile_tokens][MaxD];
    __shared__ float values[slots][tile_tokens][MaxD];
    __shared__ float biases[slots][tile_tokens];
    __shared__ float scores[slots][tile_tokens];

    float q[MaxD/32], numerator[MaxD/32];
    float m=-CUDART_INF_F,l=0.0f;
    #pragma unroll
    for(int j=0;j<MaxD/32;++j) {
        numerator[j]=0.0f;
        const int d=j*32+lane;
        q[j]=(role==1||role==2)&&d<p.dk?
            reinterpret_cast<const float*>(p.query+std::size_t(h)*p.query_head_stride)[d]:0.0f;
    }

    for(int clock=0;clock<(tiles?tiles+2:0);++clock) {
        if(role==0 && clock<tiles) {
            const int slot=clock%slots;
            #pragma unroll
            for(int t=0;t<tile_tokens;++t) {
                const int token=begin+clock*tile_tokens+t;
                float bias=-CUDART_INF_F;
                if(lane==0 && token<end)
                    bias=mask?__half2float(reinterpret_cast<const __half*>(mask)[token]):0.0f;
                bias=__shfl_sync(0xffffffffu,bias,0);
                if(lane==0)biases[slot][t]=bias;
                // A masked/padded cell must not touch uncommitted VMM bytes.
                if(bias==-CUDART_INF_F)continue;
                if constexpr(Projected){
                    if(token==tail.token){
                        // Supply produces the next tile while scoring and
                        // accumulation consume older slots in the same CTA.
                        for(int d=lane;d<p.dk;d+=32)
                            keys[slot][t][d]=projected_component(tail,tail.key_weights,tail.key_memo,kh,d,p.dk,p.k.format);
                        for(int d=lane;d<p.dv;d+=32)
                            values[slot][t][d]=projected_component(tail,tail.value_weights,tail.value_memo,vh,d,p.dv,p.v.format);
                        continue;
                    }
                }
                for(int d=lane;d<p.dk;d+=32)keys[slot][t][d]=read_component(p.k,kh,token,d);
                for(int d=lane;d<p.dv;d+=32)values[slot][t][d]=read_component(p.v,vh,token,d);
            }
        } else if((role==1||role==2)&&clock>0&&clock-1<tiles) {
            const int slot=(clock-1)%slots;
            #pragma unroll
            for(int t=role-1;t<tile_tokens;t+=2){
            const float bias=biases[slot][t];
            float s=-CUDART_INF_F;
            if(bias!=-CUDART_INF_F) {
                float dot=0.0f;
                #pragma unroll
                for(int j=0;j<MaxD/32;++j) {
                    const int d=j*32+lane;
                    if(d<p.dk)dot=fmaf(q[j],keys[slot][t][d],dot);
                }
                for(int offset=16;offset>0;offset>>=1)
                    dot+=__shfl_down_sync(0xffffffffu,dot,offset);
                if(lane==0) {
                    s=p.softcap>0.0f?p.softcap*tanhf(dot*(p.scale/p.softcap)):dot*p.scale;
                    s+=bias;
                }
            }
            if(lane==0)scores[slot][t]=s;
            }
        } else if(role==3&&clock>1&&clock-2<tiles) {
            const int slot=(clock-2)%slots;
            if constexpr(TileReduce) {
                // Each active score lane computes its exponential once.
                // Merge the entire tile against the running maximum, rather
                // than rescaling every numerator component for every token.
                // All lanes in the integrate warp participate in shuffles.
                const float score=lane<tile_tokens?scores[slot][lane]:-CUDART_INF_F;
                if(__any_sync(0xffffffffu,score!=-CUDART_INF_F)){
                    float tile_max=score;
                    #pragma unroll
                    for(int offset=tile_tokens/2;offset>0;offset>>=1)
                        tile_max=fmaxf(tile_max,__shfl_xor_sync(0xffffffffu,tile_max,offset,tile_tokens));
                    tile_max=__shfl_sync(0xffffffffu,tile_max,0);
                    const float next=l==0.0f?tile_max:fmaxf(m,tile_max);
                    // Masked lanes are identities, including when every
                    // other active score is nonfinite. Never read their V.
                    const float w=score==-CUDART_INF_F?0.0f:expf(score-next);
                    float tile_mass=w;
                    #pragma unroll
                    for(int offset=tile_tokens/2;offset>0;offset>>=1)
                        tile_mass+=__shfl_xor_sync(0xffffffffu,tile_mass,offset,tile_tokens);
                    tile_mass=__shfl_sync(0xffffffffu,tile_mass,0);
                    float a=0.0f;
                    if(lane==0&&l!=0.0f)a=m==next?1.0f:expf(m-next);
                    a=__shfl_sync(0xffffffffu,a,0);
                    #pragma unroll
                    for(int j=0;j<MaxD/32;++j)numerator[j]*=a;
                    #pragma unroll
                    for(int t=0;t<tile_tokens;++t){
                        const float weight=__shfl_sync(0xffffffffu,w,t);
                        if(weight!=0.0f){
                            #pragma unroll
                            for(int j=0;j<MaxD/32;++j){
                                const int d=j*32+lane;
                                if(d<p.dv)numerator[j]=fmaf(weight,values[slot][t][d],numerator[j]);
                            }
                        }
                    }
                    l=fmaf(a,l,tile_mass);m=next;
                }
            } else {
                #pragma unroll
                for(int t=0;t<tile_tokens;++t) {
                    const float s=scores[slot][t];
                    if(s==-CUDART_INF_F)continue;
                    float next=0.0f,a=0.0f,b=0.0f;
                    if(lane==0)coefficients(m,l,s,1.0f,next,a,b);
                    next=__shfl_sync(0xffffffffu,next,0);
                    a=__shfl_sync(0xffffffffu,a,0);
                    b=__shfl_sync(0xffffffffu,b,0);
                    #pragma unroll
                    for(int j=0;j<MaxD/32;++j) {
                        const int d=j*32+lane;
                        if(d<p.dv)numerator[j]=fmaf(b,values[slot][t][d],a*numerator[j]);
                    }
                    l=a*l+b;m=next;
                }
            }
        }
        __syncthreads();
    }

    if(role!=3)return;
    if(p.segments==1) {
        // Sinks contribute probability mass but zero value.
        if(p.sinks && p.sinks[h]!=-CUDART_INF_F) {
            float next,a,b;
            coefficients(m,l,p.sinks[h],1.0f,next,a,b);
            #pragma unroll
            for(int j=0;j<MaxD/32;++j)numerator[j]*=a;
            l=a*l+b;m=next;
        }
        auto* out=reinterpret_cast<float*>(reinterpret_cast<char*>(p.output)+
            std::size_t(h)*p.output_head_stride);
        for(int j=0;j<MaxD/32;++j)if(j*32+lane<p.dv)
            out[j*32+lane]=l==0.0f?CUDART_NAN_F:numerator[j]/l;
    } else {
        float* state=partial+(std::size_t(h)*p.segments+segment)*(p.dv+2);
        if(lane==0){state[0]=m;state[1]=l;}
        for(int j=0;j<MaxD/32;++j)if(j*32+lane<p.dv)state[2+j*32+lane]=numerator[j];
    }
}

// A bounded tree of CTA partials; no global score/probability tensor.
// Each output lane walks the same page states and uses the same rescaling.
template<int MaxD>
static __global__ void merge(Params p,const float* partial) {
    const int h=int(blockIdx.x),lane=int(threadIdx.x);
    float m=-CUDART_INF_F,l=0.0f,numerator[MaxD/32];
    #pragma unroll
    for(int j=0;j<MaxD/32;++j)numerator[j]=0.0f;
    for(int i=0;i<p.segments;++i) {
        const float* state=partial+(std::size_t(h)*p.segments+i)*(p.dv+2);
        const float mass=state[1];
        if(mass==0.0f)continue;
        float next,a,b;
        coefficients(m,l,state[0],mass,next,a,b);
        #pragma unroll
        for(int j=0;j<MaxD/32;++j)if(j*32+lane<p.dv)
            numerator[j]=fmaf(b,state[2+j*32+lane],a*numerator[j]);
        l=a*l+b*mass;m=next;
    }
    if(p.sinks && p.sinks[h]!=-CUDART_INF_F) {
        float next,a,b;coefficients(m,l,p.sinks[h],1.0f,next,a,b);
        #pragma unroll
        for(int j=0;j<MaxD/32;++j)numerator[j]*=a;
        l=a*l+b;m=next;
    }
    auto* out=reinterpret_cast<float*>(reinterpret_cast<char*>(p.output)+
        std::size_t(h)*p.output_head_stride);
    for(int j=0;j<MaxD/32;++j)if(j*32+lane<p.dv)
        out[j*32+lane]=l==0.0f?CUDART_NAN_F:numerator[j]/l;
}

// GPU reduction service: calculate the shared maximum and normalization
// factors once, then distribute numerator integration across four warps.
// Empty states are identities. Nonfinite states keep the NaN contract.
// Floating addition order differs from the legacy serial merge.
template<int MaxD>
static __global__ void merge_parallel(Params p,const float* partial){
    const int h=int(blockIdx.x),tid=int(threadIdx.x),lane=tid&31,warp=tid>>5;
    const auto* states=partial+std::size_t(h)*p.segments*(p.dv+2);
    __shared__ float maxima[4],masses[4],factors[64],maximum,denominator;
    __shared__ float numerators[4][MaxD];
    __shared__ int invalid;
    float m=-CUDART_INF_F,mass=0;
    bool bad=false;
    if(tid<p.segments){
        const auto* s=states+std::size_t(tid)*(p.dv+2);
        mass=s[1];bad=!isfinite(mass)||mass<0||(mass>0&&!isfinite(s[0]));
        if(mass>0&&!bad)m=s[0];
    }
    const bool failed=__syncthreads_or(bad)!=0;
    for(int off=16;off;off>>=1)m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,off));
    if(!lane)maxima[warp]=m;
    __syncthreads();
    if(!tid){
        maximum=fmaxf(fmaxf(maxima[0],maxima[1]),fmaxf(maxima[2],maxima[3]));
        invalid=failed;
        if(p.sinks){
            const float sink=p.sinks[h];
            if(isnan(sink)||sink==CUDART_INF_F)invalid=1;
            else maximum=fmaxf(maximum,sink);
        }
    }
    __syncthreads();
    float weight=0;
    if(tid<p.segments){
        if(!invalid&&mass>0)weight=expf(states[std::size_t(tid)*(p.dv+2)]-maximum);
        factors[tid]=weight;
    }
    float total=weight==0?0:weight*mass;
    for(int off=16;off;off>>=1)total+=__shfl_xor_sync(0xffffffffu,total,off);
    if(!lane)masses[warp]=total;
    __syncthreads();
    if(!tid){
        denominator=(masses[0]+masses[1])+(masses[2]+masses[3]);
        if(!invalid&&p.sinks&&p.sinks[h]!=-CUDART_INF_F)
            denominator+=expf(p.sinks[h]-maximum);
    }
    #pragma unroll
    for(int j=0;j<MaxD/32;++j){
        const int d=j*32+lane;
        float n=0;
        if(d<p.dv)for(int i=warp;i<p.segments;i+=4){
            const float factor=factors[i];
            if(factor!=0)n=fmaf(factor,states[std::size_t(i)*(p.dv+2)+2+d],n);
        }
        numerators[warp][d]=n;
    }
    __syncthreads();
    if(!warp){
        auto* out=reinterpret_cast<float*>(reinterpret_cast<char*>(p.output)+std::size_t(h)*p.output_head_stride);
        #pragma unroll
        for(int j=0;j<MaxD/32;++j){
            const int d=j*32+lane;
            if(d<p.dv){
                const float n=(numerators[0][d]+numerators[1][d])+(numerators[2][d]+numerators[3][d]);
                out[d]=invalid||denominator==0?CUDART_NAN_F:n/denominator;
            }
        }
    }
}

template<int MaxD,bool Projected=false,bool TileReduce=true>
inline cudaError_t launch_width(const Params& p,float* partial,cudaStream_t stream,ProjectedTail tail={}) {
    pipeline<MaxD,Projected,TileReduce><<<dim3(p.heads,p.segments),block_threads,0,stream>>>(p,partial,tail);
    auto status=cudaGetLastError();
    if(status!=cudaSuccess||p.segments==1)return status;
    merge<MaxD><<<p.heads,32,0,stream>>>(p,partial);
    return cudaGetLastError();
}
inline bool valid(const Params& p,const float* partial){
    return !(!p.query||!p.k.data||!p.v.data||!p.output||p.tokens<=0||
        p.heads<=0||p.key_heads<=0||p.value_heads<=0||p.mask_heads<=0||
        p.heads%p.key_heads||p.heads%p.value_heads||p.heads%p.mask_heads||p.segments<=0||
        p.segments>p.tokens||(p.segments>1&&!partial)||p.dk<=0||p.dv<=0||
        p.dk>512||p.dv>512);
}
inline cudaError_t launch(const Params& p,float* partial,cudaStream_t stream) {
    if(!valid(p,partial))return cudaErrorInvalidValue;
    const int width=p.dk>p.dv?p.dk:p.dv;
    if(width<=128)return launch_width<128>(p,partial,stream);
    if(width<=256)return launch_width<256>(p,partial,stream);
    return launch_width<512>(p,partial,stream);
}
// A/B qualification only: retain original token-serial accumulation.
inline cudaError_t launch_legacy(const Params& p,float* partial,cudaStream_t stream) {
    if(!valid(p,partial))return cudaErrorInvalidValue;
    const int width=p.dk>p.dv?p.dk:p.dv;
    if(width<=128)return launch_width<128,false,false>(p,partial,stream);
    if(width<=256)return launch_width<256,false,false>(p,partial,stream);
    return launch_width<512,false,false>(p,partial,stream);
}
// Test route only; production graph hook does not infer this descriptor.
inline cudaError_t launch_projected(const Params& p,const ProjectedTail& tail,float* partial,cudaStream_t stream){
    if(!valid(p,partial)||!tail.activation||tail.cols<=0||tail.token<0||tail.token>=p.tokens||
       (!tail.key_memo&&!tail.key_weights.data)||(!tail.value_memo&&!tail.value_weights.data)||
       p.k.format==Format::q8_0||p.v.format==Format::q8_0)return cudaErrorInvalidValue;
    auto valid_weights=[&](const View& w,const float* memo,int dims){
        if(memo)return true;
        if(w.format==Format::q8_0&&tail.cols%32)return false;
        const auto row=w.format==Format::q8_0?std::size_t(tail.cols/32)*q8_block_bytes:
            std::size_t(tail.cols)*(w.format==Format::f32?4:2);
        return w.token_stride>=row&&w.head_stride>=std::size_t(dims)*w.token_stride;
    };
    if(!valid_weights(tail.key_weights,tail.key_memo,p.dk)||!valid_weights(tail.value_weights,tail.value_memo,p.dv))
        return cudaErrorInvalidValue;
    const int width=p.dk>p.dv?p.dk:p.dv;
    if(width<=128)return launch_width<128,true>(p,partial,stream,tail);
    if(width<=256)return launch_width<256,true>(p,partial,stream,tail);
    return launch_width<512,true>(p,partial,stream,tail);
}
} // namespace roots::rax2::kv_mesh
