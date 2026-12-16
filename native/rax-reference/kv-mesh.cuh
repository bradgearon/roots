#pragma once
// Three-stage, GPU-resident KV attention pipeline. No host queues, copies,
// waits, or allocation per tile. The caller owns the resident views and
// stream-ordered partial-state scratch. All three roles stay in one CTA.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cstdint>
#include <cstddef>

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
struct Params {
    const char* query;
    const char* mask; // optional, contiguous fp16 mask for one query/sequence
    const float* sinks; // optional, one f32 sink logit per query head
    View k,v;
    float* output;
    std::size_t query_head_stride, output_head_stride, mask_head_stride; // bytes
    int dk,dv,tokens,heads,key_heads,value_heads,mask_heads,segments;
    float scale,softcap;
};

inline int segment_count(int tokens,int heads,int dv,int sms) {
    // Scheduling and scratch budget, not a context or page-retention cap.
    // Split long histories across CTAs; short contexts need no merge launch.
    const int useful=1+(tokens-1)/128;
    const int occupancy=1+(2*sms-1)/heads;
    const std::size_t state_bytes=std::size_t(heads)*(dv+2)*sizeof(float);
    const int budget=state_bytes ? int((16u*1024u*1024u)/state_bytes) : 1;
    int count=useful<occupancy?useful:occupancy;
    if(count>budget)count=budget;
    if(count>64)count=64;
    return count>0?count:1;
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

template<int MaxD>
static __global__ void pipeline(Params p,float* partial) {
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

// Block-parallel alternative to the two-token pipeline. The three
// services remain logically separate (payload -> scores -> integration),
// but all warps participate rather than reserving a warp for each role.
// A tile of 128 rows shares one max and mass reduction; no shared copy
// of the complete K/V payload, no per-two-token barrier.
constexpr int parallel_tile=128;
template<bool Max> static __device__ __forceinline__ float parallel_reduce(float x,float* scratch) {
    const int lane=int(threadIdx.x)&31,warp=int(threadIdx.x)>>5;
    for(int d=16;d;d>>=1){
        const float y=__shfl_down_sync(0xffffffffu,x,d);
        x=Max?fmaxf(x,y):x+y;
    }
    if(lane==0)scratch[warp]=x;
    __syncthreads();
    if(warp==0){
        x=lane<block_threads/32?scratch[lane]:(Max?-CUDART_INF_F:0.f);
        for(int d=16;d;d>>=1){
            const float y=__shfl_down_sync(0xffffffffu,x,d);
            x=Max?fmaxf(x,y):x+y;
        }
        if(lane==0)scratch[0]=x;
    }
    __syncthreads();
    const float result=scratch[0];
    __syncthreads();
    return result;
}

template<int MaxD>
static __global__ void parallel_pipeline(Params p,float* partial) {
    const int h=int(blockIdx.x),segment=int(blockIdx.y),tid=int(threadIdx.x);
    const int lane=tid&31,warp=tid>>5;
    const int kh=h/(p.heads/p.key_heads),vh=h/(p.heads/p.value_heads);
    const int begin=int(std::int64_t(p.tokens)*segment/p.segments);
    const int end=int(std::int64_t(p.tokens)*(segment+1)/p.segments);
    const auto* q=reinterpret_cast<const float*>(p.query+std::size_t(h)*p.query_head_stride);
    const auto* mask=p.mask?reinterpret_cast<const __half*>(p.mask+std::size_t(h%p.mask_heads)*p.mask_head_stride):nullptr;
    __shared__ float scores[parallel_tile],scratch[block_threads/32];
    float query[MaxD/32],num[MaxD/block_threads];
    #pragma unroll
    for(int j=0;j<MaxD/32;++j){
        const int d=j*32+lane;query[j]=d<p.dk?q[d]:0.f;
    }
    #pragma unroll
    for(int j=0;j<MaxD/block_threads;++j)num[j]=0.f;
    float m=-CUDART_INF_F,mass=0.f;
    bool invalid=false;
    for(int first=begin;first<end;){
        const int count=min(parallel_tile,end-first);
        for(int i=warp;i<count;i+=block_threads/32){
            const float bias=mask?__half2float(mask[first+i]):0.f;
            float score=-CUDART_INF_F;
            // Masked padding must never dereference uncommitted VMM.
            if(bias!=-CUDART_INF_F){
                float dot=0.f;
                #pragma unroll
                for(int j=0;j<MaxD/32;++j){
                    const int d=j*32+lane;
                    if(d<p.dk)dot=fmaf(query[j],read_component(p.k,kh,first+i,d),dot);
                }
                for(int d=16;d;d>>=1)dot+=__shfl_down_sync(0xffffffffu,dot,d);
                if(lane==0)score=(p.softcap>0?p.softcap*tanhf(dot*(p.scale/p.softcap)):dot*p.scale)+bias;
            }
            if(lane==0)scores[i]=score;
        }
        __syncthreads();
        const float s=tid<count?scores[tid]:-CUDART_INF_F;
        invalid=invalid||(__syncthreads_or(isnan(s)||s==CUDART_INF_F)!=0);
        const float tile_m=parallel_reduce<true>(isnan(s)?-CUDART_INF_F:s,scratch);
        const float w=!invalid&&tile_m!=-CUDART_INF_F&&s!=-CUDART_INF_F?expf(s-tile_m):0.f;
        if(tid<count)scores[tid]=w;
        const float tile_mass=parallel_reduce<false>(w,scratch);
        if(tile_mass>0){
            float next,a,b;coefficients(m,mass,tile_m,tile_mass,next,a,b);
            #pragma unroll
            for(int j=0;j<MaxD/block_threads;++j){
                const int d=j*block_threads+tid;
                if(d>=p.dv)continue;
                float n=0.f;
                for(int i=0;i<count;++i)if(scores[i]!=0)
                    n=fmaf(scores[i],read_component(p.v,vh,first+i,d),n);
                num[j]=fmaf(b,n,a*num[j]);
            }
            mass=fmaf(b,tile_mass,a*mass);m=next;
        }
        __syncthreads(); // retire scores before the next tile writes them
        first+=count;
    }
    if(p.segments==1){
        if(p.sinks){
            const float sink=p.sinks[h];
            if(isnan(sink)||sink==CUDART_INF_F)invalid=true;
            else if(sink!=-CUDART_INF_F){
                float next,a,b;coefficients(m,mass,sink,1.f,next,a,b);
                #pragma unroll
                for(int j=0;j<MaxD/block_threads;++j)num[j]*=a;
                mass=fmaf(a,mass,b);m=next;
            }
        }
        auto* out=reinterpret_cast<float*>(reinterpret_cast<char*>(p.output)+std::size_t(h)*p.output_head_stride);
        #pragma unroll
        for(int j=0;j<MaxD/block_threads;++j)if(j*block_threads+tid<p.dv)
            out[j*block_threads+tid]=!invalid&&mass>0?num[j]/mass:CUDART_NAN_F;
    }else{
        float* state=partial+(std::size_t(h)*p.segments+segment)*(p.dv+2);
        if(tid==0){state[0]=m;state[1]=invalid?CUDART_NAN_F:mass;}
        #pragma unroll
        for(int j=0;j<MaxD/block_threads;++j)if(j*block_threads+tid<p.dv)
            state[2+j*block_threads+tid]=num[j];
    }
}

// One block per head. Compute each segment's exponential factor once,
// broadcast it to the lanes integrating the vector numerator. Sinks
// contribute mass exactly once, including when every KV row is masked.
template<int MaxD>
static __global__ void parallel_merge(Params p,const float* partial) {
    const int h=int(blockIdx.x),tid=int(threadIdx.x);
    const auto* states=partial+std::size_t(h)*p.segments*(p.dv+2);
    __shared__ float factors[parallel_tile],scratch[block_threads/32];
    float local_m=-CUDART_INF_F,local_mass=0.f;
    bool bad=false;
    if(tid<p.segments){
        const auto* s=states+std::size_t(tid)*(p.dv+2);
        bad=!isfinite(s[1]);if(!bad&&s[1]>0)local_m=s[0];
    }
    const float sink=p.sinks?p.sinks[h]:-CUDART_INF_F;
    bad=bad||isnan(sink)||sink==CUDART_INF_F;
    if(tid==0)local_m=fmaxf(local_m,sink);
    const bool invalid=__syncthreads_or(bad)!=0;
    const float m=parallel_reduce<true>(local_m,scratch);
    float factor=0.f;
    if(tid<p.segments&&!invalid){
        const auto* s=states+std::size_t(tid)*(p.dv+2);
        if(s[1]>0){factor=expf(s[0]-m);local_mass=factor*s[1];}
    }
    factors[tid]=factor;
    if(tid==0&&!invalid&&sink!=-CUDART_INF_F)local_mass+=expf(sink-m);
    const float mass=parallel_reduce<false>(local_mass,scratch);
    auto* out=reinterpret_cast<float*>(reinterpret_cast<char*>(p.output)+std::size_t(h)*p.output_head_stride);
    #pragma unroll
    for(int j=0;j<MaxD/block_threads;++j){
        const int d=j*block_threads+tid;
        if(d>=p.dv)continue;
        float n=0.f;
        if(!invalid&&mass>0){
            for(int i=0;i<p.segments;++i)if(factors[i]!=0)
                n=fmaf(factors[i],states[std::size_t(i)*(p.dv+2)+2+d],n);
            out[d]=n/mass;
        }else out[d]=CUDART_NAN_F;
    }
}
template<int MaxD>
inline cudaError_t launch_parallel_width(const Params& p,float* partial,cudaStream_t stream){
    parallel_pipeline<MaxD><<<dim3(p.heads,p.segments),block_threads,0,stream>>>(p,partial);
    auto status=cudaGetLastError();
    if(status!=cudaSuccess||p.segments==1)return status;
    parallel_merge<MaxD><<<p.heads,block_threads,0,stream>>>(p,partial);
    return cudaGetLastError();
}
inline cudaError_t launch_parallel(const Params& p,float* partial,cudaStream_t stream){
    if(!p.query||!p.k.data||!p.v.data||!p.output||p.tokens<=0||
        p.heads<=0||p.key_heads<=0||p.value_heads<=0||p.mask_heads<=0||
        p.heads%p.key_heads||p.heads%p.value_heads||p.heads%p.mask_heads||
        p.segments<=0||p.segments>parallel_tile||p.segments>p.tokens||
        (p.segments>1&&!partial)||p.dk<=0||p.dv<=0||p.dk>512||p.dv>512)
        return cudaErrorInvalidValue;
    const int width=p.dk>p.dv?p.dk:p.dv;
    if(width<=128)return launch_parallel_width<128>(p,partial,stream);
    if(width<=256)return launch_parallel_width<256>(p,partial,stream);
    return launch_parallel_width<512>(p,partial,stream);
}

template<int MaxD>
inline cudaError_t launch_width(const Params& p,float* partial,cudaStream_t stream) {
    pipeline<MaxD><<<dim3(p.heads,p.segments),block_threads,0,stream>>>(p,partial);
    auto status=cudaGetLastError();
    if(status!=cudaSuccess||p.segments==1)return status;
    merge<MaxD><<<p.heads,32,0,stream>>>(p,partial);
    return cudaGetLastError();
}
inline cudaError_t launch(const Params& p,float* partial,cudaStream_t stream) {
    if(!p.query||!p.k.data||!p.v.data||!p.output||p.tokens<=0||
        p.heads<=0||p.key_heads<=0||p.value_heads<=0||p.mask_heads<=0||
        p.heads%p.key_heads||p.heads%p.value_heads||p.heads%p.mask_heads||p.segments<=0||
        p.segments>p.tokens||(p.segments>1&&!partial)||p.dk<=0||p.dv<=0||
        p.dk>512||p.dv>512)return cudaErrorInvalidValue;
    const int width=p.dk>p.dv?p.dk:p.dv;
    if(width<=128)return launch_width<128>(p,partial,stream);
    if(width<=256)return launch_width<256>(p,partial,stream);
    return launch_width<512>(p,partial,stream);
}
} // namespace roots::rax2::kv_mesh
