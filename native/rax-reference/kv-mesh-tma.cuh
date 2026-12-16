#pragma once
// SM90+ native-format asynchronous tile source. The runtime owns all K/V
// storage; tensor maps contain addresses/geometry only, never payloads.
// No new KV allocation, CPU wait or archive I/O in the decode kernel.
#include "kv-mesh.cuh"
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda/barrier>
#include <cuda/ptx>
#include <array>
#include <cstdint>
#include <cstring>

namespace roots::rax2::kv_mesh::tma {
struct Plan {
    CUtensorMap keys{},values{};
    int group=1,tile=0;
    bool key_head_first=false,value_head_first=false;
};
struct Counters { unsigned long long bulk=0, guarded=0; };
struct MapStats { std::uint64_t hits=0,encodes=0; };
namespace detail {
struct MapKey {
    const char* base=nullptr;
    std::uint64_t token_stride=0,head_stride=0;
    int device=-1,tokens=0,heads=0,row=0,tile=0;
    bool operator==(const MapKey& b)const noexcept {
        return base==b.base&&token_stride==b.token_stride&&head_stride==b.head_stride&&
            device==b.device&&tokens==b.tokens&&heads==b.heads&&row==b.row&&tile==b.tile;
    }
};
struct Entry { MapKey key{};CUtensorMap map{};bool head_first=false; };
struct Directory {
    // Host metadata only. Kernel parameters own a by-value copy, so eviction
    // cannot invalidate an already captured or executing CUDA graph.
    std::array<Entry,128> entries{};
    std::size_t cursor=0;
    MapStats stats{};
};
inline Directory& directory(){static thread_local Directory d;return d;}
inline bool encode(const MapKey& key,CUtensorMap& out,bool& head_first){
    if(!key.base||key.row<=0||key.row%16||key.tile<=0||key.tokens<=0||key.heads<=0||
       reinterpret_cast<std::uintptr_t>(key.base)%16||key.token_stride%16||
       key.head_stride%16||key.token_stride<std::uint64_t(key.row))return false;
    auto& cache=directory();
    for(const auto& e:cache.entries)if(e.key==key){out=e.map;head_first=e.head_first;++cache.stats.hits;return true;}
    // Accept head-major [row,token,head] and interleaved [row,head,token].
    // Reject overlapping views before the driver sees a descriptor.
    const auto ts=key.token_stride,hs=key.head_stride;
    constexpr std::uint64_t limit=1ull<<40;
    if(ts>=limit||hs>=limit||ts>limit/std::uint64_t(key.tokens)||
       hs>limit/std::uint64_t(key.heads))return false;
    const bool major=key.heads==1||hs>=ts*std::uint64_t(key.tokens);
    const bool interleaved=hs>=std::uint64_t(key.row)&&ts>=hs*std::uint64_t(key.heads);
    if(!major&&!interleaved)return false;
    head_first=!major;
    const unsigned inner=key.row%128==0?128u:16u;
    const cuuint64_t dims[4]={inner,cuuint64_t(key.row/inner),
        cuuint64_t(head_first?key.heads:key.tokens),cuuint64_t(head_first?key.tokens:key.heads)};
    const cuuint64_t strides[3]={inner,head_first?hs:ts,
        head_first?ts:(key.heads==1?ts*std::uint64_t(key.tokens):hs)};
    const cuuint32_t box[4]={inner,cuuint32_t(key.row/inner),
        cuuint32_t(head_first?1:key.tile),cuuint32_t(head_first?key.tile:1)};
    const cuuint32_t elements[4]={1,1,1,1};
    // Resolve once through cudart, avoiding a new direct driver link
    // dependency in the pinned ggml CUDA backend.
    static const auto fn=[](){
        void* ptr=nullptr;cudaDriverEntryPointQueryResult status{};
        if(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&ptr,12000,
            cudaEnableDefault,&status)!=cudaSuccess||status!=cudaDriverEntryPointSuccess)
            return static_cast<PFN_cuTensorMapEncodeTiled_v12000>(nullptr);
        return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
    }();
    if(!fn||fn(&out,CU_TENSOR_MAP_DATA_TYPE_UINT8,4,const_cast<char*>(key.base),
        dims,strides,box,elements,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)!=CUDA_SUCCESS)return false;
    auto& e=cache.entries[cache.cursor++%cache.entries.size()];
    e={key,out,head_first};++cache.stats.encodes;return true;
}
inline bool supported(int device){
    static thread_local int previous=-1,major=0;
    if(previous!=device){int value=0;if(cudaDeviceGetAttribute(&value,cudaDevAttrComputeCapabilityMajor,device)!=cudaSuccess)return false;
        previous=device;major=value;}
    return major>=9;
}
inline int tile_size(int d,bool quant){return d==512&&!quant?8:16;}
inline int group_size(int ratio){return ratio<=4?ratio:ratio%4==0?4:ratio%2==0?2:1;}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
namespace ptx=cuda::ptx;
using Barrier=cuda::barrier<cuda::thread_scope_block>;
template<int D,bool Quant> __device__ __forceinline__ float component(const unsigned char* row,int d){
    if constexpr(!Quant)return __half2float(reinterpret_cast<const __half*>(row)[d]);
    else {
        const auto* b=row+(d/32)*q8_block_bytes;
        return __half2float(*reinterpret_cast<const __half*>(b))*
            float(reinterpret_cast<const std::int8_t*>(b+2)[d%32]);
    }
}
// One thread supplies both native tiles. A masked hole may correspond to
// uncommitted VMM space. Never bulk-copy a tile containing such a row.
// For a guarded tile the consumer reads only visible rows directly.
template<int D,bool Quant,int Tile>
__device__ __forceinline__ void supply(const Params& p,const CUtensorMap* km,const CUtensorMap* vm,
        bool khf,bool vhf,int head,int first,int end,unsigned char* k,unsigned char* v,
        Barrier& ready,int& bulk,Counters* counters){
    constexpr int Row=Quant?(D/32)*q8_block_bytes:2*D;
    bool safe=end-first>=Tile;
    const auto* mask=reinterpret_cast<const __half*>(p.mask);
    if(safe&&mask){
        #pragma unroll
        for(int t=0;t<Tile;++t)if(__half2float(mask[first+t])==-CUDART_INF_F){safe=false;break;}
    }
    bulk=int(safe);
    if(counters)atomicAdd(safe?&counters->bulk:&counters->guarded,1ull);
    if(safe){
        int kc[4]={0,0,khf?head:first,khf?first:head};
        int vc[4]={0,0,vhf?head:first,vhf?first:head};
        ptx::cp_async_bulk_tensor(ptx::space_shared,ptx::space_global,k,km,kc,
            cuda::device::barrier_native_handle(ready));
        ptx::cp_async_bulk_tensor(ptx::space_shared,ptx::space_global,v,vm,vc,
            cuda::device::barrier_native_handle(ready));
        (void)cuda::device::barrier_arrive_tx(ready,1,2*Tile*Row);
    }else (void)ready.arrive();
}
#endif

template<int D,bool Quant,int Tile>
static __global__ void evaluate(Params p,const __grid_constant__ CUtensorMap km,
        const __grid_constant__ CUtensorMap vm,bool khf,bool vhf,int group,float* partial,Counters* counters){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int Row=Quant?(D/32)*q8_block_bytes:2*D;
    static_assert((Tile*Row)%128==0,"TMA slot alignment");
    __shared__ __align__(128) unsigned char keys[2][Tile*Row],values[2][Tile*Row];
    __shared__ Barrier ready[2];
    __shared__ int bulk[2];
    const int lane=int(threadIdx.x)&31,warp=int(threadIdx.x)>>5;
    const int h0=int(blockIdx.x)*group,h=h0+warp;
    const bool active=warp<group;
    const int kh=h0/(p.heads/p.key_heads),seg=int(blockIdx.y);
    const int begin=int(std::int64_t(p.tokens)*seg/p.segments);
    const int end=int(std::int64_t(p.tokens)*(seg+1)/p.segments);
    const int tiles=(end-begin)/Tile+((end-begin)%Tile!=0);
    const auto* mask=reinterpret_cast<const __half*>(p.mask);
    const auto* q=active?reinterpret_cast<const float*>(p.query+std::size_t(h)*p.query_head_stride):nullptr;
    float qr[D/32],o[D/32],m=-CUDART_INF_F,l=0;
    #pragma unroll
    for(int j=0;j<D/32;++j){qr[j]=active?q[j*32+lane]:0.0f;o[j]=0;}
    if(threadIdx.x==0){
        init(&ready[0],1);init(&ready[1],1);
        ptx::fence_proxy_async(ptx::space_shared);
    }
    __syncthreads();
    if(threadIdx.x==0){
        if(tiles>0)supply<D,Quant,Tile>(p,&km,&vm,khf,vhf,kh,begin,end,keys[0],values[0],ready[0],bulk[0],counters);
        if(tiles>1)supply<D,Quant,Tile>(p,&km,&vm,khf,vhf,kh,begin+Tile,end,keys[1],values[1],ready[1],bulk[1],counters);
    }
    for(int t=0;t<tiles;++t){
        const int slot=t&1,phase=(t>>1)&1,first=begin+t*Tile;
        while(!ptx::mbarrier_try_wait_parity(ptx::sem_acquire,ptx::scope_cta,
                cuda::device::barrier_native_handle(ready[slot]),phase)){}
        const bool cached=bulk[slot]!=0;
        if(active){
            float score=-CUDART_INF_F;
            #pragma unroll
            for(int r=0;r<Tile;++r){
                const int token=first+r;
                const float bias=token<end?(mask?__half2float(mask[token]):0.0f):-CUDART_INF_F;
                if(bias==-CUDART_INF_F)continue;
                const auto* row=cached?keys[slot]+r*Row:
                    reinterpret_cast<const unsigned char*>(p.k.data+std::size_t(kh)*p.k.head_stride+
                    std::size_t(token)*p.k.token_stride);
                float dot=0;
                #pragma unroll
                for(int j=0;j<D/32;++j)dot=fmaf(qr[j],component<D,Quant>(row,j*32+lane),dot);
                for(int offset=16;offset>0;offset>>=1)dot+=__shfl_down_sync(0xffffffffu,dot,offset);
                dot=__shfl_sync(0xffffffffu,dot,0);
                if(lane==r)score=(p.softcap>0?p.softcap*tanhf(dot*(p.scale/p.softcap)):dot*p.scale)+bias;
            }
            if(__any_sync(0xffffffffu,isnan(score)||score==CUDART_INF_F))l=CUDART_NAN_F;
            else if(__any_sync(0xffffffffu,score!=-CUDART_INF_F)&&!isnan(l)){
                float mx=score;
                for(int offset=16;offset>0;offset>>=1)mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,offset));
                const float next=l==0?mx:fmaxf(m,mx);
                const float w=score==-CUDART_INF_F?0.0f:expf(score-next);
                float mass=w;
                for(int offset=16;offset>0;offset>>=1)mass+=__shfl_xor_sync(0xffffffffu,mass,offset);
                const float a=l==0?0.0f:m==next?1.0f:expf(m-next);
                #pragma unroll
                for(int j=0;j<D/32;++j)o[j]*=a;
                #pragma unroll
                for(int r=0;r<Tile;++r){
                    const float wv=__shfl_sync(0xffffffffu,w,r);
                    if(wv==0)continue;
                    const auto* row=cached?values[slot]+r*Row:
                        reinterpret_cast<const unsigned char*>(p.v.data+std::size_t(kh)*p.v.head_stride+
                        std::size_t(first+r)*p.v.token_stride);
                    #pragma unroll
                    for(int j=0;j<D/32;++j)o[j]=fmaf(wv,component<D,Quant>(row,j*32+lane),o[j]);
                }
                l=fmaf(a,l,mass);m=next;
            }
        }
        // Consumers retire the slot before the producer reuses it. The
        // other slot is already in flight: no CTA barrier on DMA readiness.
        __syncthreads();
        if(threadIdx.x==0&&t+2<tiles)supply<D,Quant,Tile>(p,&km,&vm,khf,vhf,kh,first+2*Tile,end,
            keys[slot],values[slot],ready[slot],bulk[slot],counters);
    }
    if(threadIdx.x==0){ready[0].~Barrier();ready[1].~Barrier();}
    if(!active)return;
    if(p.segments>1){
        auto* state=partial+(std::size_t(h)*p.segments+seg)*(D+2);
        if(lane==0){state[0]=m;state[1]=l;}
        #pragma unroll
        for(int j=0;j<D/32;++j)state[2+j*32+lane]=o[j];
    }else {
        if(p.sinks&&p.sinks[h]!=-CUDART_INF_F){
            float next,a,b;coefficients(m,l,p.sinks[h],1.0f,next,a,b);
            #pragma unroll
            for(int j=0;j<D/32;++j)o[j]*=a;
            l=a*l+b;m=next;
        }
        auto* out=reinterpret_cast<float*>(reinterpret_cast<char*>(p.output)+std::size_t(h)*p.output_head_stride);
        #pragma unroll
        for(int j=0;j<D/32;++j)out[j*32+lane]=l==0.0f?CUDART_NAN_F:o[j]/l;
    }
#else
    // Host admission never selects this image on a pre-SM90 device.
    (void)p;(void)km;(void)vm;(void)khf;(void)vhf;(void)group;(void)partial;(void)counters;
    asm volatile("trap;");
#endif
}
template<int D,bool Quant,int Tile>
inline cudaError_t launch_width(const Params& p,const Plan& plan,float* partial,cudaStream_t stream,Counters* counters){
    evaluate<D,Quant,Tile><<<dim3(p.heads/plan.group,p.segments),128,0,stream>>>(p,plan.keys,plan.values,
        plan.key_head_first,plan.value_head_first,plan.group,partial,counters);
    auto rc=cudaGetLastError();
    if(rc!=cudaSuccess||p.segments==1)return rc;
    merge<D><<<p.heads,32,0,stream>>>(p,partial);
    return cudaGetLastError();
}
} // detail
inline MapStats map_stats(){return detail::directory().stats;}
// Plan is prepared before any kernel submission. No fallback after launch.
inline bool prepare(const Params& p,Plan& plan){
    int device=-1;
    if(p.dk!=p.dv||p.dk<64||p.dk>512||(p.dk&(p.dk-1))||
        p.key_heads<=0||p.key_heads!=p.value_heads||p.heads<=0||p.heads%p.key_heads||
        p.mask_heads!=1||p.tokens<=0||p.k.format!=p.v.format||
        (p.k.format!=Format::f16&&p.k.format!=Format::q8_0)||
        cudaGetDevice(&device)!=cudaSuccess||!detail::supported(device))return false;
    const bool quant=p.k.format==Format::q8_0;
    const int row=quant?p.dk/32*q8_block_bytes:2*p.dk;
    if(row%16)return false;
    Plan next{};next.group=detail::group_size(p.heads/p.key_heads);next.tile=detail::tile_size(p.dk,quant);
    const auto key=[&](const View& v){return detail::MapKey{v.data,v.token_stride,v.head_stride,device,p.tokens,p.key_heads,row,next.tile};};
    if(!detail::encode(key(p.k),next.keys,next.key_head_first)||
       !detail::encode(key(p.v),next.values,next.value_head_first))return false;
    plan=next;return true;
}
inline cudaError_t launch(const Params& p,const Plan& plan,float* partial,cudaStream_t stream,Counters* counters=nullptr){
    if(!valid(p,partial)||p.dk!=p.dv||plan.group<=0||p.heads%plan.group||
       (p.heads/p.key_heads)%plan.group||p.mask_heads!=1)return cudaErrorInvalidValue;
    if(p.k.format==Format::q8_0&&p.v.format==Format::q8_0&&plan.tile==16){
        if(p.dk==256)return detail::launch_width<256,true,16>(p,plan,partial,stream,counters);
        if(p.dk==512)return detail::launch_width<512,true,16>(p,plan,partial,stream,counters);
    }
    if(p.k.format==Format::f16&&p.v.format==Format::f16){
        if(plan.tile==16){
            if(p.dk==64)return detail::launch_width<64,false,16>(p,plan,partial,stream,counters);
            if(p.dk==128)return detail::launch_width<128,false,16>(p,plan,partial,stream,counters);
            if(p.dk==256)return detail::launch_width<256,false,16>(p,plan,partial,stream,counters);
        }
        if(p.dk==512&&plan.tile==8)return detail::launch_width<512,false,8>(p,plan,partial,stream,counters);
    }
    return cudaErrorInvalidValue;
}
} // roots::rax2::kv_mesh::tma
