#pragma once
// SM90+ native-format asynchronous tile source. The runtime owns all K/V
// storage; tensor maps contain addresses/geometry only, never payloads.
// No new KV allocation, CPU wait or archive I/O in the decode kernel.
#include "kv-mesh.cuh"
#include "kv-mesh-memo.cuh"
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda/barrier>
#include <cuda/atomic>
#include <cuda/ptx>
#include <array>
#include <cstdint>
#include <cstring>
#include <cstddef>
#include <cstdio>

namespace roots::rax2::kv_mesh::tma {
// Physical access proof, independent of logical visibility. A zero extent
// means unknown. A nonzero extent with no bitmap is a fully allocated
// ordinary CUDA buffer. For VMM, a stable device bitmap is updated only
// after mapping/initialization and outlives every captured graph.
struct Residency {
    const unsigned char* mapped=nullptr;
    std::uintptr_t base=0;
    std::size_t bytes=0,granularity=0;
};
struct Plan {
    CUtensorMap keys{},values{};
    Residency key_residency{},value_residency{};
    int group=1,tile=0;
    bool key_head_first=false,value_head_first=false,mma=false;
};
struct Counters { unsigned long long bulk=0, guarded=0, mma=0, masked_rows=0, masked_bulk=0; };
struct MapStats { std::uint64_t hits=0,encodes=0; };
namespace detail {
// The driver type's alignment has varied between toolkit releases and
// MSVC/NVCC disagree on some over-aligned by-value parameter layouts.
// Use an explicit, fixed hardware ABI for the opaque bytes. Put this
// grid-constant parameter FIRST so no preceding Params offsets enter
// the descriptor address. No local copy and no device allocation.
struct alignas(64) TensorMapPair {
    alignas(64) unsigned char keys[128];
    alignas(64) unsigned char values[128];
};
static_assert(sizeof(CUtensorMap)==128,"CUDA tensor map ABI");
static_assert(alignof(TensorMapPair)==64&&sizeof(TensorMapPair)==256&&
    offsetof(TensorMapPair,values)==128,"TMA descriptor parameter ABI");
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
// Conservative physical span proof: for interleaved views this includes
// the gaps between rows, which can reject a safe tile but cannot admit an
// unmapped page. No host pointers or query-dependent residency snapshots.
__device__ __forceinline__ bool covers(const Residency& r,const View& v,int head,int first,int tile,int row){
    const auto ptr=reinterpret_cast<std::uintptr_t>(v.data);
    if(!r.bytes||ptr<r.base||ptr-r.base>=r.bytes||head<0||first<0||tile<=0||row<=0)return false;
    std::size_t off=ptr-r.base;
    if(head&&v.head_stride>(r.bytes-off)/std::size_t(head))return false;
    off+=std::size_t(head)*v.head_stride;
    if(first&&v.token_stride>(r.bytes-off)/std::size_t(first))return false;
    off+=std::size_t(first)*v.token_stride;
    if(std::size_t(row)>r.bytes-off)return false;
    if(tile>1&&v.token_stride>(r.bytes-off-std::size_t(row))/std::size_t(tile-1))return false;
    const auto last=off+std::size_t(tile-1)*v.token_stride+std::size_t(row)-1;
    if(!r.mapped)return !r.granularity;
    if(!r.granularity)return false;
    for(auto i=off/r.granularity;i<=last/r.granularity;++i)if(!r.mapped[i])return false;
    return true;
}
// Unknown residency retains the prior conservative visibility rule.
// Known physical residency permits masked rows, but never unmapped bytes.
// Guarded tiles still consume only visible rows directly.
template<int D,bool Quant,int Tile>
__device__ __forceinline__ void supply(const Params& p,const void* km,const void* vm,
        bool khf,bool vhf,int head,int first,int end,unsigned char* k,unsigned char* v,
        Barrier& ready,int& bulk,Counters* counters,const Residency& kr,const Residency& vr){
    constexpr int Row=Quant?(D/32)*q8_block_bytes:2*D;
    const bool full=end-first>=Tile;
    const auto* mask=reinterpret_cast<const __half*>(p.mask);
    int visible=full?Tile:0;
    if(full&&mask){
        visible=0;
        #pragma unroll
        for(int t=0;t<Tile;++t)visible+=__half2float(mask[first+t])!=-CUDART_INF_F;
    }
    const bool kc_ok=!kr.bytes||covers(kr,p.k,head,first,Tile,Row);
    const bool vc_ok=!vr.bytes||covers(vr,p.v,head,first,Tile,Row);
    const bool safe=full&&visible>0&&kc_ok&&vc_ok&&(visible==Tile||(kr.bytes&&vr.bytes));
    bulk=int(safe);
    if(counters){
        atomicAdd(safe?&counters->bulk:&counters->guarded,1ull);
        if(safe&&visible<Tile)atomicAdd(&counters->masked_bulk,1ull);
    }
    if(safe){
        // Verify the actual device addresses, not just host alignof.
        // Report the failing operand before a hardware misalignment
        // fault poisons the context. Never silently turn DMA off.
        const auto ka=reinterpret_cast<std::uintptr_t>(km),va=reinterpret_cast<std::uintptr_t>(vm);
        const auto ks=__cvta_generic_to_shared(k),vs=__cvta_generic_to_shared(v);
        const auto bs=__cvta_generic_to_shared(cuda::device::barrier_native_handle(ready));
        if((ka|va)&63u || (ks|vs)&127u || bs&7u){
            printf("rax_kv_tma_alignment_error key_map=%llx value_map=%llx key_shared=%llx value_shared=%llx barrier=%llx token=%d\n",
                (unsigned long long)ka,(unsigned long long)va,(unsigned long long)ks,
                (unsigned long long)vs,(unsigned long long)bs,first);
            asm volatile("trap;");
        }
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

// Query identity is shared across every segment of a group. Produce its
// exact existing SHA roots once on the same ordered stream, not once per CTA.
template<int D> static __global__ void prepare_query_roots(Params p,int group,memo::Digest* out){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __shared__ memo::Digest leaves[64];
    const unsigned tid=threadIdx.x,chunks=unsigned(group)*D/32;
    if(tid<chunks){
        memo::ShaWords leaf;leaf.word(0x51434832u);
        const unsigned head=tid/(D/32),offset=(tid%(D/32))*32;
        const auto* data=reinterpret_cast<const float*>(p.query+
            std::size_t(blockIdx.x*group+head)*p.query_head_stride);
        for(unsigned j=0;j<32;++j)leaf.word(__float_as_uint(data[offset+j]));
        leaves[tid]=leaf.finish();
    }
    __syncthreads();
    if(tid<(chunks+7)/8){
        memo::ShaWords leaf;leaf.word(0x51525432u);
        const unsigned n=min(8u,chunks-tid*8);leaf.word(n);
        for(unsigned j=0;j<n;++j)leaf.digest(leaves[tid*8+j]);
        out[std::size_t(blockIdx.x)*8+tid]=leaf.finish();
    }
#else
    (void)p;(void)group;(void)out;asm volatile("trap;");
#endif
}
template<int D,bool Quant,int Tile,bool Mma=false>
static __global__ void evaluate(const __grid_constant__ TensorMapPair maps,Params p,
        bool khf,bool vhf,int group,float* partial,Counters* counters,Residency kr,Residency vr,
        memo::Table table,memo::Trace* trace,memo::RowCache row_cache,const memo::Digest* query_scratch){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int Row=Quant?(D/32)*q8_block_bytes:2*D;
    static_assert((Tile*Row)%128==0,"TMA slot alignment");
    __shared__ alignas(128) unsigned char keys[2][Tile*Row];
    __shared__ alignas(128) unsigned char values[2][Tile*Row];
    __shared__ Barrier ready[2],retired[2],scored[2];
    __shared__ int bulk[2],first_visible,last_visible;
    __shared__ __align__(4) __half qhi[Mma?4*D:1],qlo[Mma?4*D:1];
    __shared__ float matrix_scores[2][Mma?4*Tile:1];
    __shared__ memo::Digest row_digests[memo::max_rows],chunks[64],roots[8],memo_key,memo_content;
    __shared__ memo::Record* memo_record;
    __shared__ int memo_hit;
    const int lane=int(threadIdx.x)&31,warp=int(threadIdx.x)>>5;
    const int h0=int(blockIdx.x)*group,h=h0+warp;
    const bool active=warp<group;
    const int kh=h0/(p.heads/p.key_heads),seg=int(blockIdx.y);
    int begin=int(std::int64_t(p.tokens)*seg/p.segments);
    int end=int(std::int64_t(p.tokens)*(seg+1)/p.segments);
    const auto* mask=reinterpret_cast<const __half*>(p.mask);
    // Device visibility index: recompute at each graph replay. Padded
    // context extent and SWA holes do not imply committed payload.
    if(mask){
        if(threadIdx.x==0){first_visible=end;last_visible=begin-1;}
        __syncthreads();
        int lo=end,hi=begin-1;
        for(std::int64_t t=std::int64_t(begin)+threadIdx.x;t<end;t+=blockDim.x){
            if(__half2float(mask[t])!=-CUDART_INF_F){lo=min(lo,int(t));hi=max(hi,int(t));}
        }
        for(int offset=16;offset>0;offset>>=1){
            lo=min(lo,__shfl_down_sync(0xffffffffu,lo,offset));
            hi=max(hi,__shfl_down_sync(0xffffffffu,hi,offset));
        }
        if(lane==0&&hi>=begin){atomicMin(&first_visible,lo);atomicMax(&last_visible,hi);}
        __syncthreads();
        const int original=end-begin;
        begin=first_visible;end=max(begin,last_visible+1);
        if(counters&&threadIdx.x==0&&original>end-begin)
            atomicAdd(&counters->masked_rows,static_cast<unsigned long long>(original-(end-begin)));
    }
    // All-masked segments are the exact zero-mass identity. Do not
    // allocate barrier credits, hash queries, or load K/V for them.
    // Keep the original single-segment sink semantics on the normal path.
    if(end==begin&&p.segments>1){
        if(trace&&threadIdx.x==0&&blockIdx.x==0&&blockIdx.y==0){
            trace->heads=p.heads;trace->key_heads=p.key_heads;trace->width=D;
            trace->segments=p.segments;trace->tokens=p.tokens;
        }
        if(active){
            if(trace&&lane==0){
                auto& sample=trace->samples[std::size_t(h)*memo::trace_segments+seg];
                sample.begin=unsigned(begin);sample.end=unsigned(end);sample.valid=0;
                for(unsigned i=0;i<4;++i)sample.visible[i]=0;
                sample.maximum=-CUDART_INF_F;sample.denominator=0;sample.mass=0;
            }
            auto* state=partial+(std::size_t(h)*p.segments+seg)*(D+2);
            if(lane==0){state[0]=-CUDART_INF_F;state[1]=0;}
            #pragma unroll
            for(int j=0;j<D/32;++j)state[2+j*32+lane]=0;
        }
        return;
    }
    const int tiles=(end-begin)/Tile+((end-begin)%Tile!=0);
    const auto* q=active?reinterpret_cast<const float*>(p.query+std::size_t(h)*p.query_head_stride):nullptr;
    float qr[D/32],o[D/32],m=-CUDART_INF_F,l=0;
    #pragma unroll
    for(int j=0;j<D/32;++j){qr[j]=active?q[j*32+lane]:0.0f;o[j]=0;}
    bool matrix_ok=false;
    if constexpr(Mma){
        static_assert(!Quant,"first MMA route accepts F16 K/V only");
        bool finite=true;
        if(active){
            #pragma unroll
            for(int j=0;j<D/32;++j){
                const float x=qr[j];
                if(!isfinite(x)||fabsf(x)>65504.0f)finite=false;
                const __half high=__float2half_rn(x);
                qhi[warp*D+j*32+lane]=high;
                qlo[warp*D+j*32+lane]=__float2half_rn(x-__half2float(high));
            }
        }
        matrix_ok=__syncthreads_and(finite)!=0;
    }
    // Segment keys include the actual guarded/TMA/MMA decision. The
    // content identity excludes Q but includes native masks and row bits.
    // SHA is evaluated only for bounded nonempty segments; unknown
    // residency keeps the original visible-only access contract.
    if(threadIdx.x==0){memo_record=nullptr;memo_hit=0;}
    __syncthreads();
    const bool can_hash=end>begin&&end-begin<=int(memo::max_rows)&&
        ((table.records&&table.stats&&table.slots)||trace);
    if(can_hash){
        bool hashed=false,reused=false;
        const unsigned tid=threadIdx.x,rows=unsigned(end-begin),row_chunks=(rows+7)/8;
        unsigned hashed_count=0,reused_count=0;
        // Only fully visible binary-mask segments with nonzero exact
        // generation stamps are eligible. Compare EVERY row generation.
        // Segment geometry is part of the identity; any mutation or mask
        // change falls back to the original byte-exact SHA tree.
        auto* cached_segment=(!Quant&&row_cache.segments&&row_cache.generations&&
            unsigned(end)<=row_cache.cells&&blockIdx.x<row_cache.groups&&
            unsigned(seg)<memo::cached_segments)?
            row_cache.segments+std::size_t(blockIdx.x)*memo::cached_segments+seg:nullptr;
        bool cacheable=false,content_hit=false;
        if(cached_segment){
            const auto generation=tid<rows?row_cache.generations[begin+tid]:0;
            const bool visible=tid>=rows||(generation&&(!mask||
                reinterpret_cast<const unsigned short*>(mask)[begin+tid]==0));
            cacheable=__syncthreads_and(visible)!=0;
            const bool matches=tid>=rows||cached_segment->generations[tid]==generation;
            content_hit=__syncthreads_and(cacheable&&cached_segment->begin==unsigned(begin)&&
                cached_segment->end==unsigned(end)&&matches)!=0;
        }
        if(content_hit){
            if(tid==0)memo_content=cached_segment->digest;
            __syncthreads();
        }else{
        if(tid<rows)hashed=memo::cached_row_digest<D,Quant>(p,kh,begin+int(tid),blockIdx.x,row_cache,row_digests[tid],reused);
        hashed_count=__syncthreads_count(hashed);reused_count=__syncthreads_count(reused);
        // Parallel domain-separated SHA tree; every visible bit is still
        // covered, but the serial root folds at most 16 digests.
        if(tid<row_chunks){
            memo::ShaWords leaf;leaf.word(0x52434832u);
            const unsigned n=min(8u,rows-tid*8);leaf.word(n);
            for(unsigned i=0;i<n;++i)leaf.digest(row_digests[tid*8+i]);
            chunks[tid]=leaf.finish();
        }
        __syncthreads();
        if(tid==0){
            memo::ShaWords content;content.word(0x4b565332u);
            content.word(D);content.word(Quant);content.word(unsigned(kh));content.word(unsigned(begin));content.word(unsigned(end));
            for(unsigned i=0;i<row_chunks;++i)content.digest(chunks[i]);
            memo_content=content.finish();
        }
        __syncthreads();
        if(cacheable){
            if(tid<rows)cached_segment->generations[tid]=row_cache.generations[begin+tid];
            if(tid==0){cached_segment->begin=unsigned(begin);cached_segment->end=unsigned(end);cached_segment->digest=memo_content;}
        }
        }
        if(table.stats&&tid==0&&content_hit)atomicAdd(&table.stats->content_digest_hits,1ull);
        if(table.records&&table.stats&&table.slots>=memo::ways){
            const unsigned query_chunks=unsigned(group)*D/32;
            const unsigned query_roots=(query_chunks+7)/8;
            if(!query_scratch){
            if(tid<query_chunks){
                memo::ShaWords leaf;leaf.word(0x51434832u);
                const unsigned head=tid/(D/32),offset=(tid%(D/32))*32;
                const auto* data=reinterpret_cast<const float*>(p.query+std::size_t(h0+head)*p.query_head_stride);
                for(unsigned j=0;j<32;++j)leaf.word(__float_as_uint(data[offset+j]));
                chunks[tid]=leaf.finish();
            }
            __syncthreads();
            if(tid<query_roots){
                memo::ShaWords leaf;leaf.word(0x51525432u);
                const unsigned n=min(8u,query_chunks-tid*8);leaf.word(n);
                for(unsigned j=0;j<n;++j)leaf.digest(chunks[tid*8+j]);
                roots[tid]=leaf.finish();
            }
            __syncthreads();
            }
            if(tid==0){
                memo::ShaWords key;key.word(0x544d4132u);key.digest(memo_content);
                key.word(unsigned(group));key.word(unsigned(h0));key.word(Tile);
                key.word(__float_as_uint(p.scale));key.word(__float_as_uint(p.softcap));
                key.word(Mma);key.word(matrix_ok);
                for(int first=begin;first<end;first+=Tile){
                    const bool full=end-first>=Tile;
                    int visible=full?Tile:0;
                    if(full&&mask){visible=0;for(int i=0;i<Tile;++i)visible+=__half2float(mask[first+i])!=-CUDART_INF_F;}
                    const bool safe=full&&visible>0&&(!kr.bytes||covers(kr,p.k,kh,first,Tile,Row))&&
                        (!vr.bytes||covers(vr,p.v,kh,first,Tile,Row))&&(visible==Tile||(kr.bytes&&vr.bytes));
                    key.word(safe);
                }
                for(unsigned j=0;j<query_roots;++j)key.digest(query_scratch?query_scratch[std::size_t(blockIdx.x)*8+j]:roots[j]);
                memo_key=key.finish();
                atomicAdd(&table.stats->lookups,1ull);
                atomicAdd(&table.stats->hashed_rows,static_cast<unsigned long long>(hashed_count));
                atomicAdd(&table.stats->row_digest_hits,static_cast<unsigned long long>(reused_count));
                auto* base=table.records+memo::bucket(memo_key,table.slots);
                int empty=-1;
                for(unsigned i=0;i<memo::ways;++i){
                    auto* candidate=base+i;
                    cuda::atomic_ref<unsigned,cuda::thread_scope_device> guard(candidate->lock);
                    unsigned expected=0;
                    if(!guard.compare_exchange_strong(expected,1u,cuda::memory_order_acquire,cuda::memory_order_relaxed))continue;
                    if(candidate->valid&&candidate->group==unsigned(group)&&candidate->width==D&&memo::equal(candidate->key,memo_key)){
                        memo_record=candidate;memo_hit=1;atomicAdd(&table.stats->hits,1ull);break;
                    }
                    if(!candidate->valid&&empty<0)empty=int(i);
                    guard.store(0u,cuda::memory_order_release);
                }
                if(!memo_record){
                    auto* candidate=base+(empty>=0?unsigned(empty):memo_key.words[1]%memo::ways);
                    cuda::atomic_ref<unsigned,cuda::thread_scope_device> guard(candidate->lock);
                    unsigned expected=0;
                    if(guard.compare_exchange_strong(expected,1u,cuda::memory_order_acquire,cuda::memory_order_relaxed)){
                        memo_record=candidate;
                        memo_hit=candidate->valid&&candidate->group==unsigned(group)&&candidate->width==D&&memo::equal(candidate->key,memo_key);
                        if(memo_hit)atomicAdd(&table.stats->hits,1ull);
                    }else atomicAdd(&table.stats->contended,1ull);
                }
            }
            __syncthreads();
        }
    }
    if(memo_hit){
        if(active){
            const auto* state=memo_record->state[warp];m=state[0];l=state[1];
            #pragma unroll
            for(int j=0;j<D/32;++j)o[j]=state[2+j*32+lane];
        }
        __syncthreads();
        if(threadIdx.x==0){cuda::atomic_ref<unsigned,cuda::thread_scope_device>(memo_record->lock).store(0u,cuda::memory_order_release);}
    }else{
    if(threadIdx.x==0){
        init(&ready[0],1);init(&ready[1],1);
        // Each of four warps contributes one arrival after its last read.
        init(&retired[0],4);init(&retired[1],4);
        if constexpr(Mma){init(&scored[0],1);init(&scored[1],1);}
        ptx::fence_proxy_async(ptx::space_shared);
    }
    __syncthreads();
    if(threadIdx.x==0){
        if(tiles>0)supply<D,Quant,Tile>(p,maps.keys,maps.values,khf,vhf,kh,begin,end,keys[0],values[0],ready[0],bulk[0],counters,kr,vr);
        if(tiles>1)supply<D,Quant,Tile>(p,maps.keys,maps.values,khf,vhf,kh,begin+Tile,end,keys[1],values[1],ready[1],bulk[1],counters,kr,vr);
    }
    for(int t=0;t<tiles;++t){
        const int slot=t&1,phase=(t>>1)&1,first=begin+t*Tile;
        while(!ptx::mbarrier_try_wait_parity(ptx::sem_acquire,ptx::scope_cta,
                cuda::device::barrier_native_handle(ready[slot]),phase)){}
        const bool cached=bulk[slot]!=0;
        const bool use_mma=Mma&&matrix_ok&&cached;
        if constexpr(Mma){
            // The scoring warp publishes only this slot. Other warps need
            // not wait for an unrelated warp's completion on the next slot.
            if(warp==0){
                if(use_mma){
                    mma_scores<D,Tile>(keys[slot],qhi,qlo,group,lane,matrix_scores[slot]);
                    if(counters&&lane==0)atomicAdd(&counters->mma,1ull);
                }
                __syncwarp();
                if(lane==0)(void)scored[slot].arrive();
            }
            while(!ptx::mbarrier_try_wait_parity(ptx::sem_acquire,ptx::scope_cta,
                cuda::device::barrier_native_handle(scored[slot]),phase)){}
        }
        if(active){
            float score=-CUDART_INF_F;
            if(use_mma){
                if(lane<Tile){
                    const float dot=matrix_scores[slot][warp*Tile+lane];
                    const float bias=mask?__half2float(mask[first+lane]):0.0f;
                    // Masked committed rows may contain arbitrary data,
                    // including NaNs. Never combine their dot with -inf.
                    if(bias!=-CUDART_INF_F)
                        score=(p.softcap>0?p.softcap*tanhf(dot*(p.scale/p.softcap)):dot*p.scale)+bias;
                }
            }else {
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
        // Warp retirement is independent of the other slot. The warp
        // barrier orders every lane's final shared read before lane zero
        // releases its credit. Only the producer waits for all four credits.
        __syncwarp();
        if(lane==0)(void)retired[slot].arrive();
        if(threadIdx.x==0&&t+2<tiles){
            while(!ptx::mbarrier_try_wait_parity(ptx::sem_acquire,ptx::scope_cta,
                cuda::device::barrier_native_handle(retired[slot]),phase)){}
            supply<D,Quant,Tile>(p,maps.keys,maps.values,khf,vhf,kh,first+2*Tile,end,
                keys[slot],values[slot],ready[slot],bulk[slot],counters,kr,vr);
        }
    }
    // One final CTA barrier ensures all slots/credits are retired before
    // invalidating the mbarriers. No block-wide barrier in the tile loop.
    __syncthreads();
    if(threadIdx.x==0){
        ready[0].~Barrier();ready[1].~Barrier();
        retired[0].~Barrier();retired[1].~Barrier();
        if constexpr(Mma){scored[0].~Barrier();scored[1].~Barrier();}
    }
    if(memo_record){
        // The lock is owned for this miss until every output lane has
        // published. A racing CTA computes independently, never waits.
        if(active){
            auto* state=memo_record->state[warp];
            if(lane==0){state[0]=m;state[1]=l;}
            #pragma unroll
            for(int j=0;j<D/32;++j)state[2+j*32+lane]=o[j];
            __threadfence();
        }
        __syncthreads();
        if(threadIdx.x==0){
            memo_record->key=memo_key;memo_record->content=memo_content;
            memo_record->width=D;memo_record->group=group;memo_record->valid=1;memo_record->dirty=1;
            cuda::atomic_ref<unsigned,cuda::thread_scope_device>(memo_record->lock).store(0u,cuda::memory_order_release);
            atomicAdd(&table.stats->stores,1ull);
        }
    }
    }
    if(trace&&threadIdx.x==0&&blockIdx.x==0&&blockIdx.y==0){
        trace->heads=p.heads;trace->key_heads=p.key_heads;trace->width=D;
        trace->segments=p.segments;trace->tokens=p.tokens;
    }
    if(!active)return;
    if(trace&&lane==0){
        auto& s=trace->samples[std::size_t(h)*memo::trace_segments+seg];
        s.begin=unsigned(begin);s.end=unsigned(end);s.valid=can_hash&&!Quant;
        for(unsigned i=0;i<4;++i)s.visible[i]=0;
        if(s.valid){
            for(int token=begin;token<end;++token){
                const unsigned bits=mask?reinterpret_cast<const unsigned short*>(mask)[token]:0u;
                // The first canonical binding supports exact binary mask
                // geometry. Nonbinary bias remains numerically evaluated.
                if(bits!=0&&bits!=0xfc00u){s.valid=0;break;}
                if(bits==0)s.visible[(token-begin)/32]|=1u<<((token-begin)%32);
            }
            s.content=memo_content;
        }
        s.maximum=m;s.denominator=l;s.mass=0;
        if(p.segments==1&&s.valid&&l>0&&isfinite(l)&&isfinite(m)){
            float total=l,maximum=m;
            if(p.sinks&&p.sinks[h]!=-CUDART_INF_F){
                float next,aa,bb;coefficients(m,l,p.sinks[h],1.0f,next,aa,bb);
                total=aa*l+bb;maximum=next;
            }
            s.mass=l*expf(m-maximum)/total;
        }
    }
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
    (void)p;(void)maps;(void)khf;(void)vhf;(void)group;(void)partial;(void)counters;(void)kr;(void)vr;(void)table;(void)trace;(void)row_cache;(void)query_scratch;
    asm volatile("trap;");
#endif
}
// The numerical merge is unchanged. Read its actual partial states and
// derive normalized mass independently, including any attention sink.
static __global__ void trace_mass(Params p,const float* partial,memo::Trace* trace){
    const int h=int(blockIdx.x),seg=int(threadIdx.x);
    float maximum=-CUDART_INF_F,mass=0;
    for(int i=0;i<p.segments;++i){
        const auto* s=partial+(std::size_t(h)*p.segments+i)*(p.dv+2);
        if(s[1]==0)continue;
        float next,a,b;coefficients(maximum,mass,s[0],s[1],next,a,b);
        mass=a*mass+b*s[1];maximum=next;
    }
    if(p.sinks&&p.sinks[h]!=-CUDART_INF_F){
        float next,a,b;coefficients(maximum,mass,p.sinks[h],1.0f,next,a,b);
        mass=a*mass+b;maximum=next;
    }
    if(seg<p.segments){
        auto& s=trace->samples[std::size_t(h)*memo::trace_segments+seg];
        if(s.valid&&mass>0&&isfinite(mass)&&isfinite(maximum)&&s.denominator>0)
            s.mass=s.denominator*expf(s.maximum-maximum)/mass;
    }
}
template<int D,bool Quant,int Tile,bool Mma=false>
inline cudaError_t launch_width(const Params& p,const Plan& plan,float* partial,cudaStream_t stream,Counters* counters,memo::Table table,memo::Trace* trace,memo::RowCache row_cache,memo::Digest* query_scratch){
    if(query_scratch&&table.records&&table.stats&&table.slots>=memo::ways){
        prepare_query_roots<D><<<p.heads/plan.group,64,0,stream>>>(p,plan.group,query_scratch);
        const auto status=cudaGetLastError();if(status!=cudaSuccess)return status;
    }else query_scratch=nullptr;
    TensorMapPair maps{};
    std::memcpy(maps.keys,&plan.keys,sizeof(plan.keys));
    std::memcpy(maps.values,&plan.values,sizeof(plan.values));
    evaluate<D,Quant,Tile,Mma><<<dim3(p.heads/plan.group,p.segments),128,0,stream>>>(maps,p,
        plan.key_head_first,plan.value_head_first,plan.group,partial,counters,plan.key_residency,plan.value_residency,table,trace,row_cache,query_scratch);
    auto rc=cudaGetLastError();
    if(rc!=cudaSuccess||p.segments==1)return rc;
    merge<D><<<p.heads,32,0,stream>>>(p,partial);
    rc=cudaGetLastError();
    if(rc==cudaSuccess&&trace){trace_mass<<<p.heads,memo::trace_segments,0,stream>>>(p,partial,trace);rc=cudaGetLastError();}
    return rc;
}
} // detail
inline MapStats map_stats(){return detail::directory().stats;}
// Plan is prepared before any kernel submission. No fallback after launch.
inline bool prepare(const Params& p,Plan& plan,bool mma=false){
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
    next.mma=mma&&!quant;
    const auto key=[&](const View& v){return detail::MapKey{v.data,v.token_stride,v.head_stride,device,p.tokens,p.key_heads,row,next.tile};};
    if(!detail::encode(key(p.k),next.keys,next.key_head_first)||
       !detail::encode(key(p.v),next.values,next.value_head_first))return false;
    plan=next;return true;
}
inline cudaError_t launch(const Params& p,const Plan& plan,float* partial,cudaStream_t stream,Counters* counters=nullptr,memo::Table table={},memo::Trace* trace=nullptr,memo::RowCache row_cache={},memo::Digest* query_scratch=nullptr){
    if(p.heads>int(memo::trace_heads)||p.segments>int(memo::trace_segments))trace=nullptr;
    if(!valid(p,partial)||p.dk!=p.dv||plan.group<=0||p.heads%plan.group||
       (p.heads/p.key_heads)%plan.group||p.mask_heads!=1)return cudaErrorInvalidValue;
    if(p.k.format==Format::q8_0&&p.v.format==Format::q8_0&&plan.tile==16){
        if(p.dk==256)return detail::launch_width<256,true,16>(p,plan,partial,stream,counters,table,trace,row_cache,query_scratch);
        if(p.dk==512)return detail::launch_width<512,true,16>(p,plan,partial,stream,counters,table,trace,row_cache,query_scratch);
    }
    if(p.k.format==Format::f16&&p.v.format==Format::f16){
        if(plan.mma){
            if(plan.tile==16){
                if(p.dk==64)return detail::launch_width<64,false,16,true>(p,plan,partial,stream,counters,table,trace,row_cache,query_scratch);
                if(p.dk==128)return detail::launch_width<128,false,16,true>(p,plan,partial,stream,counters,table,trace,row_cache,query_scratch);
                if(p.dk==256)return detail::launch_width<256,false,16,true>(p,plan,partial,stream,counters,table,trace,row_cache,query_scratch);
            }
            if(p.dk==512&&plan.tile==8)return detail::launch_width<512,false,8,true>(p,plan,partial,stream,counters,table,trace,row_cache,query_scratch);
        }
        if(plan.tile==16){
            if(p.dk==64)return detail::launch_width<64,false,16>(p,plan,partial,stream,counters,table,trace,row_cache,query_scratch);
            if(p.dk==128)return detail::launch_width<128,false,16>(p,plan,partial,stream,counters,table,trace,row_cache,query_scratch);
            if(p.dk==256)return detail::launch_width<256,false,16>(p,plan,partial,stream,counters,table,trace,row_cache,query_scratch);
        }
        if(p.dk==512&&plan.tile==8)return detail::launch_width<512,false,8>(p,plan,partial,stream,counters,table,trace,row_cache,query_scratch);
    }
    return cudaErrorInvalidValue;
}
} // roots::rax2::kv_mesh::tma
