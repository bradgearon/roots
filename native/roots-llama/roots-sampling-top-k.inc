// Exact deterministic large-vocabulary single-row selector.
// Each CTA sorts a 1024-element tile, retaining only k keys. Repeated
// reduction of candidates is exact: a local loser cannot be a global winner.
#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cub/block/block_radix_sort.cuh>
namespace roots_sampling_cuda {
using Key=unsigned long long;
constexpr unsigned threads=256,items=4,tile=threads*items;
static __device__ __forceinline__ Key key(float value,unsigned id){
    unsigned bits=__float_as_uint(value);
    if((bits&0x7fffffffu)==0)bits=0; // numeric +/-0 tie
    // Preserve CPU's nonfinite rejection: any exceptional input is
    // ranked ahead of valid logits and rejected by RequestSampler.
    const unsigned order=(bits&0x7f800000u)==0x7f800000u?0xffffffffu:
        (bits^(bits&0x80000000u?0xffffffffu:0x80000000u));
    return (Key(order)<<32)|Key(~id);
}
template<bool First,bool Last>
static __global__ void select(const float* logits,const Key* in,Key* out,int* ids,
        unsigned n,unsigned k){
    using Sort=cub::BlockRadixSort<Key,threads,items>;
    __shared__ typename Sort::TempStorage scratch;
    Key keys[items];
    const unsigned base=blockIdx.x*tile+threadIdx.x*items;
    #pragma unroll
    for(unsigned j=0;j<items;++j){
        const unsigned i=base+j;
        keys[j]=i<n?(First?key(logits[i],i):in[i]):Key(0);
    }
    Sort(scratch).SortDescending(keys);
    #pragma unroll
    for(unsigned j=0;j<items;++j){
        const unsigned at=threadIdx.x*items+j;
        if(at<k){
            if constexpr(Last)ids[at]=int(~unsigned(keys[j]));
            else out[blockIdx.x*k+at]=keys[j];
        }
    }
}
static bool submit(ggml_backend_cuda_context& ctx,ggml_tensor* dst){
    const auto* src=dst->src[0];
    if(!src||std::strcmp(dst->name,"top_k")||src->type!=GGML_TYPE_F32||
        dst->type!=GGML_TYPE_I32||!ggml_is_contiguous(src)||!ggml_is_contiguous(dst)||
        src->ne[1]!=1||src->ne[2]!=1||src->ne[3]!=1||
        dst->ne[1]!=1||dst->ne[2]!=1||dst->ne[3]!=1||
        src->ne[0]<32768||src->ne[0]>1048576||dst->ne[0]<1||dst->ne[0]>64||
        !src->data||!dst->data)return false;
    const auto* setting=std::getenv("ROOTS_RAX_FAST_TOP_K");
    if(setting&&std::strcmp(setting,"0")==0)return false;
    const unsigned n=unsigned(src->ne[0]),k=unsigned(dst->ne[0]);
    const unsigned blocks=(n+tile-1)/tile;
    ggml_cuda_pool_alloc<Key> first(ctx.pool()),second(ctx.pool());
    first.alloc(std::size_t(blocks)*k);
    const auto next_blocks=(blocks*k+tile-1)/tile;
    if(next_blocks>1)second.alloc(std::size_t(next_blocks)*k);
    auto stream=ctx.stream();
    select<true,false><<<blocks,threads,0,stream>>>(static_cast<const float*>(src->data),
        nullptr,first.get(),nullptr,n,k);
    CUDA_CHECK(cudaPeekAtLastError());
    unsigned remaining=blocks*k;Key* input=first.get();Key* output=second.get();
    while(remaining>tile){
        const unsigned groups=(remaining+tile-1)/tile;
        select<false,false><<<groups,threads,0,stream>>>(nullptr,input,output,nullptr,remaining,k);
        CUDA_CHECK(cudaPeekAtLastError());
        remaining=groups*k;auto* tmp=input;input=output;output=tmp;
    }
    select<false,true><<<1,threads,0,stream>>>(nullptr,input,nullptr,
        static_cast<int*>(dst->data),remaining,k);
    CUDA_CHECK(cudaPeekAtLastError());
    return true;
}
}
#endif
