#include "roots-rax-greedy.h"
#include <climits>
static thread_local bool roots_greedy_enabled=false,roots_greedy_compact=false;
extern "C" bool roots_rax_greedy_set(bool enabled) noexcept {
    const bool old=roots_greedy_enabled;roots_greedy_enabled=enabled;roots_greedy_compact=false;return old;
}
extern "C" bool roots_rax_greedy_compact_result() noexcept{return roots_greedy_compact;}
namespace {
struct RootsGreedyPartial {unsigned key,id,bad;};
static __device__ __forceinline__ RootsGreedyPartial roots_greedy_merge(RootsGreedyPartial a,RootsGreedyPartial b){
    const unsigned bad=a.bad|b.bad;
    if(b.key>a.key||(b.key==a.key&&b.id<a.id))a=b;
    a.bad=bad;return a;
}
static __device__ __forceinline__ RootsGreedyPartial roots_greedy_block(RootsGreedyPartial a){
    const unsigned lane=threadIdx.x&31u,warp=threadIdx.x>>5;
    for(unsigned step=16;step;step>>=1){
        RootsGreedyPartial b{__shfl_down_sync(0xffffffffu,a.key,step),
            __shfl_down_sync(0xffffffffu,a.id,step),__shfl_down_sync(0xffffffffu,a.bad,step)};
        a=roots_greedy_merge(a,b);
    }
    __shared__ RootsGreedyPartial partial[8];
    if(!lane)partial[warp]=a;
    __syncthreads();
    if(!warp){
        a=lane<8?partial[lane]:RootsGreedyPartial{0,UINT_MAX,0};
        for(unsigned step=16;step;step>>=1){
            RootsGreedyPartial b{__shfl_down_sync(0xffffffffu,a.key,step),
                __shfl_down_sync(0xffffffffu,a.id,step),__shfl_down_sync(0xffffffffu,a.bad,step)};
            a=roots_greedy_merge(a,b);
        }
    }
    return a;
}
static __global__ void roots_greedy_stage(const float* x,unsigned n,RootsGreedyPartial* out){
    RootsGreedyPartial a{0,UINT_MAX,0};
    for(unsigned i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x){
        unsigned bits=__float_as_uint(x[i]);
        if((bits&0x7f800000u)==0x7f800000u){a.bad=1;continue;}
        // Integer ordering preserves even subnormals, independent of
        // CUDA FTZ/fast-math flags. Normalize both signed zeros to zero.
        if(!(bits&0x7fffffffu))bits=0;
        const unsigned key=bits&0x80000000u?~bits:bits^0x80000000u;
        a=roots_greedy_merge(a,{key,i,0});
    }
    a=roots_greedy_block(a);if(!threadIdx.x)out[blockIdx.x]=a;
}
static __global__ void roots_greedy_finish(const RootsGreedyPartial* in,unsigned n,int* result){
    auto a=threadIdx.x<n?in[threadIdx.x]:RootsGreedyPartial{0,UINT_MAX,0};
    a=roots_greedy_block(a);
    if(!threadIdx.x)*result=a.bad||a.id==UINT_MAX?-1:int(a.id);
}
}
extern "C" bool roots_rax_greedy_submit(ggml_backend_t backend,const ggml_tensor* logits,
    float* host_output,int outputs,std::int64_t vocab){
    roots_greedy_compact=false;
    if(!roots_greedy_enabled||!backend||!logits||!host_output||outputs!=1||
        vocab<=0||vocab>INT_MAX||logits->type!=GGML_TYPE_F32||logits->ne[0]!=vocab||
        ggml_nelements(logits)!=vocab||!ggml_is_contiguous(logits)||!ggml_backend_is_cuda(backend))return false;
    auto& ctx=*static_cast<ggml_backend_cuda_context*>(backend->context);
    auto* buffer=logits->view_src?logits->view_src->buffer:logits->buffer;
    if(!buffer||buffer->buft!=ggml_backend_cuda_buffer_type(ctx.device)||!logits->data)return false;
    ggml_cuda_set_device(ctx.device);
    constexpr unsigned blocks=128;
    ggml_cuda_pool_alloc<RootsGreedyPartial> partial(ctx.pool());partial.alloc(blocks);
    ggml_cuda_pool_alloc<int> token(ctx.pool());token.alloc(1);
    const auto stream=ctx.stream();
    roots_greedy_stage<<<blocks,256,0,stream>>>(static_cast<const float*>(logits->data),unsigned(vocab),partial.get());
    CUDA_CHECK(cudaGetLastError());
    roots_greedy_finish<<<1,256,0,stream>>>(partial.get(),blocks,token.get());
    CUDA_CHECK(cudaGetLastError());
    static_assert(sizeof(int)==sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(host_output,token.get(),sizeof(int),cudaMemcpyDeviceToHost,stream));
    roots_greedy_compact=true;return true;
}
