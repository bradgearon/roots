// Roots-owned CUDA backend for original packed Prism tensors.
// Included in the generated MMVQ TU after roots-stock-memo.inc.
// No Prism engine dependency; uses GGML's stream, pool and tensor graph.
namespace roots_prism_cuda {
struct Activation { int q[8]; float d; };
static_assert(sizeof(Activation)==36,"Prism activation layout");

__device__ __forceinline__ int code(const uint8_t* p,unsigned type,unsigned j) {
    if(type==142) return int((p[2+j/4]>>(2*(j%4)))&3)-1;
    unsigned b,d;
    if(j<80){b=j%16;d=j/16;}
    else if(j<120){b=16+(j-80)%8;d=(j-80)/8;}
    else{b=24+(j-120)%2;d=(j-120)/2;}
    const unsigned power=d==0?1:d==1?3:d==2?9:d==3?27:81;
    return int((unsigned(uint8_t(p[b]*power))*3)>>8)-1;
}
__device__ __forceinline__ float scale(const uint8_t* p,unsigned type) {
    const auto* q=p+(type==143?26:0);
    return __half2float(__ushort_as_half(uint16_t(q[0])|(uint16_t(q[1])<<8)));
}
template<unsigned Type>
__device__ __forceinline__ int code4(const uint8_t* p,unsigned j) {
    unsigned q;
    if constexpr(Type==142) {
        const unsigned b=p[2+j/4];
        q=(b&3)|((b&12)<<6)|((b&48)<<12)|((b&192)<<18);
    } else {
        if(j>=120) {
            q=0;
            for(unsigned k=0;k<4;++k) q|=unsigned(code(p,Type,j+k)+1)<<(8*k);
        } else {
            // Four trit lanes in parallel; modulo-256 multiply in two
            // independent 16-bit lanes, then high byte of 3*value.
            const unsigned b=j<80?j%16:16+(j-80)%8;
            const unsigned d=j<80?j/16:(j-80)/8;
            const unsigned power=d==0?1:d==1?3:d==2?9:d==3?27:81;
            // PTQ block size 28 and b divisible by four.
            const unsigned raw=*reinterpret_cast<const unsigned*>(p+b);
            constexpr unsigned mask=0x00ff00ffu;
            const unsigned lo=((raw&mask)*power)&mask;
            const unsigned hi=(((raw>>8)&mask)*power)&mask;
            q=(((lo*3)>>8)&mask)|((((hi*3)>>8)&mask)<<8);
        }
    }
    return int(__vsub4(q,0x01010101u));
}

static __device__ __forceinline__ void pack_lane(float v,Activation& dst,int lane) {
    float m=fabsf(v);
    for(int d=16;d;d>>=1)m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,d));
    const float d=m/127.f;
    const float scaled=m>0?v*(127.f/m):0.f;
    const int i=max(-127,min(127,__float2int_rn(scaled)));
    const unsigned b=unsigned(i)&255u;
    const unsigned b1=__shfl_xor_sync(0xffffffffu,b,1);
    const unsigned b2=__shfl_xor_sync(0xffffffffu,b,2);
    const unsigned b3=__shfl_xor_sync(0xffffffffu,b,3);
    if((lane&3)==0)dst.q[lane/4]=int(b|(b1<<8)|(b2<<16)|(b3<<24));
    if(!lane)dst.d=d;
}
static __global__ void pack(const float* x,Activation* a,int groups,int columns,const uint32_t* hit) {
    if(hit&&hit[0])return;
    const int lane=threadIdx.x&31,group=blockIdx.x*4+(threadIdx.x>>5),col=blockIdx.y;
    if(group>=groups||col>=columns)return;
    pack_lane(x[(size_t(col)*groups+group)*32+lane],a[size_t(col)*groups+group],lane);
}
// Same butterfly ordering and pre-scaling as the pinned CUDA FWHT.
// Also materialize the float output for other graph consumers and exact memo keys.
template<int N>
static __global__ void fwht_pack(const float* x,float* y,Activation* a,int64_t count,float norm) {
    const int lane=threadIdx.x&31;
    const int64_t row=int64_t(blockIdx.x)*4+(threadIdx.x>>5);
    if(row>=count)return;
    constexpr int L=N/32;
    float reg[L];
#pragma unroll
    for(int i=0;i<L;++i)reg[i]=x[row*N+i*32+lane]*norm;
#pragma unroll
    for(int h=1;h<32;h*=2){
#pragma unroll
        for(int i=0;i<L;++i){
            float v=reg[i],other=__shfl_xor_sync(0xffffffffu,v,h);
            reg[i]=(lane&h)?other-v:v+other;
        }
    }
#pragma unroll
    for(int step=1;step<L;step*=2){
#pragma unroll
        for(int j=0;j<L;j+=2*step){
#pragma unroll
            for(int k=0;k<step;++k){
                float u=reg[j+k],v=reg[j+k+step];
                reg[j+k]=u+v;reg[j+k+step]=u-v;
            }
        }
    }
#pragma unroll
    for(int i=0;i<L;++i){
        y[row*N+i*32+lane]=reg[i];
        pack_lane(reg[i],a[row*L+i],lane);
    }
}
static __device__ __forceinline__ void prefetch_next(const uint8_t* next,size_t size) {
#if __CUDA_ARCH__ >= 700
    // One bounded 128-byte-strided prefix, no global synchronization.
    const size_t line=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(next&&blockIdx.y==0&&line<size/128)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(next+line*128));
#endif
}

// Exact partial keys deliberately exclude scales: identical signed Q8
// bytes have identical integer dots even when the activation scale changes.
// All accesses are ordered on the projection's CUDA stream.
static __global__ void partial_lookup(const Activation* a,roots_prism_partial_view p,const uint32_t* full_hit) {
    const unsigned b=blockIdx.x,lane=threadIdx.x;
    if(full_hit&&full_hit[0])return;
    if(p.enabled&&!*p.enabled){if(!lane){p.state[b*2]=UINT32_MAX;p.state[b*2+1]=0;}return;}
    const uint32_t q=uint32_t(a[b*4+lane/8].q[lane%8]);
    unsigned selected=p.slots,empty=p.slots;
    for(unsigned s=0;s<p.slots;++s){
        const auto i=b*p.slots+s;
        if(!p.valid[i]){if(empty==p.slots)empty=s;continue;}
        if(__all_sync(0xffffffffu,p.keys[size_t(i)*32+lane]==q)){selected=s;break;}
    }
    const bool hit=selected<p.slots;
    if(!hit){
        unsigned hash=q*(lane+1u);
        for(int d=16;d;d>>=1)hash^=__shfl_xor_sync(0xffffffffu,hash,d);
        selected=empty<p.slots?empty:hash%p.slots;
        const auto i=b*p.slots+selected;
        p.keys[size_t(i)*32+lane]=q;
        // No subsequent lookup can observe this key until the ordered
        // projection has populated every output row.
        if(!lane)p.valid[i]=1;
    }
    if(!lane){
        p.state[b*2]=selected;p.state[b*2+1]=hit;
        atomicAdd(reinterpret_cast<unsigned long long*>(p.counters),1ull);
        if(hit)atomicAdd(reinterpret_cast<unsigned long long*>(p.counters+1),1ull);
    }
}
template<unsigned Type,int Tile=1,bool Partial=false>
static __global__ void project(const uint8_t* weights,const Activation* a,float* y,
                               int blocks,int rows,int columns,const uint32_t* hit,
                               const uint8_t* next,size_t next_bytes,roots_prism_partial_view partial) {
    prefetch_next(next,next_bytes);
    if(hit&&hit[0])return;
    const int lane=threadIdx.x&31;
    const int row=blockIdx.x*4+(threadIdx.x>>5),col=blockIdx.y*Tile;
    if(row>=rows||col>=columns)return;
    constexpr int bytes=Type==143?28:34;
    const auto* w=weights+size_t(row)*blocks*bytes;
    float result[Tile]={};
    // Keep each K block and its decoded codes resident across a small
    // token tile. Each output keeps the original accumulation order.
    for(int b=lane;b<blocks;b+=32) {
        const auto* p=w+size_t(b)*bytes;
        float sum[Tile]={};
        int16_t* cached=nullptr;bool partial_hit=false;
        if constexpr(Partial){
            if(unsigned(b)<partial.blocks){
                const auto s=partial.state[b*2];
                if(s<partial.slots){
                    cached=partial.dots+((size_t(b)*partial.slots+s)*rows+row)*4;
                    partial_hit=partial.state[b*2+1]!=0;
                }
            }
        }
#pragma unroll
        for(unsigned g=0;g<4;++g) {
            int dot[Tile]={};
            if constexpr(Partial){if(partial_hit)dot[0]=cached[g];}
            if(!partial_hit){
#pragma unroll
            for(unsigned j=0;j<8;++j) {
                const int u=code4<Type>(p,g*32+j*4);
#pragma unroll
                for(int t=0;t<Tile;++t)if(col+t<columns){
                    const auto& x=a[(size_t(col+t)*blocks+b)*4+g];
                    const int v=x.q[j];
#if __CUDA_ARCH__ >= 610
                    dot[t]=__dp4a(u,v,dot[t]);
#else
                    for(unsigned k=0;k<4;++k)
                        dot[t]+=int(int8_t(unsigned(u)>>(8*k)))*int(int8_t(unsigned(v)>>(8*k)));
#endif
                }
            }
            if constexpr(Partial){if(cached)cached[g]=int16_t(dot[0]);}
            }
#pragma unroll
            for(int t=0;t<Tile;++t)if(col+t<columns)
                sum[t]=fmaf(float(dot[t]),a[(size_t(col+t)*blocks+b)*4+g].d,sum[t]);
        }
        const float d=scale(p,Type);
#pragma unroll
        for(int t=0;t<Tile;++t)result[t]=fmaf(d,sum[t],result[t]);
    }
#pragma unroll
    for(int t=0;t<Tile;++t){
        for(int d=16;d;d>>=1)result[t]+=__shfl_down_sync(0xffffffffu,result[t],d);
        if(!lane&&col+t<columns)y[size_t(col+t)*rows+row]=result[t];
    }
}

template<unsigned Type>
static __global__ void rows(const uint8_t* w,const int32_t* ids,float* y,int blocks,int nr,int count) {
    const size_t t=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const size_t width=size_t(blocks)*128;
    if(t>=width*count)return;
    const int id=ids[t/width];
    if(id<0||id>=nr){y[t]=0.f;return;}
    const unsigned j=unsigned(t%width);
    constexpr int bytes=Type==143?28:34;
    const auto* p=w+(size_t(id)*blocks+j/128)*bytes;
    y[t]=scale(p,Type)*code(p,Type,j%128);
}
} // namespace roots_prism_cuda
#include "fwht.cuh"
#include <cmath>
#include <cstdlib>
#include <cstring>

bool roots_prism_matrix_shape(const ggml_tensor* w,const ggml_tensor* x,const ggml_tensor* y) {
    return roots_stock_prism_type(w->type)&&w->ne[0]>0&&w->ne[0]%128==0&&
        w->ne[0]<=INT_MAX&&w->ne[1]>0&&w->ne[1]<=INT_MAX/4&&
        w->ne[2]==1&&w->ne[3]==1&&x->type==GGML_TYPE_F32&&y->type==GGML_TYPE_F32&&
        x->ne[0]==w->ne[0]&&y->ne[0]==w->ne[1]&&x->ne[1]==y->ne[1]&&
        x->ne[1]>0&&x->ne[1]<=65535&&x->ne[2]==1&&x->ne[3]==1&&y->ne[2]==1&&y->ne[3]==1&&
        ggml_is_contiguous(w)&&ggml_is_contiguous(x)&&ggml_is_contiguous(y);
}

static bool roots_prism_flag(const char* name,bool fallback) {
    const char* v=std::getenv(name);return v?std::strcmp(v,"1")==0:fallback;
}
static void roots_prism_project_prepared(ggml_backend_cuda_context& ctx,const ggml_tensor* w,
    const ggml_tensor* x,ggml_tensor* y,const roots_prism_cuda::Activation* a,
    roots_stock_memo_binding binding,const ggml_tensor* next) {
    const int blocks=int(w->ne[0]/128),nr=int(w->ne[1]),nc=int(x->ne[1]);
    const auto* hit=binding.id?binding.view.state:nullptr;
    const auto* prefetch=next?static_cast<const uint8_t*>(next->data):nullptr;
    const size_t prefetch_bytes=next?std::min<size_t>(ggml_nbytes(next),256*1024):0;
    const bool tiled=nc>1&&roots_prism_flag("ROOTS_RAX_PRISM_TILED",true);
    const auto stream=ctx.stream();
    const auto* weights=static_cast<const uint8_t*>(w->data);
    auto* out=static_cast<float*>(y->data);
    if(nc==1&&binding.id&&binding.partial.blocks){
        auto p=binding.partial;
        roots_prism_cuda::partial_lookup<<<p.blocks,32,0,stream>>>(a,p,hit);
        CUDA_CHECK(cudaPeekAtLastError());
        const dim3 grid((nr+3)/4,1);
        if(unsigned(w->type)==143)
            roots_prism_cuda::project<143,1,true><<<grid,128,0,stream>>>(weights,a,out,blocks,nr,nc,hit,prefetch,prefetch_bytes,p);
        else
            roots_prism_cuda::project<142,1,true><<<grid,128,0,stream>>>(weights,a,out,blocks,nr,nc,hit,prefetch,prefetch_bytes,p);
    }else if(tiled){
        const dim3 grid((nr+3)/4,(nc+1)/2);
        if(unsigned(w->type)==143)
            roots_prism_cuda::project<143,2><<<grid,128,0,stream>>>(weights,a,out,blocks,nr,nc,hit,prefetch,prefetch_bytes,roots_prism_partial_view{});
        else
            roots_prism_cuda::project<142,2><<<grid,128,0,stream>>>(weights,a,out,blocks,nr,nc,hit,prefetch,prefetch_bytes,roots_prism_partial_view{});
    }else{
        const dim3 grid((nr+3)/4,nc);
        if(unsigned(w->type)==143)
            roots_prism_cuda::project<143><<<grid,128,0,stream>>>(weights,a,out,blocks,nr,nc,hit,prefetch,prefetch_bytes,roots_prism_partial_view{});
        else
            roots_prism_cuda::project<142><<<grid,128,0,stream>>>(weights,a,out,blocks,nr,nc,hit,prefetch,prefetch_bytes,roots_prism_partial_view{});
    }
    CUDA_CHECK(cudaPeekAtLastError());
    roots_stock_memo_finish(binding,x,y,stream);
}

bool roots_prism_mul_mat(ggml_backend_cuda_context& ctx,const ggml_tensor* w,const ggml_tensor* x,ggml_tensor* y) {
    if(!roots_prism_matrix_shape(w,x,y))return false;
    const int blocks=int(w->ne[0]/128),nc=int(x->ne[1]);
    const auto binding=roots_stock_memo_begin(ctx,w,x,nullptr,y,false);
    const auto* hit=binding.id?binding.view.state:nullptr;
    ggml_cuda_pool_alloc<roots_prism_cuda::Activation> activation(ctx.pool());
    auto* a=activation.alloc(size_t(blocks)*4*nc);
    roots_prism_cuda::pack<<<dim3(blocks,nc),128,0,ctx.stream()>>>(static_cast<const float*>(x->data),a,blocks*4,nc,hit);
    CUDA_CHECK(cudaPeekAtLastError());
    roots_prism_project_prepared(ctx,w,x,y,a,binding,nullptr);
    return true;
}

// Claim only a contiguous, serial run of independent projections whose
// input storage and geometry match. No pointer-keyed cache across graph
// nodes/steps, and no skipped producer or unmaterialized graph result.
int roots_prism_try_group(ggml_backend_cuda_context& ctx,ggml_tensor* const* nodes,int count) {
    if(count<2||ctx.curr_stream_no!=0||!roots_prism_flag("ROOTS_RAX_PRISM_SHARED_PREP",true))return 0;
    auto* first=nodes[0];
    if(first->op!=GGML_OP_MUL_MAT||!(first->flags&GGML_TENSOR_FLAG_COMPUTE)||!first->src[0]||!first->src[1])return 0;
    const auto bt=ggml_backend_cuda_buffer_type(ctx.device);
    auto resident=[&](const ggml_tensor* t){return t&&t->data&&t->buffer&&ggml_backend_buffer_get_type(t->buffer)==bt;};
    bool fwht=false;
    int begin=0;
    if(!roots_stock_prism_type(first->src[0]->type)){
        if(!roots_prism_flag("ROOTS_RAX_PRISM_FUSED_FWHT",true)||!ggml_cuda_op_mul_mat_use_fwht(first))return 0;
        const auto n=first->ne[0];
        if((n!=64&&n!=128&&n!=256&&n!=512)||first->src[1]->type!=GGML_TYPE_F32||
           !resident(first)||!resident(first->src[1])||roots_stock_overlap(first,first->src[1]))return 0;
        fwht=true;begin=1;
        // Contiguous reshape/view nodes may name the same transformed buffer.
        while(begin<count&&begin<4&&(nodes[begin]->op==GGML_OP_RESHAPE||nodes[begin]->op==GGML_OP_VIEW)&&
              nodes[begin]->data==first->data&&ggml_nbytes(nodes[begin])==ggml_nbytes(first))++begin;
        if(begin==count||begin==4)return 0;
    }
    auto* p=nodes[begin];
    if(p->op!=GGML_OP_MUL_MAT||!p->src[0]||!p->src[1]||!roots_prism_matrix_shape(p->src[0],p->src[1],p))return 0;
    const auto* x=p->src[1];
    if(fwht&&(x->data!=first->data||ggml_nbytes(x)!=ggml_nbytes(first)))return 0;
    if(fwht){
        const ggml_tensor* origin=x;
        while(origin&&origin!=first&&(origin->op==GGML_OP_RESHAPE||origin->op==GGML_OP_VIEW))origin=origin->src[0];
        if(origin!=first)return 0;
    }
    int end=begin;
    for(;end<count&&end<begin+4;++end){
        auto* y=nodes[end];const auto* w=y->src[0];const auto* v=y->src[1];
        if(y->op!=GGML_OP_MUL_MAT||!(y->flags&GGML_TENSOR_FLAG_COMPUTE)||!w||!v||
           !roots_prism_matrix_shape(w,v,y)||!resident(w)||!resident(v)||!resident(y)||
           ggml_backend_buffer_get_usage(w->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS||w->view_src||
           v!=x||v->data!=x->data||!ggml_are_same_shape(v,x)||
           roots_stock_overlap(w,y)||roots_stock_overlap(x,y))break;
        bool alias=false;
        for(int j=begin;j<end;++j)
            alias|=roots_stock_overlap(nodes[j],y)||roots_stock_overlap(nodes[j],w)||roots_stock_overlap(nodes[j]->src[0],y);
        if(alias)break;
    }
    if(end==begin||(!fwht&&end-begin<2))return 0;
    const int blocks=int(x->ne[0]/128),nc=int(x->ne[1]);
    ggml_cuda_pool_alloc<roots_prism_cuda::Activation> activation(ctx.pool());
    auto* a=activation.alloc(size_t(blocks)*4*nc);
    const auto stream=ctx.stream();
    if(fwht){
        const auto* in=static_cast<const float*>(first->src[1]->data);
        auto* out=static_cast<float*>(first->data);
        const int n=int(first->ne[0]);const int64_t nrows=ggml_nelements(first)/n;
        if(nrows<=0||nrows>int64_t(INT_MAX)*4)return 0;
        const dim3 grid(unsigned((nrows+3)/4));const float norm=1.f/sqrtf(float(n));
        switch(n){
            case 64:roots_prism_cuda::fwht_pack<64><<<grid,128,0,stream>>>(in,out,a,nrows,norm);break;
            case 128:roots_prism_cuda::fwht_pack<128><<<grid,128,0,stream>>>(in,out,a,nrows,norm);break;
            case 256:roots_prism_cuda::fwht_pack<256><<<grid,128,0,stream>>>(in,out,a,nrows,norm);break;
            case 512:roots_prism_cuda::fwht_pack<512><<<grid,128,0,stream>>>(in,out,a,nrows,norm);break;
        }
    }else roots_prism_cuda::pack<<<dim3(blocks,nc),128,0,stream>>>(static_cast<const float*>(x->data),a,blocks*4,nc,nullptr);
    CUDA_CHECK(cudaPeekAtLastError());
    const bool prefetch=roots_prism_flag("ROOTS_RAX_PRISM_PREFETCH",false);
    for(int j=begin;j<end;++j){
        auto* y=nodes[j];const auto* w=y->src[0];const auto* v=y->src[1];
        auto binding=roots_stock_memo_begin(ctx,w,v,nullptr,y,false);
        roots_prism_project_prepared(ctx,w,v,y,a,binding,prefetch&&j+1<end?nodes[j+1]->src[0]:nullptr);
    }
    return end-1; // graph loop skips this many additional nodes
}

bool roots_prism_rows_shape(const ggml_tensor* y) {
    const auto* w=y->src[0];const auto* ids=y->src[1];
    if(!roots_stock_prism_type(w->type)||ids->type!=GGML_TYPE_I32||y->type!=GGML_TYPE_F32||
       w->ne[0]<=0||w->ne[0]%128||w->ne[0]>INT_MAX||w->ne[1]<=0||w->ne[1]>INT_MAX||
       w->ne[2]!=1||w->ne[3]!=1||ids->ne[1]!=1||ids->ne[2]!=1||ids->ne[3]!=1||
       ids->ne[0]<=0||ids->ne[0]>65535||!ggml_is_contiguous(w)||!ggml_is_contiguous(ids)||!ggml_is_contiguous(y))return false;
    return (size_t(w->ne[0])*ids->ne[0]+255)/256<=INT_MAX;
}

bool roots_prism_get_rows(ggml_backend_cuda_context& ctx,ggml_tensor* y) {
    if(!roots_prism_rows_shape(y))return false;
    const auto* w=y->src[0];const auto* ids=y->src[1];
    const int blocks=int(w->ne[0]/128),nr=int(w->ne[1]),count=int(ids->ne[0]);
    const auto grid=(size_t(w->ne[0])*count+255)/256;
    if(unsigned(w->type)==143)
        roots_prism_cuda::rows<143><<<unsigned(grid),256,0,ctx.stream()>>>(static_cast<const uint8_t*>(w->data),static_cast<const int32_t*>(ids->data),static_cast<float*>(y->data),blocks,nr,count);
    else
        roots_prism_cuda::rows<142><<<unsigned(grid),256,0,ctx.stream()>>>(static_cast<const uint8_t*>(w->data),static_cast<const int32_t*>(ids->data),static_cast<float*>(y->data),blocks,nr,count);
    CUDA_CHECK(cudaPeekAtLastError());
    return true;
}


// Test real CUDA kernels on both packed types, a partial final warp,
// multiple K-block passes, multi-column prefill and a memo replay.
// Integral activations with max |x|=127 make the Q8 scale exactly 1.
#include "roots-prism-weights.h"
#include <vector>
#include <stdexcept>
extern "C" void roots_prism_native_check() {
    struct Allocation {
        std::vector<void*> owned;
        ~Allocation(){for(auto* p:owned)cudaFree(p);}
        void* get(size_t n){void* p=nullptr;CUDA_CHECK(cudaMalloc(&p,n));owned.push_back(p);return p;}
    } alloc;
    constexpr int kblocks=35,nx=kblocks*128,nr=7,nc=3;
    auto* dx=static_cast<float*>(alloc.get(size_t(nx)*nc*sizeof(float)));
    auto* dy=static_cast<float*>(alloc.get(size_t(nr)*nc*sizeof(float)));
    auto* a=static_cast<roots_prism_cuda::Activation*>(alloc.get(size_t(kblocks)*4*nc*sizeof(roots_prism_cuda::Activation)));
    std::vector<float> x(size_t(nx)*nc),got(size_t(nr)*nc),expected(got.size());
    for(size_t i=0;i<x.size();++i)x[i]=i%32==0?127.f:float(int((i*37+13)%253)-126);
    CUDA_CHECK(cudaMemcpy(dx,x.data(),x.size()*4,cudaMemcpyHostToDevice));
    for(unsigned type:{142u,143u}) {
        const unsigned bytes=type==143?28:34;
        std::vector<uint8_t> weights(size_t(nr)*kblocks*bytes);
        for(size_t i=0;i<weights.size();++i)weights[i]=uint8_t(i*53+17);
        for(size_t b=0;b<weights.size();b+=bytes){
            const auto s=b+(type==143?26:0);weights[s]=0;weights[s+1]=0x3c;
        }
        auto* dw=static_cast<uint8_t*>(alloc.get(weights.size()));
        CUDA_CHECK(cudaMemcpy(dw,weights.data(),weights.size(),cudaMemcpyHostToDevice));
        auto reference=[&](int columns){
            for(int col=0;col<columns;++col)for(int row=0;row<nr;++row)
                roots_prism_dot(nx,&expected[col*nr+row],0,
                    weights.data()+size_t(row)*kblocks*bytes,0,x.data()+size_t(col)*nx,0,1,type);
        };
        auto launch=[&](int columns,const uint32_t* hit){
            roots_prism_cuda::pack<<<dim3(kblocks,columns),128>>>(dx,a,kblocks*4,columns,hit);
            if(type==143)roots_prism_cuda::project<143><<<dim3((nr+3)/4,columns),128>>>(dw,a,dy,kblocks,nr,columns,hit,nullptr,0,roots_prism_partial_view{});
            else roots_prism_cuda::project<142><<<dim3((nr+3)/4,columns),128>>>(dw,a,dy,kblocks,nr,columns,hit,nullptr,0,roots_prism_partial_view{});
            CUDA_CHECK(cudaGetLastError());
        };
        auto compare=[&](int columns){
            CUDA_CHECK(cudaMemcpy(got.data(),dy,size_t(nr)*columns*4,cudaMemcpyDeviceToHost));
            for(int i=0;i<nr*columns;++i)
                if(got[i]!=expected[i])throw std::runtime_error("Roots Prism packed CUDA/reference mismatch");
        };
        reference(nc);launch(nc,nullptr);compare(nc);
        // Odd column tails must match the original projection exactly.
        if(type==143)roots_prism_cuda::project<143,2><<<dim3((nr+3)/4,(nc+1)/2),128>>>(dw,a,dy,kblocks,nr,nc,nullptr,nullptr,0,roots_prism_partial_view{});
        else roots_prism_cuda::project<142,2><<<dim3((nr+3)/4,(nc+1)/2),128>>>(dw,a,dy,kblocks,nr,nc,nullptr,nullptr,0,roots_prism_partial_view{});
        compare(nc);
        // Partial integer reuse with changed scales: a twofold input
        // scaling retains Q8 codes but must double the computed output.
        roots_prism_partial_view p{};
        p.blocks=4;p.slots=4;p.rows=nr;
        p.keys=static_cast<uint32_t*>(alloc.get(p.blocks*p.slots*128));
        p.valid=static_cast<uint32_t*>(alloc.get(p.blocks*p.slots*4));
        p.state=static_cast<uint32_t*>(alloc.get(p.blocks*8));
        p.dots=static_cast<int16_t*>(alloc.get(p.blocks*p.slots*nr*4*sizeof(int16_t)));
        p.counters=static_cast<uint64_t*>(alloc.get(16));
        CUDA_CHECK(cudaMemset(p.valid,0,p.blocks*p.slots*4));
        CUDA_CHECK(cudaMemset(p.counters,0,16));
        for(int pass=0;pass<3;++pass){
            if(pass==1)for(int i=0;i<nx;++i)x[i]*=2.f;
            if(pass==2)x[1]+=2.f;
            CUDA_CHECK(cudaMemcpy(dx,x.data(),size_t(nx)*4,cudaMemcpyHostToDevice));
            reference(1);
            roots_prism_cuda::pack<<<dim3(kblocks,1),128>>>(dx,a,kblocks*4,1,nullptr);
            roots_prism_cuda::partial_lookup<<<p.blocks,32>>>(a,p,nullptr);
            if(type==143)roots_prism_cuda::project<143,1,true><<<dim3((nr+3)/4,1),128>>>(dw,a,dy,kblocks,nr,1,nullptr,nullptr,0,p);
            else roots_prism_cuda::project<142,1,true><<<dim3((nr+3)/4,1),128>>>(dw,a,dy,kblocks,nr,1,nullptr,nullptr,0,p);
            compare(1);
        }
        uint64_t partial_counts[2]{};
        CUDA_CHECK(cudaMemcpy(partial_counts,p.counters,16,cudaMemcpyDeviceToHost));
        if(partial_counts[0]!=12||partial_counts[1]!=7)
            throw std::runtime_error("Roots Prism partial reuse and changed-key check failed");
        x[1]-=2.f;for(int i=0;i<nx;++i)x[i]*=0.5f;
        CUDA_CHECK(cudaMemcpy(dx,x.data(),size_t(nx)*4,cudaMemcpyHostToDevice));
        // Fused FWHT/Q8 path must preserve the intermediate F32 output
        // and every packed activation word relative to separate preparation.
        constexpr int N=128;constexpr int fwrows=5;
        auto* fy=static_cast<float*>(alloc.get(N*fwrows*4));
        auto* fa=static_cast<roots_prism_cuda::Activation*>(alloc.get(fwrows*N/32*sizeof(roots_prism_cuda::Activation)));
        auto* separate=static_cast<roots_prism_cuda::Activation*>(alloc.get(fwrows*N/32*sizeof(roots_prism_cuda::Activation)));
        roots_prism_cuda::fwht_pack<N><<<2,128>>>(dx,fy,fa,fwrows,1.f/sqrtf(float(N)));
        roots_prism_cuda::pack<<<fwrows,128>>>(fy,separate,fwrows*N/32,1,nullptr);
        std::vector<uint8_t> fused_bytes(fwrows*N/32*sizeof(roots_prism_cuda::Activation)),separate_bytes(fused_bytes.size());
        CUDA_CHECK(cudaMemcpy(fused_bytes.data(),fa,fused_bytes.size(),cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(separate_bytes.data(),separate,separate_bytes.size(),cudaMemcpyDeviceToHost));
        if(fused_bytes!=separate_bytes)throw std::runtime_error("Roots Prism fused activation packing mismatch");
        // Same generic RAX record lookup/save and CUDA hit state as the live host.
        using namespace roots::rax2::generic_memo;
        constexpr unsigned slots=4,stride=header_words+nx+nr;
        auto* rec=static_cast<uint32_t*>(alloc.get(size_t(slots)*stride*4));
        auto* dirty=static_cast<uint32_t*>(alloc.get(slots*4));
        auto* state=static_cast<uint32_t*>(alloc.get(12));
        auto* counters=static_cast<uint64_t*>(alloc.get(16));
        auto* fingerprints=static_cast<uint32_t*>(alloc.get(slots*4));
        auto* scores=static_cast<uint32_t*>(alloc.get(slots*4));
        CUDA_CHECK(cudaMemset(rec,0,size_t(slots)*stride*4));
        CUDA_CHECK(cudaMemset(dirty,0,slots*4));CUDA_CHECK(cudaMemset(counters,0,16));
        CUDA_CHECK(cudaMemset(fingerprints,0,slots*4));CUDA_CHECK(cudaMemset(scores,0,slots*4));
        View view{rec,dirty,counters,state,slots,stride};
        view.retain=true;view.device_local=true;view.priority_retention=true;view.preserve_on_full=true;
        view.fingerprints=fingerprints;view.scores=scores;
        const unsigned op=type==143?roots_stock_ptq_operation:roots_stock_pq_operation;
        for(int pass=0;pass<3;++pass){
            if(pass==2){x[1]+=1;CUDA_CHECK(cudaMemcpy(dx,x.data(),size_t(nx)*4,cudaMemcpyHostToDevice));}
            reference(1);
            CUDA_CHECK(cudaMemset(dy,0xff,nr*4));
            CUDA_CHECK(lookup(view,1,op,dx,nx,dy,nr,nullptr));
            launch(1,state);
            CUDA_CHECK(save(view,1,op,dx,nx,dy,nr,nullptr));
            compare(1);
        }
        uint64_t counts[2]{};
        CUDA_CHECK(cudaMemcpy(counts,counters,16,cudaMemcpyDeviceToHost));
        if(counts[0]!=3||counts[1]!=1)throw std::runtime_error("Roots Prism memo replay check failed");
        x[1]-=1;CUDA_CHECK(cudaMemcpy(dx,x.data(),size_t(nx)*4,cudaMemcpyHostToDevice));
        // Embedding lookup must preserve the original packed scale and codes.
        int32_t ids[2]={nr-1,1};
        auto* di=static_cast<int32_t*>(alloc.get(sizeof(ids)));
        auto* de=static_cast<float*>(alloc.get(size_t(nx)*2*4));
        CUDA_CHECK(cudaMemcpy(di,ids,sizeof(ids),cudaMemcpyHostToDevice));
        if(type==143)roots_prism_cuda::rows<143><<<(nx*2+255)/256,256>>>(dw,di,de,kblocks,nr,2);
        else roots_prism_cuda::rows<142><<<(nx*2+255)/256,256>>>(dw,di,de,kblocks,nr,2);
        std::vector<float> embedding(size_t(nx)*2),ref(size_t(nx)*2);
        CUDA_CHECK(cudaMemcpy(embedding.data(),de,embedding.size()*4,cudaMemcpyDeviceToHost));
        for(int i=0;i<2;++i)roots_prism_to_float(weights.data()+size_t(ids[i])*kblocks*bytes,ref.data()+size_t(i)*nx,nx,type);
        if(embedding!=ref)throw std::runtime_error("Roots Prism embedding parity failed");
    }
}
