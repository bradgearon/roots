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

static __global__ void pack(const float* x,Activation* a,int groups,int columns,
                            const uint32_t* hit) {
    if(hit&&hit[0])return;
    const int lane=threadIdx.x&31;
    const int group=blockIdx.x*4+(threadIdx.x>>5);
    const int col=blockIdx.y;
    if(group>=groups||col>=columns)return;
    const float v=x[(size_t(col)*groups+group)*32+lane];
    float m=fabsf(v);
    for(int d=16;d;d>>=1)m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,d));
    const float d=m/127.f;
    const float scaled=m>0?v*(127.f/m):0.f;
    const int i=max(-127,min(127,__float2int_rn(scaled)));
    const unsigned b=unsigned(i)&255u;
    const unsigned b1=__shfl_xor_sync(0xffffffffu,b,1);
    const unsigned b2=__shfl_xor_sync(0xffffffffu,b,2);
    const unsigned b3=__shfl_xor_sync(0xffffffffu,b,3);
    auto& dst=a[size_t(col)*groups+group];
    if((lane&3)==0)dst.q[lane/4]=int(b|(b1<<8)|(b2<<16)|(b3<<24));
    if(!lane)dst.d=d;
}

template<unsigned Type>
static __global__ void project(const uint8_t* weights,const Activation* a,float* y,
                               int blocks,int rows,int columns,const uint32_t* hit) {
    if(hit&&hit[0])return;
    const int lane=threadIdx.x&31;
    const int row=blockIdx.x*4+(threadIdx.x>>5),col=blockIdx.y;
    if(row>=rows||col>=columns)return;
    constexpr int bytes=Type==143?28:34;
    const auto* w=weights+size_t(row)*blocks*bytes;
    const auto* x=a+size_t(col)*blocks*4;
    float result=0.f;
    // A lane owns one compressed K block. No global expanded weights.
    for(int b=lane;b<blocks;b+=32) {
        const auto* p=w+size_t(b)*bytes;
        float sum=0.f;
#pragma unroll
        for(unsigned g=0;g<4;++g) {
            int dot=0;
#pragma unroll
            for(unsigned j=0;j<8;++j) {
                const int u=code4<Type>(p,g*32+j*4);
                const int v=x[b*4+g].q[j];
#if __CUDA_ARCH__ >= 610
                dot=__dp4a(u,v,dot);
#else
                for(unsigned k=0;k<4;++k)
                    dot+=int(int8_t(unsigned(u)>>(8*k)))*int(int8_t(unsigned(v)>>(8*k)));
#endif
            }
            sum=fmaf(float(dot),x[b*4+g].d,sum);
        }
        result=fmaf(scale(p,Type),sum,result);
    }
    for(int d=16;d;d>>=1)result+=__shfl_down_sync(0xffffffffu,result,d);
    if(!lane)y[size_t(col)*rows+row]=result;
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

bool roots_prism_matrix_shape(const ggml_tensor* w,const ggml_tensor* x,const ggml_tensor* y) {
    return roots_stock_prism_type(w->type)&&w->ne[0]>0&&w->ne[0]%128==0&&
        w->ne[0]<=INT_MAX&&w->ne[1]>0&&w->ne[1]<=INT_MAX/4&&
        w->ne[2]==1&&w->ne[3]==1&&x->type==GGML_TYPE_F32&&y->type==GGML_TYPE_F32&&
        x->ne[0]==w->ne[0]&&y->ne[0]==w->ne[1]&&x->ne[1]==y->ne[1]&&
        x->ne[1]>0&&x->ne[1]<=65535&&x->ne[2]==1&&x->ne[3]==1&&y->ne[2]==1&&y->ne[3]==1&&
        ggml_is_contiguous(w)&&ggml_is_contiguous(x)&&ggml_is_contiguous(y);
}

bool roots_prism_mul_mat(ggml_backend_cuda_context& ctx,const ggml_tensor* w,const ggml_tensor* x,ggml_tensor* y) {
    if(!roots_prism_matrix_shape(w,x,y))return false;
    const int blocks=int(w->ne[0]/128),nr=int(w->ne[1]),nc=int(x->ne[1]);
    const auto binding=roots_stock_memo_begin(ctx,w,x,nullptr,y,false);
    const auto* hit=binding.id?binding.view.state:nullptr;
    ggml_cuda_pool_alloc<roots_prism_cuda::Activation> activation(ctx.pool());
    auto* a=activation.alloc(size_t(blocks)*4*nc);
    auto stream=ctx.stream();
    roots_prism_cuda::pack<<<dim3(blocks,nc),128,0,stream>>>(static_cast<const float*>(x->data),a,blocks*4,nc,hit);
    CUDA_CHECK(cudaPeekAtLastError());
    if(unsigned(w->type)==143)
        roots_prism_cuda::project<143><<<dim3((nr+3)/4,nc),128,0,stream>>>(static_cast<const uint8_t*>(w->data),a,static_cast<float*>(y->data),blocks,nr,nc,hit);
    else
        roots_prism_cuda::project<142><<<dim3((nr+3)/4,nc),128,0,stream>>>(static_cast<const uint8_t*>(w->data),a,static_cast<float*>(y->data),blocks,nr,nc,hit);
    CUDA_CHECK(cudaPeekAtLastError());
    roots_stock_memo_finish(binding,x,y,stream);
    return true;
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
            if(type==143)roots_prism_cuda::project<143><<<dim3((nr+3)/4,columns),128>>>(dw,a,dy,kblocks,nr,columns,hit);
            else roots_prism_cuda::project<142><<<dim3((nr+3)/4,columns),128>>>(dw,a,dy,kblocks,nr,columns,hit);
            CUDA_CHECK(cudaGetLastError());
        };
        auto compare=[&](int columns){
            CUDA_CHECK(cudaMemcpy(got.data(),dy,size_t(nr)*columns*4,cudaMemcpyDeviceToHost));
            for(int i=0;i<nr*columns;++i)
                if(got[i]!=expected[i])throw std::runtime_error("Roots Prism packed CUDA/reference mismatch");
        };
        reference(nc);launch(nc,nullptr);compare(nc);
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
