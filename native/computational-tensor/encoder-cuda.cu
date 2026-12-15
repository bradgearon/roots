#include "encoder-cuda.h"
#include "../memory-fabric/cuda-destination.h"
#include <cstring>
#include <memory>
#include <iostream>
#include <chrono>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>
#include <stdexcept>
#include <vector>
namespace roots::rct::encode_gpu {
namespace {
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
struct Stream{
    cudaStream_t p=nullptr;
    Stream(){check(cudaStreamCreateWithFlags(&p,cudaStreamNonBlocking));}
    ~Stream(){if(p){(void)cudaStreamSynchronize(p);(void)cudaStreamDestroy(p);}}
};
struct Slab{
    unsigned char* p=nullptr;
    std::size_t capacity=0;bool pinned;
    explicit Slab(bool host):pinned(host){}
    ~Slab(){if(p){if(pinned)(void)cudaFreeHost(p);else(void)cudaFree(p);}}
    void reserve(std::size_t bytes){
        if(bytes<=capacity)return;
        if(p){if(pinned)check(cudaFreeHost(p));else check(cudaFree(p));p=nullptr;capacity=0;}
        if(pinned)check(cudaMallocHost(reinterpret_cast<void**>(&p),bytes));
        else check(cudaMalloc(reinterpret_cast<void**>(&p),bytes));
        capacity=bytes;
    }
};
// One bounded, reusable DMA arena per encoder process/thread. No new
// allocation or default-stream barrier for subsequent same-size tiles.
struct Workspace{
    Slab host{true},device{false};
    Stream upload,compute;
    ~Workspace(){(void)cudaStreamSynchronize(upload.p);(void)cudaStreamSynchronize(compute.p);}
};
struct Span{std::size_t offset,bytes;};
struct Layout{
    std::size_t used=0;
    Span add(std::size_t bytes){used=(used+63)&~std::size_t(63);Span s{used,bytes};used+=bytes;return s;}
};
template<class T> T* at(Slab& slab,Span span){return reinterpret_cast<T*>(slab.p+span.offset);}
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
__device__ double decode(unsigned short v){return ldexp(double(64+(v&127)),int(v>>7)-262);}
__device__ double dot4(const float* a,const float* b,const double* h){
    double d=0;
    if(!h){for(unsigned i=0;i<4;++i)d+=double(a[i])*b[i];}
    else for(unsigned i=0;i<4;++i)for(unsigned j=0;j<4;++j)d+=double(a[i])*h[i*4+j]*b[j];
    return d;
}
__global__ void assign_blocks(const float* w,const signed char* dict,unsigned entries,
    const double* h,unsigned groups,unsigned short* scales,unsigned char* ids,unsigned* bad){
    const unsigned b=blockIdx.x,g=threadIdx.x;
    const float* x=w+std::size_t(b)*256+g*4;
    const double* metric=groups?h+std::size_t((b*64+g)%groups)*16:nullptr;
    __shared__ double dots[64],norms[64];
    __shared__ unsigned short scale;
    if(!g)scale=scales[b];__syncthreads();
    unsigned best=0;
    for(unsigned iter=0;iter<3;++iter){
        const double s=decode(scale);
        float v[4];for(unsigned i=0;i<4;++i)v[i]=float(x[i]/s);
        float least=CUDART_INF_F;best=0;
        for(unsigned j=0;j<entries;++j){
            float q[4];for(unsigned i=0;i<4;++i)q[i]=v[i]-dict[j*4+i];
            const float e=float(dot4(q,q,metric));
            if(e<least){best=j;least=e;}
        }
        if(iter==2)break;
        float q[4];for(unsigned i=0;i<4;++i)q[i]=dict[best*4+i];
        dots[g]=dot4(x,q,metric);norms[g]=dot4(q,q,metric);
        __syncthreads();
        if(!g){
            double d=0,n=0;
            // Same group reduction order as the reference.
            for(unsigned i=0;i<64;++i){d+=dots[i];n+=norms[i];}
            if(d>0&&n!=0){
                double target=d/n;
                if(!(target>0)||!isfinite(target))target=1;
                int e=ilogb(target),m=int(lround(ldexp(target,6-e)));
                if(m==128){m=64;++e;}
                if(e< -126||e>100||m<64||m>=128)atomicExch(bad,1u);
                else{
                    auto code=static_cast<unsigned short>(((e+256)<<7)|(m-64));
                    double c=decode(code),p=decode(scale);
                    if(c*c*n-2*c*d<=p*p*n-2*p*d)scale=code;
                }
            }
        }
        __syncthreads();
    }
    ids[std::size_t(b)*64+g]=static_cast<unsigned char>(best);
    if(!g)scales[b]=scale;
}
__global__ void dense(const float* w,const float* x,double* y,unsigned rows,unsigned cols){
    unsigned r=blockIdx.x,s=blockIdx.y,l=threadIdx.x;
    __shared__ double sums[128];
    double d=0;
    for(unsigned c=l;c<cols;c+=128)d+=double(w[std::size_t(r)*cols+c])*x[std::size_t(s)*cols+c];
    sums[l]=d;__syncthreads();
    for(unsigned step=64;step;step/=2){if(l<step)sums[l]+=sums[l+step];__syncthreads();}
    if(!l)y[std::size_t(s)*rows+r]=sums[0];
}
}
void assign(const float* w,std::size_t blocks,unsigned groups,const std::int8_t* dict,
    unsigned entries,const double* h,const std::uint16_t* initial,std::uint16_t* scales,std::uint8_t* ids){
    if(!w||!dict||!initial||!scales||!ids||!blocks||blocks>32768||(entries!=32&&entries!=64&&entries!=256)||groups>1024||(groups&&!h))
        throw std::invalid_argument("GPU encoding assignment extent");
    check(cudaSetDevice(0));
    static thread_local Workspace ws;
    Layout layout;
    auto weights=layout.add(blocks*256*sizeof(float)),dictionary=layout.add(entries*4),
         metric=layout.add(std::size_t(groups)*16*sizeof(double)),scale=layout.add(blocks*sizeof(std::uint16_t));
    const auto input_bytes=layout.used;
    auto codes=layout.add(blocks*64),bad=layout.add(sizeof(unsigned));
    if(layout.used>40ull*1024*1024)throw std::runtime_error("GPU encoder DMA arena bound");
    ws.host.reserve(layout.used);ws.device.reserve(layout.used);
    auto start=Clock::now();
    std::memset(ws.host.p,0,input_bytes);
    std::memcpy(ws.host.p+weights.offset,w,weights.bytes);
    std::memcpy(ws.host.p+dictionary.offset,dict,dictionary.bytes);
    if(metric.bytes)std::memcpy(ws.host.p+metric.offset,h,metric.bytes);
    std::memcpy(ws.host.p+scale.offset,initial,scale.bytes);
    // Use the same immutable range acquisition contract as RootsMap
    // ingress. The pinned arena remains valid until the readback retires.
    roots::memory::cuda_destination incoming(ws.device.p,input_bytes,ws.upload.p);
    try{
        incoming.append(ws.host.p,0,input_bytes);incoming.seal();incoming.wait_on(ws.compute.p);
        auto st=ws.compute.p;
        check(cudaMemsetAsync(at<unsigned>(ws.device,bad),0,bad.bytes,st));
        assign_blocks<<<static_cast<unsigned>(blocks),64,0,st>>>(at<float>(ws.device,weights),
            at<signed char>(ws.device,dictionary),entries,groups?at<double>(ws.device,metric):nullptr,groups,
            at<unsigned short>(ws.device,scale),at<unsigned char>(ws.device,codes),at<unsigned>(ws.device,bad));
        check(cudaGetLastError());
        for(auto span:{scale,codes,bad})check(cudaMemcpyAsync(ws.host.p+span.offset,ws.device.p+span.offset,
            span.bytes,cudaMemcpyDeviceToHost,st));
        check(cudaStreamSynchronize(st));
        if(*at<unsigned>(ws.host,bad))throw std::runtime_error("GPU encoding scale extent");
        std::memcpy(scales,ws.host.p+scale.offset,scale.bytes);std::memcpy(ids,ws.host.p+codes.offset,codes.bytes);
    }catch(...){(void)cudaStreamSynchronize(ws.compute.p);(void)cudaStreamSynchronize(ws.upload.p);throw;}
    std::cout<<"rct_encode_dma=yes upload_bytes="<<input_bytes<<" download_bytes="<<(scale.bytes+codes.bytes+bad.bytes)
        <<" arena_bytes="<<layout.used<<" elapsed_ms="<<elapsed(start)<<" pinned=yes compute_acquired=yes"<<std::endl;
}
void dense_reference(const float* w,const float* x,double* y,unsigned rows,unsigned cols,unsigned samples,void* stream){
    if(!w||!x||!y||!rows||rows>2048||!cols||cols>4096||!samples||samples>16||!stream)
        throw std::invalid_argument("GPU encoder dense reference extent");
    dense<<<dim3(rows,samples),128,0,reinterpret_cast<cudaStream_t>(stream)>>>(w,x,y,rows,cols);
    check(cudaGetLastError());
}
}
