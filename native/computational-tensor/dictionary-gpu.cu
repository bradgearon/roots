#include "dictionary-gpu.h"
#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>
#include <string>
static void ck(cudaError_t e) {if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> struct Dev {
    T* p=nullptr;
    explicit Dev(std::size_t n){ck(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
    ~Dev(){cudaFree(p);}
    void upload(const T* h,std::size_t n){ck(cudaMemcpy(p,h,n*sizeof(T),cudaMemcpyHostToDevice));}
};
struct Event {
    cudaEvent_t e{};
    Event(){ck(cudaEventCreate(&e));}
    ~Event(){cudaEventDestroy(e);}
    void mark(){ck(cudaEventRecord(e));}
};
static float elapsed(Event& a,Event& b){float ms;ck(cudaEventSynchronize(b.e));ck(cudaEventElapsedTime(&ms,a.e,b.e));return ms;}
__global__ void lut_kernel(const signed char* dict,const signed char* x,int* lut,unsigned n,unsigned k) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*k)return;
    unsigned g=i/k,id=i%k;int s=0;
    for(unsigned z=0;z<4;++z)s+=int(dict[id*4+z])*int(x[g*4+z]);
    lut[i]=s;
}
__device__ unsigned get_code(const unsigned char* p,unsigned g,unsigned bits) {
    unsigned i=g*bits/8,s=g*bits%8,v=p[i];
    if(s+bits>8)v|=unsigned(p[i+1])<<8;
    return (v>>s)&((1u<<bits)-1);
}
__global__ void row_kernel(const unsigned char* codes,const short* exps,const int* lut,
                           float* y,unsigned tiles,unsigned bits,unsigned k) {
    const unsigned r=blockIdx.x,lane=threadIdx.x,bytes=8*bits;
    // One thread per 256-weight tile; exact int32 accumulation, then FP32 tree sum.
    float sum=0;
    for(unsigned t=lane;t<tiles;t+=blockDim.x) {
        unsigned b=r*tiles+t;int s=0;
        for(unsigned g=0;g<64;++g)s+=lut[(t*64+g)*k+get_code(codes+b*bytes,g,bits)];
        sum+=ldexpf(float(s),exps[b]);
    }
    __shared__ float buf[32];
    buf[lane]=sum;__syncthreads();
    for(unsigned step=16;step;step>>=1) {
        if(lane<step)buf[lane]+=buf[lane+step];
        __syncthreads();
    }
    if(!lane)y[r]=buf[0];
}
GpuResult gpu_dictionary(unsigned rows,unsigned cols,unsigned bits,
    const std::uint8_t* packed,const std::int8_t* dict,const std::int16_t* exps,
    const std::int8_t* x,float* y) {
    int count=0;ck(cudaGetDeviceCount(&count));
    int device=-1;
    for(int i=0;i<count;++i){cudaDeviceProp p{};ck(cudaGetDeviceProperties(&p,i));if(p.major==12){device=i;break;}}
    if(device<0)throw std::runtime_error("SM120 GPU not found");
    ck(cudaSetDevice(device));
    const unsigned k=1u<<bits,tiles=cols/256,groups=cols/4,n=rows*tiles,bytes=8*bits;
    Dev<std::uint8_t> c(std::size_t(n)*bytes);
    Dev<std::int8_t> d(k*4),a(cols);
    Dev<std::int16_t> e(n);
    Dev<int> l(std::size_t(groups)*k);Dev<float> out(rows);
    Event start,end;start.mark();
    c.upload(packed,std::size_t(n)*bytes);d.upload(dict,k*4);a.upload(x,cols);e.upload(exps,n);
    end.mark();double upload=elapsed(start,end);
    auto launch=[&]{
        lut_kernel<<<(groups*k+255)/256,256>>>(d.p,a.p,l.p,groups,k);
        row_kernel<<<rows,32>>>(c.p,e.p,l.p,out.p,tiles,bits,k);
    };
    launch();ck(cudaGetLastError());ck(cudaDeviceSynchronize());
    start.mark();
    for(unsigned i=0;i<40;++i)launch();
    ck(cudaGetLastError());end.mark();
    double compute=elapsed(start,end)/40.0;
    ck(cudaMemcpy(y,out.p,rows*sizeof(float),cudaMemcpyDeviceToHost));
    return {upload,compute};
}
