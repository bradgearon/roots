#include "refine-format.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <vector>
#include <stdexcept>
#include <string>
namespace rvq {
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T>struct Dev{
    T* p=nullptr;
    explicit Dev(std::size_t n){if(n)ck(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
    ~Dev(){if(p)cudaFree(p);}
    void upload(const T*h,std::size_t n){if(n)ck(cudaMemcpy(p,h,n*sizeof(T),cudaMemcpyHostToDevice));}
};
struct Event{cudaEvent_t e{};Event(){ck(cudaEventCreate(&e));}~Event(){cudaEventDestroy(e);}
    void mark(){ck(cudaEventRecord(e));}};
static float elapsed(Event&a,Event&b){float v;ck(cudaEventSynchronize(b.e));ck(cudaEventElapsedTime(&v,a.e,b.e));return v;}
__global__ void make_lut(const int* dict,const int* x,int* lut,unsigned groups,unsigned entries){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<groups*entries)lut[i]=__dp4a(dict[i%entries],x[i/entries],0);
}
// Exact signed INT8-valued operands in FP16; four products fit exactly in
// FP32. One warp computes 16 activation groups x 16 dictionary entries.
__global__ void make_lut_tensor(const I8* dict,const I8* x,int* lut,unsigned groups,unsigned entries){
    using namespace nvcuda;
    __shared__ __align__(32) __half a[256],b[256];
    __shared__ __align__(32) float c[256];
    const unsigned g0=blockIdx.x*16,j0=blockIdx.y*16;
    for(unsigned i=threadIdx.x;i<256;i+=32){
        const unsigned row=i/16,col=i%16;
        a[i]=__int2half_rn(row+g0<groups && col<4?int(x[(row+g0)*4+col]):0);
        // B is column-major, row variable here is dictionary entry.
        b[i]=__int2half_rn(row+j0<entries && col<4?int(dict[(row+j0)*4+col]):0);
    }
    __syncwarp();
    wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> af;
    wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::col_major> bf;
    wmma::fragment<wmma::accumulator,16,16,16,float> cf;
    wmma::fill_fragment(cf,0.0f);
    wmma::load_matrix_sync(af,a,16);wmma::load_matrix_sync(bf,b,16);
    wmma::mma_sync(cf,af,bf,cf);
    wmma::store_matrix_sync(c,cf,16,wmma::mem_row_major);
    __syncwarp();
    for(unsigned i=threadIdx.x;i<256;i+=32){
        unsigned g=g0+i/16,j=j0+i%16;
        if(g<groups && j<entries)lut[g*entries+j]=int(c[i]);
    }
}
__device__ unsigned bits_at(const U8*p,unsigned n,unsigned width){
    unsigned i=n*width/8,s=n*width%8,v=p[i];
    if(s+width>8)v|=unsigned(p[i+1])<<8;
    if(s+width>16)v|=unsigned(p[i+2])<<16;
    return (v>>s)&((1u<<width)-1);
}
template<unsigned B,bool Dense> __global__ void row_kernel(
    const U8* codes,const U8* extra,const U16* scales,const int* lut,const int* rlut,
    float* y,unsigned tiles,unsigned corrections,unsigned extra_bytes){
    const unsigned r=blockIdx.x,lane=threadIdx.x%32,warp=threadIdx.x/32;
    constexpr unsigned entries=1u<<B,base_bytes=8*B;
    float sum=0;
    for(unsigned t=warp;t<tiles;t+=4){
        const unsigned b=r*tiles+t;
        auto c=codes+b*base_bytes;
        const unsigned g=t*64+lane;
        int p=lut[g*entries+bits_at(c,lane,B)]+lut[(g+32)*entries+bits_at(c,lane+32,B)];
        if(corrections){
            const auto e=extra+b*extra_bytes;
            if constexpr(Dense){
                p+=rlut[g*16+bits_at(e,lane,4)]+rlut[(g+32)*16+bits_at(e,lane+32,4)];
            }else{
                for(unsigned j=lane;j<corrections;j+=32){
                    unsigned v=bits_at(e,j,10);
                    p+=rlut[(t*64+(v>>4))*16+(v&15)];
                }
            }
        }
        for(unsigned step=16;step;step>>=1)p+=__shfl_down_sync(0xffffffff,p,step);
        if(!lane){
            auto sc=scales[b];
            // Magnitude of int64 product is bounded for 256 signed int8 vectors.
            sum+=ldexpf(float(p)*float(64+(sc&127)),int(sc>>7)-262);
        }
    }
    __shared__ float partial[4];
    if(!lane)partial[warp]=sum;__syncthreads();
    if(!threadIdx.x)y[r]=(partial[0]+partial[1])+(partial[2]+partial[3]);
}
GpuResult run_gpu(Shape s,const I8* dict,const I8* residual,const U16* scale,
                  const U8* codes,const U8* extra,const I8* x,float* y){
    int count=0,device=-1;ck(cudaGetDeviceCount(&count));
    for(int i=0;i<count;++i){
        cudaDeviceProp p{};ck(cudaGetDeviceProperties(&p,i));
        if(p.major==12 && std::string(p.name).find("5080")!=std::string::npos){device=i;break;}
    }
    if(device<0)throw std::runtime_error("RTX 5080 not found");
    ck(cudaSetDevice(device));std::size_t free=0,total=0;ck(cudaMemGetInfo(&free,&total));
    auto n=std::size_t(s.rows)*s.tiles();
    Dev<U8> c(n*s.base_bytes()),e(n*s.extra_bytes());
    Dev<I8> d(s.entries()*4),rd(64),a(s.cols);
    Dev<U16> sc(n);Dev<int> lut(s.groups()*s.entries()),rlut(s.groups()*16);
    Dev<float> out(s.rows);Event start,end;start.mark();
    c.upload(codes,n*s.base_bytes());e.upload(extra,n*s.extra_bytes());
    d.upload(dict,s.entries()*4);rd.upload(residual,64);a.upload(x,s.cols);sc.upload(scale,n);
    end.mark();double upload=elapsed(start,end);
    auto launch=[&](bool tensor=false){
        if(tensor){
            make_lut_tensor<<<dim3((s.groups()+15)/16,s.entries()/16),32>>>(d.p,a.p,lut.p,s.groups(),s.entries());
            if(s.corrections)make_lut_tensor<<<dim3((s.groups()+15)/16,1),32>>>(rd.p,a.p,rlut.p,s.groups(),16);
        }else{
        make_lut<<<(s.groups()*s.entries()+255)/256,256>>>(reinterpret_cast<const int*>(d.p),reinterpret_cast<const int*>(a.p),lut.p,s.groups(),s.entries());
        if(s.corrections)make_lut<<<(s.groups()*16+255)/256,256>>>(reinterpret_cast<const int*>(rd.p),reinterpret_cast<const int*>(a.p),rlut.p,s.groups(),16);
        }
        if(s.bits==4){
            if(s.corrections==64)row_kernel<4,true><<<s.rows,128>>>(c.p,e.p,sc.p,lut.p,rlut.p,out.p,s.tiles(),s.corrections,s.extra_bytes());
            else row_kernel<4,false><<<s.rows,128>>>(c.p,e.p,sc.p,lut.p,rlut.p,out.p,s.tiles(),s.corrections,s.extra_bytes());
        }else{
            if(s.corrections==64)row_kernel<5,true><<<s.rows,128>>>(c.p,e.p,sc.p,lut.p,rlut.p,out.p,s.tiles(),s.corrections,s.extra_bytes());
            else row_kernel<5,false><<<s.rows,128>>>(c.p,e.p,sc.p,lut.p,rlut.p,out.p,s.tiles(),s.corrections,s.extra_bytes());
        }
    };
    launch();ck(cudaGetLastError());ck(cudaDeviceSynchronize());
    start.mark();for(unsigned i=0;i<40;++i)launch();ck(cudaGetLastError());end.mark();
    double compute=elapsed(start,end)/40;
    ck(cudaMemcpy(y,out.p,s.rows*sizeof(float),cudaMemcpyDeviceToHost));
    std::vector<int> base(s.groups()*s.entries()),tc(base.size()),rbase(s.corrections?s.groups()*16:0),rtc(rbase.size());
    ck(cudaMemcpy(base.data(),lut.p,base.size()*sizeof(int),cudaMemcpyDeviceToHost));
    if(s.corrections)ck(cudaMemcpy(rbase.data(),rlut.p,rbase.size()*sizeof(int),cudaMemcpyDeviceToHost));
    launch(true);ck(cudaGetLastError());ck(cudaDeviceSynchronize());
    start.mark();for(unsigned i=0;i<40;++i)launch(true);ck(cudaGetLastError());end.mark();
    double tensor_ms=elapsed(start,end)/40;
    ck(cudaMemcpy(tc.data(),lut.p,tc.size()*sizeof(int),cudaMemcpyDeviceToHost));
    if(s.corrections)ck(cudaMemcpy(rtc.data(),rlut.p,rtc.size()*sizeof(int),cudaMemcpyDeviceToHost));
    std::vector<float> ty(s.rows);ck(cudaMemcpy(ty.data(),out.p,s.rows*sizeof(float),cudaMemcpyDeviceToHost));
    if(base!=tc || rbase!=rtc)throw std::runtime_error("tensor core LUT parity failed");
    for(unsigned i=0;i<s.rows;++i)if(ty[i]!=y[i])throw std::runtime_error("tensor core row parity failed");
    return {upload,compute,total,free,tensor_ms};
}
}
