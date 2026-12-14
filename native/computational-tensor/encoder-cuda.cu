#include "encoder-cuda.h"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>
#include <stdexcept>
#include <vector>
namespace roots::rct::encode_gpu {
namespace {
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> struct Buffer{
    T* p=nullptr;explicit Buffer(std::size_t n){if(n)check(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
    ~Buffer(){if(p)(void)cudaFree(p);}
    void upload(const T* x,std::size_t n){if(n)check(cudaMemcpy(p,x,n*sizeof(T),cudaMemcpyHostToDevice));}
    void download(T* x,std::size_t n){if(n)check(cudaMemcpy(x,p,n*sizeof(T),cudaMemcpyDeviceToHost));}
};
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
    if(!w||!dict||!initial||!scales||!ids||!blocks||blocks>32768||entries!=32||groups>1024||(groups&&!h))
        throw std::invalid_argument("GPU encoding assignment extent");
    check(cudaSetDevice(0));
    Buffer<float> dw(blocks*256);Buffer<signed char> dd(entries*4);
    Buffer<double> dh(std::size_t(groups)*16);Buffer<unsigned short> ds(blocks);
    Buffer<unsigned char> di(blocks*64);Buffer<unsigned> bad(1);
    dw.upload(w,blocks*256);dd.upload(dict,entries*4);dh.upload(h,std::size_t(groups)*16);ds.upload(initial,blocks);
    check(cudaMemset(bad.p,0,sizeof(unsigned)));
    assign_blocks<<<static_cast<unsigned>(blocks),64>>>(dw.p,dd.p,entries,dh.p,groups,ds.p,di.p,bad.p);
    check(cudaGetLastError());unsigned status=0;bad.download(&status,1);
    if(status)throw std::runtime_error("GPU encoding scale extent");
    ds.download(scales,blocks);di.download(ids,blocks*64);
}
void dense_reference(const float* w,const float* x,double* y,unsigned rows,unsigned cols,unsigned samples,void* stream){
    if(!w||!x||!y||!rows||rows>2048||!cols||cols>4096||!samples||samples>16||!stream)
        throw std::invalid_argument("GPU encoder dense reference extent");
    dense<<<dim3(rows,samples),128,0,reinterpret_cast<cudaStream_t>(stream)>>>(w,x,y,rows,cols);
    check(cudaGetLastError());
}
}
