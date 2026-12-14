#include "rax-reference.hpp"
#include <cuda_runtime.h>
#include <iostream>
#include <random>
using namespace roots::rax2;
void cu(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> struct Device{
    T* p=nullptr;std::size_t n;
    explicit Device(std::size_t count):n(count){if(n)cu(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
    ~Device(){if(p)cudaFree(p);}
    Device(const Device&)=delete;Device& operator=(const Device&)=delete;
    void upload(const std::vector<T>& v){need(v.size()==n,"device upload size");if(n)cu(cudaMemcpy(p,v.data(),n*sizeof(T),cudaMemcpyHostToDevice));}
    std::vector<T> read()const{std::vector<T> v(n);if(n)cu(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));return v;}
};
struct Event{cudaEvent_t e{};Event(){cu(cudaEventCreate(&e));}~Event(){cudaEventDestroy(e);}};
template<class W> __device__ int dot(W a,W b){
    int s=__dp4a(int(std::uint32_t(a)),int(std::uint32_t(b)),0);
    if constexpr(sizeof(W)==8)s=__dp4a(int(std::uint32_t(a>>32)),int(std::uint32_t(b>>32)),s);
    return s;
}
__device__ unsigned get_id(const std::uint8_t* p,std::size_t i,unsigned bits){
    if(!bits)return 0;
    std::size_t offset=i*bits;unsigned s=unsigned(offset%8);const auto* q=p+offset/8;
    unsigned v=q[0];if(s+bits>8)v|=unsigned(q[1])<<8;
    return (v>>s)&((1u<<bits)-1);
}
template<class W> __global__ void build(const W* d,const W* x,int* table,unsigned g,unsigned n){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<g*n)table[i]=dot(d[i%n],x[i/n]);
}
__device__ void write_sum(int v,int* y,int* sums){
    unsigned t=threadIdx.x;sums[t]=v;__syncthreads();
    for(unsigned n=64;n;n>>=1){if(t<n)sums[t]+=sums[t+n];__syncthreads();}
    if(!t)y[blockIdx.x]=sums[0];
}
__global__ void apply(const std::uint8_t* ids,const int* table,int* y,unsigned g,unsigned d,unsigned bits){
    __shared__ int sums[128];int v=0;std::size_t start=std::size_t(blockIdx.x)*g;
    for(unsigned k=threadIdx.x;k<g;k+=blockDim.x)v+=table[std::size_t(k)*d+get_id(ids,start+k,bits)];
    write_sum(v,y,sums);
}
template<class W> __global__ void direct(const W* w,const W* x,int* y,unsigned g){
    __shared__ int sums[128];int v=0;std::size_t start=std::size_t(blockIdx.x)*g;
    for(unsigned k=threadIdx.x;k<g;k+=blockDim.x)v+=dot(w[start+k],x[k]);
    write_sum(v,y,sums);
}
template<class W> std::vector<W> pack(const std::vector<std::int8_t>& a,unsigned rows,unsigned cols){
    constexpr unsigned l=sizeof(W);unsigned g=(cols+l-1)/l;
    std::vector<W> v(std::size_t(rows)*g);
    for(unsigned r=0;r<rows;++r)for(unsigned c=0;c<cols;++c)
        v[std::size_t(r)*g+c/l]|=W(std::uint8_t(a[std::size_t(r)*cols+c]))<<(8*(c%l));
    return v;
}
template<class F> double measure(F f,unsigned it){
    Event a,b;cu(cudaEventRecord(a.e));for(unsigned i=0;i<it;++i)f();
    cu(cudaEventRecord(b.e));cu(cudaEventSynchronize(b.e));
    float ms=0;cu(cudaEventElapsedTime(&ms,a.e,b.e));return double(ms)/it;
}
template<class W> void run(unsigned rows,unsigned cols,unsigned dict_n,bool bench){
    constexpr unsigned lanes=sizeof(W);
    std::mt19937 rng(123);std::vector<std::int8_t> vocab(dict_n*lanes),w(std::size_t(rows)*cols),x(cols);
    for(auto& v:vocab)v=std::int8_t(int(rng()%256)-128);
    for(unsigned r=0;r<rows;++r)for(unsigned c=0;c<cols;c+=lanes){
        unsigned k=rng()%dict_n;for(unsigned j=0;j<lanes&&c+j<cols;++j)w[std::size_t(r)*cols+c+j]=vocab[k*lanes+j];
    }
    auto m=compile(w,rows,cols,lanes,256);m.words=parse(archive(m.words));m.validate();
    auto baseline=pack<W>(w,rows,cols);unsigned groups=m.groups(),d=unsigned(m.words.dict.size());
    need(m.words.bits<=8,"GPU index width");
    std::vector<W> dict;for(U v:m.words.dict)dict.push_back(W(v));
    Device<W> dw(baseline.size()),dx(groups),dd(dict.size());
    Device<std::uint8_t> dp(m.words.data.size());
    Device<int> table(std::size_t(groups)*d),out(rows),control(rows);
    dw.upload(baseline);dd.upload(dict);dp.upload(m.words.data);
    auto ref=[&]{
        if(d){build<W><<<(groups*d+127)/128,128>>>(dd.p,dx.p,table.p,groups,d);
            cu(cudaGetLastError());apply<<<rows,128>>>(dp.p,table.p,out.p,groups,d,m.words.bits);}
        else direct<W><<<rows,128>>>(reinterpret_cast<const W*>(dp.p),dx.p,out.p,groups);
        cu(cudaGetLastError());
    };
    auto dense_gpu=[&]{direct<W><<<rows,128>>>(dw.p,dx.p,control.p,groups);cu(cudaGetLastError());};
    for(unsigned trial=0;trial<3;++trial){
        for(auto& v:x)v=std::int8_t(int(rng()%256)-128);
        dx.upload(pack<W>(x,1,cols));ref();dense_gpu();cu(cudaDeviceSynchronize());
        auto a=out.read(),b=control.read();auto c=dense(w,rows,cols,x);
        need(a==b,"GPU reference/dense parity");for(unsigned i=0;i<rows;++i)need(I(a[i])==c[i],"GPU/CPU parity");
    }
    if(bench){
        double rt=measure(ref,30),dt=measure(dense_gpu,30);
        need(out.read()==control.read(),"timed parity");
        std::cout<<"gpu_matrix rows="<<rows<<" cols="<<cols<<" lanes="<<lanes<<" dictionary="<<d
         <<" weight_bytes="<<dp.n+dd.n*sizeof(W)<<" dense_bytes="<<dw.n*sizeof(W)
         <<" lut_scratch_bytes="<<table.n*sizeof(int)<<" reference_ms="<<rt<<" native_dp4a_ms="<<dt
         <<" ratio="<<dt/rt<<" parity=yes\n";
    }else std::cout<<"gpu_shape="<<rows<<"x"<<cols<<" lanes="<<lanes<<" dictionary="<<d<<" parity=yes\n";
}
int main(){
    try{
        int count=0;cu(cudaGetDeviceCount(&count));need(count>0,"no CUDA device");
        cudaDeviceProp p{};cu(cudaGetDeviceProperties(&p,0));std::cout<<"gpu="<<p.name<<"\n";
        run<std::uint32_t>(257,509,17,false);
        run<std::uint64_t>(257,509,17,false);
        run<std::uint32_t>(257,509,500,false);
        run<std::uint32_t>(128,512,1,false);
        run<std::uint32_t>(4096,4096,32,true);
        std::cout<<"rax_reference_gpu_validated=yes\n";return 0;
    }catch(const std::exception&e){std::cerr<<"FAIL: "<<e.what()<<"\n";return 1;}
}
