#include <cuda_runtime.h>
#include "rcp-rvq-assembly.h"
#include <string>
namespace roots::rct::assembly {
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T>struct Device {
    T* p=nullptr;
    Device()=default;
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
    ~Device(){if(p)cudaFree(p);}
    void alloc(std::size_t n){if(n)ck(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
    void upload(const std::vector<T>& h){
        if(!h.empty())ck(cudaMemcpy(p,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice));
    }
};
struct Event{cudaEvent_t e{};Event(){ck(cudaEventCreate(&e));}~Event(){cudaEventDestroy(e);}
    void mark(){ck(cudaEventRecord(e));}};
static float elapsed(Event&a,Event&b){float t;ck(cudaEventSynchronize(b.e));ck(cudaEventElapsedTime(&t,a.e,b.e));return t;}
struct DeviceStream {
    Device<word> data,offsets;Device<rcp::page_desc> desc;
    explicit DeviceStream(const Stream& s){
        data.alloc(s.compressed?s.packed.payload.size():s.raw.size());
        if(s.compressed){desc.alloc(s.packed.desc.size());offsets.alloc(s.packed.offset.size());}
    }
    std::size_t upload(const Stream& s){
        if(s.compressed){data.upload(s.packed.payload);desc.upload(s.packed.desc);offsets.upload(s.packed.offset);}
        else data.upload(s.raw);
        return s.bytes();
    }
    PageView view()const{return {data.p,desc.p,offsets.p};}
};
__global__ void make_lut(const int* dict,const int* x,int* lut,unsigned count,unsigned entries){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count*entries)lut[i]=__dp4a(dict[i%entries],x[i/entries],0);
}
template<unsigned B,bool Dense,bool Relu>
__global__ void run(PageView c,PageView e,PageView sc,bool wide,const int* lut,
                    const int* rlut,float* y,unsigned tiles,unsigned corrections,unsigned extra_bytes){
    unsigned row=blockIdx.x,lane=threadIdx.x%32,warp=threadIdx.x/32;
    constexpr unsigned entries=1u<<B;
    float sum=0;
    for(unsigned t=warp;t<tiles;t+=4){
        unsigned b=row*tiles+t,g=t*64+lane;
        const unsigned at=b*(8*B);
        int p=lut[g*entries+c.bits(at,lane,B)]+lut[(g+32)*entries+c.bits(at,lane+32,B)];
        if(corrections){
            const unsigned at=b*extra_bytes;
            // Dense is a template constant; use explicit compound statements
            // to avoid nvcc's discarded-statement parsing issue.
            if (Dense) {
                p += rlut[g*16+e.bits(at,lane,4)] + rlut[(g+32)*16+e.bits(at,lane+32,4)];
            } else {
                for(unsigned j=lane;j<corrections;j+=32) {
                    const unsigned v=e.bits(at,j,10);
                    p += rlut[(t*64+(v>>4))*16+(v&15)];
                }
            }
        }
        for(unsigned step=16;step;step>>=1)p+=__shfl_down_sync(0xffffffff,p,step);
        if(!lane){auto s=scale_at(sc,b,wide);sum+=ldexpf(float(p)*float(64+(s&127)),int(s>>7)-262);}
    }
    __shared__ float partial[4];
    if(!lane)partial[warp]=sum;__syncthreads();
    if(!threadIdx.x){
        float v=(partial[0]+partial[1])+(partial[2]+partial[3]);
        if (Relu) {
            v=fmaxf(v,0.0f);
        }
        y[row]=v;
    }
}
template<unsigned B,bool D>
static void dispatch(bool relu,Shape s,PageView c,PageView e,PageView sc,bool wide,const int* lut,const int* rlut,float* out){
    if(relu)run<B,D,true><<<s.rows,128>>>(c,e,sc,wide,lut,rlut,out,s.tiles(),s.corrections,s.extra_bytes());
    else run<B,D,false><<<s.rows,128>>>(c,e,sc,wide,lut,rlut,out,s.tiles(),s.corrections,s.extra_bytes());
}
GPUResult execute_gpu(const Plan& p,const Object& o,const std::vector<I8>& x){
    check_bind(p,o,x.size());
    int n=0,device=-1;ck(cudaGetDeviceCount(&n));
    for(int i=0;i<n;++i){cudaDeviceProp v{};ck(cudaGetDeviceProperties(&v,i));
        if(v.major==12&&std::string(v.name).find("5080")!=std::string::npos){device=i;break;}}
    if(device<0)throw std::runtime_error("RTX 5080 not found");
    ck(cudaSetDevice(device));auto s=o.shape;
    DeviceStream c(o.codes),e(o.extra),sc(o.scales.stream);
    Device<I8> d,rd,a;Device<int> lut,rlut;Device<float> y;
    d.alloc(o.dict.size());rd.alloc(o.residual.size());a.alloc(x.size());
    lut.alloc(s.groups()*s.entries());rlut.alloc(s.groups()*16);y.alloc(s.rows);
    Event begin,end;begin.mark();
    std::size_t bytes=c.upload(o.codes)+e.upload(o.extra)+sc.upload(o.scales.stream);
    d.upload(o.dict);rd.upload(o.residual);bytes+=o.dict.size()+o.residual.size();
    end.mark();double upload=elapsed(begin,end);a.upload(x);
    auto launch=[&]{
        make_lut<<<(s.groups()*s.entries()+255)/256,256>>>(reinterpret_cast<const int*>(d.p),reinterpret_cast<const int*>(a.p),lut.p,s.groups(),s.entries());
        if(s.corrections)make_lut<<<(s.groups()*16+255)/256,256>>>(reinterpret_cast<const int*>(rd.p),reinterpret_cast<const int*>(a.p),rlut.p,s.groups(),16);
        const auto cv=c.view(),ev=e.view(),sv=sc.view();
        if(s.bits==4){
            if(s.corrections==64)dispatch<4,true>(p.relu,s,cv,ev,sv,o.scales.wide,lut.p,rlut.p,y.p);
            else dispatch<4,false>(p.relu,s,cv,ev,sv,o.scales.wide,lut.p,rlut.p,y.p);
        }else{
            if(s.corrections==64)dispatch<5,true>(p.relu,s,cv,ev,sv,o.scales.wide,lut.p,rlut.p,y.p);
            else dispatch<5,false>(p.relu,s,cv,ev,sv,o.scales.wide,lut.p,rlut.p,y.p);
        }
    };
    launch();ck(cudaGetLastError());ck(cudaDeviceSynchronize());
    begin.mark();for(unsigned i=0;i<40;++i)launch();ck(cudaGetLastError());end.mark();
    double compute=elapsed(begin,end)/40;
    std::vector<float> out(s.rows);ck(cudaMemcpy(out.data(),y.p,out.size()*sizeof(float),cudaMemcpyDeviceToHost));
    return {upload,compute,bytes,std::move(out)};
}
}
