#include <cuda_runtime.h>
#include "rcp-rvq-assembly.h"
#include "resident-graph.h"
#include <chrono>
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

namespace roots::rct::assembly {
namespace {
using Clock=std::chrono::steady_clock;
double host_ms(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
struct StreamOwner {
    cudaStream_t p=nullptr;
    StreamOwner(){ck(cudaStreamCreateWithFlags(&p,cudaStreamNonBlocking));}
    ~StreamOwner(){if(p)cudaStreamDestroy(p);}
};
struct GraphOwner {
    cudaGraph_t graph=nullptr;cudaGraphExec_t exec=nullptr;
    ~GraphOwner(){if(exec)cudaGraphExecDestroy(exec);if(graph)cudaGraphDestroy(graph);}
};
struct ResidentWeights{
    Shape s;bool wide;
    DeviceStream c,e,sc;
    Device<I8> d,rd;
    explicit ResidentWeights(const Object& o):s(o.shape),wide(o.scales.wide),
      c(o.codes),e(o.extra),sc(o.scales.stream){
        d.alloc(o.dict.size());rd.alloc(o.residual.size());
        c.upload(o.codes);e.upload(o.extra);sc.upload(o.scales.stream);
        d.upload(o.dict);rd.upload(o.residual);
    }
};
__global__ void float_lut(const I8* dict,const float* x,float* lut,unsigned groups,unsigned entries){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=groups*entries)return;
    unsigned g=i/entries,j=i%entries;
    float v=0;
    for(unsigned z=0;z<4;++z)v=fmaf(float(dict[j*4+z]),x[g*4+z],v);
    lut[i]=v;
}
template<unsigned B,bool Dense>
__global__ void float_project(PageView c,PageView e,PageView sc,bool wide,const float* lut,
    const float* rlut,float* y,unsigned tiles,unsigned corrections,unsigned extra_bytes,bool relu){
    const unsigned row=blockIdx.x,lane=threadIdx.x%32,warp=threadIdx.x/32;
    constexpr unsigned entries=1u<<B;
    float sum=0;
    for(unsigned t=warp;t<tiles;t+=4){
        unsigned b=row*tiles+t,g=t*64+lane,at=b*(8*B);
        float v=lut[g*entries+c.bits(at,lane,B)]+lut[(g+32)*entries+c.bits(at,lane+32,B)];
        if(corrections){
            unsigned pos=b*extra_bytes;
            if(Dense){
                v+=rlut[g*16+e.bits(pos,lane,4)]+rlut[(g+32)*16+e.bits(pos,lane+32,4)];
            }else{
                for(unsigned j=lane;j<corrections;j+=32){
                    unsigned id=e.bits(pos,j,10);
                    v+=rlut[(t*64+(id>>4))*16+(id&15)];
                }
            }
        }
        for(unsigned step=16;step;step>>=1)v+=__shfl_down_sync(0xffffffff,v,step);
        if(!lane){auto s=scale_at(sc,b,wide);sum+=ldexpf(v*float(64+(s&127)),int(s>>7)-262);}
    }
    __shared__ float partial[4];
    if(!lane)partial[warp]=sum;
    __syncthreads();
    if(!threadIdx.x){
        float v=(partial[0]+partial[1])+(partial[2]+partial[3]);
        y[row]=relu?fmaxf(v,0.0f):v;
    }
}
template<unsigned B,bool D>
void project_launch(const ResidentWeights& o,const float* lut,const float* rlut,float* y,bool relu,cudaStream_t stream){
    auto s=o.s;
    float_project<B,D><<<s.rows,128,0,stream>>>(o.c.view(),o.e.view(),o.sc.view(),o.wide,lut,rlut,y,
        s.tiles(),s.corrections,s.extra_bytes(),relu);
}
int choose_5080(){
    int n=0;ck(cudaGetDeviceCount(&n));
    for(int i=0;i<n;++i){cudaDeviceProp p{};ck(cudaGetDeviceProperties(&p,i));
        if(p.major==12&&std::string(p.name).find("5080")!=std::string::npos)return i;}
    throw std::runtime_error("RTX 5080 unavailable");
}
}
struct ResidentGraph::Impl {
    GraphPlan plan;
    GraphMetrics m;
    int device;
    // Device selected before these owners are constructed; no pointer mutation
    // after capture. Destruction order retires graph before allocations.
    StreamOwner stream;
    std::vector<std::unique_ptr<ResidentWeights>> weights;
    std::vector<std::unique_ptr<Device<float>>> activation;
    Device<float> lut,rlut;
    GraphOwner graph;
    Impl(const std::vector<Object>& objects,GraphPlan p,int dev):plan(std::move(p)),device(dev),weights(objects.size()){
        const auto t=Clock::now();
        unsigned nl=0,nr=0;
        auto alloc_activation=[&](unsigned n){auto a=std::make_unique<Device<float>>();a->alloc(n);activation.push_back(std::move(a));};
        alloc_activation(plan.input_cols);
        for(auto st:plan.stages){
            const auto& o=objects[st.object];auto s=o.shape;
            if(!weights[st.object]){
                weights[st.object]=std::make_unique<ResidentWeights>(o);
                m.weight_upload_bytes+=o.bytes();
            }
            alloc_activation(s.rows);
            nl=std::max(nl,s.groups()*s.entries());
            if(s.corrections)nr=std::max(nr,s.groups()*16);
        }
        lut.alloc(nl);rlut.alloc(nr);
        m.weight_resident_bytes=plan.weight_bytes;m.scratch_bytes=plan.scratch_bytes;
        m.bind_ms=host_ms(t);
        const auto c=Clock::now();
        // Prime the actual kernels before capture to avoid lazy module loads
        // inside capture. Input contents are defined, and nothing is published.
        ck(cudaMemsetAsync(activation.front()->p,0,plan.input_cols*sizeof(float),stream.p));
        submit();ck(cudaGetLastError());ck(cudaStreamSynchronize(stream.p));
        ck(cudaStreamBeginCapture(stream.p,cudaStreamCaptureModeThreadLocal));
        try{
            submit();ck(cudaGetLastError());
            ck(cudaStreamEndCapture(stream.p,&graph.graph));
        }catch(...){
            cudaGraph_t abandoned=nullptr;
            (void)cudaStreamEndCapture(stream.p,&abandoned);
            if(abandoned)cudaGraphDestroy(abandoned);
            throw;
        }
        ck(cudaGraphInstantiate(&graph.exec,graph.graph,0));
        m.capture_ms=host_ms(c);
    }
    void submit(){
        for(unsigned i=0;i<plan.stages.size();++i){
            const auto st=plan.stages[i];const auto& o=*weights[st.object];auto s=o.s;
            auto* x=activation[i]->p;auto* y=activation[i+1]->p;
            float_lut<<<(s.groups()*s.entries()+255)/256,256,0,stream.p>>>(o.d.p,x,lut.p,s.groups(),s.entries());
            if(s.corrections)float_lut<<<(s.groups()*16+255)/256,256,0,stream.p>>>(o.rd.p,x,rlut.p,s.groups(),16);
            if(s.bits==4){
                if(s.corrections==64)project_launch<4,true>(o,lut.p,rlut.p,y,st.relu,stream.p);
                else project_launch<4,false>(o,lut.p,rlut.p,y,st.relu,stream.p);
            }else{
                if(s.corrections==64)project_launch<5,true>(o,lut.p,rlut.p,y,st.relu,stream.p);
                else project_launch<5,false>(o,lut.p,rlut.p,y,st.relu,stream.p);
            }
        }
    }
    ~Impl(){
        // Synchronous public calls ensure no work remains. Re-select the
        // owning device even if unrelated caller code changed it.
        (void)cudaSetDevice(device);(void)cudaStreamSynchronize(stream.p);
    }
};
ResidentGraph::ResidentGraph(const std::vector<Object>& objects,const std::vector<Stage>& stages,std::size_t budget){
    auto plan=compile_graph(objects,stages,budget);
    const int dev=choose_5080();ck(cudaSetDevice(dev));
    std::size_t free=0,total=0;ck(cudaMemGetInfo(&free,&total));
    if(plan.weight_bytes+plan.scratch_bytes>free)throw std::length_error("RCT graph available VRAM");
    impl_=std::make_unique<Impl>(objects,std::move(plan),dev);
}
ResidentGraph::~ResidentGraph()=default;
GraphRun ResidentGraph::run(const std::vector<float>& input,unsigned repeat,bool replay){
    auto& g=*impl_;
    if(input.size()!=g.plan.input_cols||!repeat||repeat>10000)throw std::invalid_argument("RCT graph run geometry");
    for(float v:input)if(!std::isfinite(v))throw std::invalid_argument("RCT graph nonfinite input");
    ck(cudaSetDevice(g.device));
    GraphRun result;result.output.resize(g.plan.output_rows);
    Event start,end;
    try{
        ck(cudaMemcpyAsync(g.activation.front()->p,input.data(),input.size()*sizeof(float),cudaMemcpyHostToDevice,g.stream.p));
        g.m.activation_upload_bytes+=input.size()*sizeof(float);
        ck(cudaEventRecord(start.e,g.stream.p));
        for(unsigned i=0;i<repeat;++i){
            if(replay){ck(cudaGraphLaunch(g.graph.exec,g.stream.p));++g.m.graph_launches;}
            else{g.submit();ck(cudaGetLastError());++g.m.ordinary_launches;}
            ++g.m.submissions;
        }
        ck(cudaEventRecord(end.e,g.stream.p));
        result.mean_device_ms=elapsed(start,end)/repeat;
        ck(cudaMemcpyAsync(result.output.data(),g.activation.back()->p,result.output.size()*sizeof(float),cudaMemcpyDeviceToHost,g.stream.p));
        ck(cudaStreamSynchronize(g.stream.p));
        g.m.output_download_bytes+=result.output.size()*sizeof(float);
    }catch(...){if(cudaStreamSynchronize(g.stream.p)!=cudaSuccess)std::abort();throw;}
    for(float v:result.output)if(!std::isfinite(v))throw std::runtime_error("RCT graph nonfinite output");
    return result;
}
GraphMetrics ResidentGraph::metrics()const{return impl_->m;}
}
