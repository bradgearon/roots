#include <cuda_runtime.h>
#include "rcp-rvq-assembly.h"
#include "resident-graph.h"
#include "fabric-paged.h"
#include "expert-pipeline.h"
#include "ffn-executable.h"
#include "whole-matrix.h"
#include "packed-matrix-image.h"
#include "../rax-reference/generic-operation-memo.cuh"
#include "runtime-batch-workspace.h"
#include <mutex>
#include "../memory-fabric/native-cuda-provider.h"
#include "../memory-fabric/packed-dma-upload.h"
#include <chrono>
#include <string>
#include <cstdlib>
#include <cstdio>
#include <cstring>
namespace roots::rct::assembly {
static thread_local std::uint64_t rwm_direct_batches=0,rwm_direct_tokens=0;
extern "C" void roots_rct_batch_counters(std::uint64_t* launches,std::uint64_t* tokens){if(launches)*launches=rwm_direct_batches;if(tokens)*tokens=rwm_direct_tokens;}
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T>struct Device {
    T* p=nullptr;
    bool owns=true;
    Device()=default;
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
    ~Device(){if(p&&owns)cudaFree(p);}
    void alloc(std::size_t n){if(n)ck(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
    void bind(U8* base,std::size_t extent,PackedSpan r){
        ffn_require(!p&&r.offset<=extent&&r.bytes<=extent-r.offset&&r.offset%alignof(T)==0&&r.bytes%sizeof(T)==0,"packed device binding");
        owns=false;p=r.bytes?reinterpret_cast<T*>(base+r.offset):nullptr;
    }
    void upload(const std::vector<T>& h,roots::memory::packed_dma_upload* dma=nullptr){
        if(h.empty())return;
        if(dma)dma->append(p,h.data(),h.size()*sizeof(T));
        else ck(cudaMemcpy(p,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice));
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
    DeviceStream(U8* base,std::size_t bytes,const PackedStreamLayout& layout){
        data.bind(base,bytes,layout.data);desc.bind(base,bytes,layout.descriptors);offsets.bind(base,bytes,layout.offsets);
    }
    std::size_t upload(const Stream& s,roots::memory::packed_dma_upload* dma=nullptr){
        if(s.compressed){data.upload(s.packed.payload,dma);desc.upload(s.packed.desc,dma);offsets.upload(s.packed.offset,dma);}
        else data.upload(s.raw,dma);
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
    explicit ResidentWeights(const Object& o,bool defer_upload=false):s(o.shape),wide(o.scales.wide),
      c(o.codes),e(o.extra),sc(o.scales.stream){
        d.alloc(o.dict.size());rd.alloc(o.residual.size());
        if(!defer_upload)upload(o);
    }
    ResidentWeights(const Object& o,U8* base,std::size_t bytes,const PackedTileLayout& t):s(o.shape),wide(o.scales.wide),
      c(base,bytes,t.codes),e(base,bytes,t.extra),sc(base,bytes,t.scales){
        d.bind(base,bytes,t.dict);rd.bind(base,bytes,t.residual);
    }
    void upload(const Object& o,roots::memory::packed_dma_upload* dma=nullptr){
        c.upload(o.codes,dma);e.upload(o.extra,dma);sc.upload(o.scales.stream,dma);
        d.upload(o.dict,dma);rd.upload(o.residual,dma);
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

namespace roots::rct::assembly {
namespace mem=roots::memory;
namespace {
template<class T>const T* image_ptr(CUdeviceptr base,ImageRange r,std::size_t n){
    if(!r.bytes)return nullptr;
    if(r.offset>n||r.bytes>n-r.offset||r.offset%alignof(T)||r.bytes%sizeof(T))
        throw std::invalid_argument("RCT image span");
    return reinterpret_cast<const T*>(base+r.offset);
}
PageView image_view(CUdeviceptr base,const ImageStream& s,std::size_t n){
    return {image_ptr<word>(base,s.data,n),image_ptr<rcp::page_desc>(base,s.desc,n),image_ptr<word>(base,s.offsets,n)};
}
struct BorrowedWeights{
    Shape s;bool wide;PageView c,e,sc;const I8* d;const I8* rd;
};
BorrowedWeights borrow(const ImageLayout& l,CUdeviceptr ptr,std::size_t n){
    if(n!=l.bytes)throw std::invalid_argument("RCT image lease extent");
    return {l.shape,l.wide,image_view(ptr,l.codes,n),image_view(ptr,l.extra,n),image_view(ptr,l.scales,n),
        image_ptr<I8>(ptr,l.dict,n),image_ptr<I8>(ptr,l.residual,n)};
}
template<unsigned B,bool D>
void borrowed_launch(const BorrowedWeights& o,const float* lut,const float* rlut,float* y,bool relu,cudaStream_t stream){
    auto s=o.s;
    float_project<B,D><<<s.rows,128,0,stream>>>(o.c,o.e,o.sc,o.wide,lut,rlut,y,
        s.tiles(),s.corrections,s.extra_bytes(),relu);
}
void borrowed_submit(const std::vector<BorrowedWeights>& w,const std::vector<Stage>& stages,
    const std::vector<std::unique_ptr<Device<float>>>& activation,Device<float>& lut,Device<float>& rlut,cudaStream_t stream){
    for(unsigned i=0;i<stages.size();++i){
        const auto st=stages[i];const auto& o=w[i];auto s=o.s;
        auto* x=activation[i]->p;auto* y=activation[i+1]->p;
        float_lut<<<(s.groups()*s.entries()+255)/256,256,0,stream>>>(o.d,x,lut.p,s.groups(),s.entries());
        if(s.corrections)float_lut<<<(s.groups()*16+255)/256,256,0,stream>>>(o.rd,x,rlut.p,s.groups(),16);
        if(s.bits==4){
            if(s.corrections==64)borrowed_launch<4,true>(o,lut.p,rlut.p,y,st.relu,stream);
            else borrowed_launch<4,false>(o,lut.p,rlut.p,y,st.relu,stream);
        }else{
            if(s.corrections==64)borrowed_launch<5,true>(o,lut.p,rlut.p,y,st.relu,stream);
            else borrowed_launch<5,false>(o,lut.p,rlut.p,y,st.relu,stream);
        }
    }
}
}
struct FabricPagedGraph::Impl {
    // The queue drains and releases allocations before the native engine or
    // primary context are destroyed.
    std::vector<ImageSource> sources;
    std::shared_ptr<mem::native_cuda_context> ctx;
    std::shared_ptr<mem::native_cuda_engine> engine;
    std::unique_ptr<mem::tiered_residency> cache;
    std::size_t scratch_budget,device_budget;
    PagerMetrics own;
    Impl(std::vector<ImageSource> src,std::size_t rb,std::size_t db,std::size_t sb):sources(std::move(src)),scratch_budget(sb),device_budget(db){
        if(sources.empty()||sources.size()>4096||!rb||!db||!sb)throw std::invalid_argument("RCT paged catalog");
        int dev=choose_5080();ck(cudaSetDevice(dev));
        std::size_t free=0,total=0;ck(cudaMemGetInfo(&free,&total));
        if(db>free||sb>free-db)throw std::length_error("RCT paged VRAM budget");
        ctx=std::make_shared<mem::native_cuda_context>(dev);
        engine=std::make_shared<mem::native_cuda_engine>(ctx);
        cache=std::make_unique<mem::tiered_residency>("ram",std::make_shared<mem::native_cuda_provider>(ctx,true),rb,
            "gpu",std::make_shared<mem::native_cuda_provider>(ctx,false),db,4096,
            [engine=engine](mem::fabric& f,const mem::address& src,const mem::address& dst,mem::bytes n){return engine->promote(f,src,dst,n);});
        for(const auto& s:sources){
            auto layout=s.layout;auto path=s.path;
            if(!layout.bytes||layout.bytes>rb||s.version.empty()||path.empty())throw std::invalid_argument("RCT paged source");
            (void)compile({layout.shape,{Op::matvec_rvq}});
            cache->register_source(s.version,layout.bytes,[layout,path](mem::fabric& f,const std::string& hw,mem::bytes offset,mem::bytes length){
                if(offset||length!=layout.bytes)throw std::invalid_argument("RCT immutable image range");
                // Fail before allocating on size mismatch. The source is trusted
                // local immutable data; check the exact bytes before publication.
                if(std::filesystem::file_size(path)!=length)throw std::runtime_error("RCT image file extent");
                auto a=f.load_file(hw,path);
                try{
                    if(f.remaining(a)!=length)throw std::runtime_error("RCT image load extent");
                    f.with_allocation(a,length,[&](mem::allocation& raw,mem::bytes off,mem::bytes n){
                        auto* host=dynamic_cast<mem::native_cuda_ram*>(&raw);
                        if(!host||fingerprint(host->mapped_write(off,n),mem::host_size(n))!=layout.fingerprint)
                            throw std::runtime_error("RCT image integrity mismatch");
                    });
                }catch(...){f.release(a);throw;}
                return a;
            }).get();
            cache->register_region(s.version,s.version,0,layout.bytes).get();
        }
    }
};
FabricPagedGraph::FabricPagedGraph(std::vector<ImageSource> sources,std::size_t ram_budget,std::size_t device_budget,std::size_t scratch_budget)
    :p_(std::make_unique<Impl>(std::move(sources),ram_budget,device_budget,scratch_budget)){}
FabricPagedGraph::~FabricPagedGraph()=default;
PagedResult FabricPagedGraph::run(const std::vector<Stage>& stages,const std::vector<float>& input,unsigned repeats){
    auto& g=*p_;
    if(stages.empty()||stages.size()>32||!repeats||repeats>10000)throw std::invalid_argument("RCT paged graph extent");
    for(float v:input)if(!std::isfinite(v))throw std::invalid_argument("RCT paged nonfinite input");
    std::vector<std::string> keys;
    std::vector<unsigned> unique,indices;
    unsigned dim=unsigned(input.size()),nl=0,nr=0;
    std::size_t weights=0,scratch=input.size()*sizeof(float);
    for(auto st:stages){
        if(st.object>=g.sources.size())throw std::invalid_argument("RCT paged graph object");
        const auto& o=g.sources[st.object];auto s=o.layout.shape;
        if(dim!=s.cols)throw std::invalid_argument("RCT paged graph shape");
        dim=s.rows;scratch+=dim*sizeof(float);
        nl=std::max(nl,s.groups()*s.entries());if(s.corrections)nr=std::max(nr,s.groups()*16);
        auto it=std::find(unique.begin(),unique.end(),st.object);
        if(it==unique.end()){
            indices.push_back(unsigned(unique.size()));unique.push_back(st.object);keys.push_back(o.version);
            if(o.layout.bytes>g.device_budget-weights)throw std::length_error("RCT paged weights exceed budget");
            weights+=o.layout.bytes;
        }else indices.push_back(unsigned(it-unique.begin()));
    }
    scratch+=(nl+nr)*sizeof(float);
    if(scratch>g.scratch_budget)throw std::length_error("RCT paged scratch budget");
    PagedResult result;result.output.resize(dim);
    // use_many protects all requested cache entries; with_allocations resolves
    // them atomically. No pointers or CUDA Graph survive the synchronous callback.
    g.cache->use_many(keys,mem::tiered_residency::tier::device,[&](mem::fabric& f,const std::vector<mem::tiered_residency::region_view>& regions){
        std::vector<mem::fabric::native_binding> bindings;
        for(const auto& r:regions)bindings.push_back({r.location,r.length,false});
        f.with_allocations(bindings,[&](const std::vector<mem::fabric::native_span>& spans){
            mem::native_cuda_context::scope scope(*g.ctx);
            std::vector<BorrowedWeights> w;w.reserve(stages.size());
            for(unsigned i=0;i<stages.size();++i){
                const auto& sp=spans.at(indices[i]);auto* a=dynamic_cast<mem::native_cuda_buffer*>(sp.data);
                if(!a||a->context()!=g.ctx.get())throw std::invalid_argument("RCT paged native provider");
                w.push_back(borrow(g.sources[stages[i].object].layout,a->native_range(sp.offset,sp.length),mem::host_size(sp.length)));
            }
            StreamOwner stream;
            std::vector<std::unique_ptr<Device<float>>> activation;
            auto alloc=[&](unsigned n){auto a=std::make_unique<Device<float>>();a->alloc(n);activation.push_back(std::move(a));};
            alloc(unsigned(input.size()));for(auto& o:w)alloc(o.s.rows);
            Device<float> lut,rlut;lut.alloc(nl);rlut.alloc(nr);
            GraphOwner graph;Event begin,end;
            auto submit=[&]{borrowed_submit(w,stages,activation,lut,rlut,stream.p);};
            bool capturing=false;
            try{
                ck(cudaMemcpyAsync(activation.front()->p,input.data(),input.size()*sizeof(float),cudaMemcpyHostToDevice,stream.p));
                // Prime kernel modules before capture.
                submit();ck(cudaGetLastError());ck(cudaStreamSynchronize(stream.p));
                ck(cudaStreamBeginCapture(stream.p,cudaStreamCaptureModeThreadLocal));capturing=true;
                submit();ck(cudaGetLastError());
                auto status=cudaStreamEndCapture(stream.p,&graph.graph);capturing=false;ck(status);
                ck(cudaGraphInstantiate(&graph.exec,graph.graph,0));
                ck(cudaEventRecord(begin.e,stream.p));
                for(unsigned i=0;i<repeats;++i)ck(cudaGraphLaunch(graph.exec,stream.p));
                ck(cudaEventRecord(end.e,stream.p));result.device_ms=elapsed(begin,end)/repeats;
                ck(cudaMemcpyAsync(result.output.data(),activation.back()->p,result.output.size()*sizeof(float),cudaMemcpyDeviceToHost,stream.p));
                ck(cudaStreamSynchronize(stream.p));
            }catch(...){
                if(capturing){cudaGraph_t abandoned=nullptr;(void)cudaStreamEndCapture(stream.p,&abandoned);if(abandoned)cudaGraphDestroy(abandoned);}
                if(cudaStreamSynchronize(stream.p)!=cudaSuccess)std::abort();
                throw;
            }
            // GraphOwner is destroyed before borrowed weights can be evicted.
        });
    }).get();
    for(float v:result.output)if(!std::isfinite(v))throw std::runtime_error("RCT paged nonfinite output");
    g.own.input_bytes+=input.size()*sizeof(float);g.own.output_bytes+=result.output.size()*sizeof(float);
    ++g.own.requests;g.own.replays+=repeats;
    return result;
}
PagerMetrics FabricPagedGraph::metrics()const{
    auto m=p_->cache->stats().get();auto r=p_->own;
    r.source_bytes=m.source_bytes;r.promoted_bytes=m.promoted_bytes;r.provider_copy_bytes=m.provider_copy_bytes;
    r.ram_bytes=m.ram_bytes;r.device_bytes=m.device_bytes;r.device_hits=m.device_hits;
    r.device_evictions=m.device_evictions;r.ram_evictions=m.ram_evictions;return r;
}
void FabricPagedGraph::trim_device(){p_->cache->trim(mem::tiered_residency::tier::device).get();}
void FabricPagedGraph::trim_ram(){p_->cache->trim(mem::tiered_residency::tier::ram).get();}
}

namespace roots::rct::assembly {
namespace {
struct StepEvents {
    Event copy_begin,copy_end,compute_begin,compute_end;
};
struct Interval {double start,end;};
double intersect(const std::vector<Interval>& a,const std::vector<Interval>& b){
    double total=0;std::size_t i=0,j=0;
    while(i<a.size()&&j<b.size()){
        total+=std::max(0.0,std::min(a[i].end,b[j].end)-std::max(a[i].start,b[j].start));
        if(a[i].end<=b[j].end)++i;else ++j;
    }
    return total;
}
}
ExpertPipelineResult run_expert_pipeline(const std::vector<ImageSource>& experts,const ImageSource& shared,
    const std::vector<unsigned>& trace,const std::vector<float>& input,
    std::size_t ram_budget,std::size_t device_budget,std::size_t scratch_budget){
    if(experts.size()<3||experts.size()>16||trace.empty()||trace.size()>128||!ram_budget||!device_budget||!scratch_budget)
        throw std::invalid_argument("RCT pipeline extent");
    const auto shape=experts.front().layout.shape;
    const auto tail=shared.layout.shape;
    if(input.size()!=shape.cols||tail.cols!=shape.rows)throw std::invalid_argument("RCT pipeline input geometry");
    for(float x:input)if(!std::isfinite(x))throw std::invalid_argument("RCT pipeline input finite");
    ExpertPipelineResult result;
    unsigned nl=tail.groups()*tail.entries(),nr=tail.corrections?tail.groups()*16:0;
    std::size_t cap=0;
    std::vector<ImageSource> all=experts;all.push_back(shared);
    for(unsigned i=0;i<all.size();++i){
        const auto& src=all[i];auto s=src.layout.shape;
        (void)compile({s,{Op::matvec_rvq}});
        if(!src.layout.bytes||src.version.empty()||src.path.empty()||src.layout.bytes>ram_budget-result.source_bytes)
            throw std::length_error("RCT pipeline RAM budget or source");
        result.source_bytes+=src.layout.bytes;
        if(i<experts.size()){
            if(s.rows!=shape.rows||s.cols!=shape.cols)throw std::invalid_argument("RCT pipeline heterogeneous geometry");
            cap=std::max(cap,src.layout.bytes);
        }
        nl=std::max(nl,s.groups()*s.entries());
        if(s.corrections)nr=std::max(nr,s.groups()*16);
    }
    for(unsigned e:trace)if(e>=experts.size())throw std::invalid_argument("RCT pipeline trace object");
    if(shared.layout.bytes>device_budget||cap>(device_budget-shared.layout.bytes)/2)
        throw std::length_error("RCT pipeline slot budget");
    result.slot_bytes=2*cap+shared.layout.bytes;
    result.scratch_bytes=sizeof(float)*(std::size_t(shape.cols)+shape.rows+tail.rows+nl+nr+trace.size()*tail.rows);
    if(result.scratch_bytes>scratch_budget)throw std::length_error("RCT pipeline scratch budget");
    const int dev=choose_5080();ck(cudaSetDevice(dev));
    std::size_t free=0,total=0;ck(cudaMemGetInfo(&free,&total));
    if(result.slot_bytes>free||result.scratch_bytes>free-result.slot_bytes)
        throw std::length_error("RCT pipeline VRAM capacity");
    auto ctx=std::make_shared<mem::native_cuda_context>(dev);
    mem::fabric fabric;
    fabric.add_device("ram",std::make_shared<mem::native_cuda_provider>(ctx,true),ram_budget);
    fabric.add_device("gpu",std::make_shared<mem::native_cuda_provider>(ctx,false),device_budget);
    std::vector<mem::address> host_addresses,requests;
    std::vector<mem::fabric::native_binding> bindings;
    for(const auto& src:all){
        if(std::filesystem::file_size(src.path)!=src.layout.bytes)throw std::runtime_error("RCT pipeline image extent");
        auto a=fabric.load_file("ram",src.path);
        if(fabric.remaining(a)!=src.layout.bytes)throw std::runtime_error("RCT pipeline source size");
        host_addresses.push_back(a);bindings.push_back({a,src.layout.bytes,false});
    }
    for(unsigned e:trace)requests.push_back(host_addresses[e]);
    for(unsigned i=0;i<2;++i)bindings.push_back({fabric.allocate("gpu",cap),cap,true});
    bindings.push_back({fabric.allocate("gpu",shared.layout.bytes),shared.layout.bytes,true});
    // Existing immutable batch planner chooses stable bank IDs and records
    // the last consumer, including cache hits, to gate later slot overwrites.
    const auto forced=mem::plan_resident_batch(requests,2,false);
    const auto retained=mem::plan_resident_batch(requests,2,true);
    fabric.with_allocations(bindings,[&](const std::vector<mem::fabric::native_span>& spans){
        mem::native_cuda_context::scope scope(*ctx);
        std::vector<const void*> hosts;
        for(unsigned i=0;i<all.size();++i){
            const auto& sp=spans[i];auto* a=dynamic_cast<mem::native_cuda_ram*>(sp.data);
            if(!a||a->context()!=ctx.get())throw std::invalid_argument("RCT pipeline pinned provider");
            const void* p=a->mapped_write(sp.offset,sp.length);
            if(fingerprint(p,mem::host_size(sp.length))!=all[i].layout.fingerprint)
                throw std::runtime_error("RCT pipeline integrity mismatch");
            hosts.push_back(p);
        }
        std::array<CUdeviceptr,3> slots{};
        for(unsigned i=0;i<3;++i){
            const auto& sp=spans[all.size()+i];auto* a=dynamic_cast<mem::native_cuda_buffer*>(sp.data);
            if(!a||a->context()!=ctx.get())throw std::invalid_argument("RCT pipeline native provider");
            slots[i]=a->native_range(sp.offset,sp.length);
        }
        StreamOwner copy,compute;
        std::vector<std::unique_ptr<Device<float>>> activation;
        for(unsigned dim:{shape.cols,shape.rows,tail.rows}){
            auto p=std::make_unique<Device<float>>();p->alloc(dim);activation.push_back(std::move(p));
        }
        Device<float> lut,rlut,results;lut.alloc(nl);rlut.alloc(nr);results.alloc(trace.size()*tail.rows);
        std::vector<std::unique_ptr<GraphOwner>> graphs;
        const std::vector<Stage> stages{{0,true},{1,false}};
        auto tail_weights=borrow(shared.layout,slots[2],shared.layout.bytes);
        auto upload=[&](unsigned e,unsigned bank,cudaStream_t stream){
            ck(cudaMemcpyAsync(reinterpret_cast<void*>(slots[bank]),hosts[e],all[e].layout.bytes,cudaMemcpyHostToDevice,stream));
        };
        bool capturing=false;
        try{
            upload(unsigned(experts.size()),2,compute.p);
            result.shared_upload_bytes=shared.layout.bytes;
            ck(cudaMemcpyAsync(activation[0]->p,input.data(),input.size()*sizeof(float),cudaMemcpyHostToDevice,compute.p));
            // Warm and capture each expert/bank pair exactly once. Each graph
            // retains stable addresses, but each expert has its own layout.
            // Warmup copies are excluded from the four controlled traces.
            for(unsigned e=0;e<experts.size();++e)for(unsigned bank=0;bank<2;++bank){
                upload(e,bank,compute.p);
                std::vector<BorrowedWeights> w{borrow(all[e].layout,slots[bank],all[e].layout.bytes),tail_weights};
                auto g=std::make_unique<GraphOwner>();
                borrowed_submit(w,stages,activation,lut,rlut,compute.p);
                ck(cudaGetLastError());ck(cudaStreamSynchronize(compute.p));
                ck(cudaStreamBeginCapture(compute.p,cudaStreamCaptureModeThreadLocal));capturing=true;
                borrowed_submit(w,stages,activation,lut,rlut,compute.p);ck(cudaGetLastError());
                auto status=cudaStreamEndCapture(compute.p,&g->graph);capturing=false;ck(status);
                ck(cudaGraphInstantiate(&g->exec,g->graph,0));
                ck(cudaGraphLaunch(g->exec,compute.p));ck(cudaStreamSynchronize(compute.p));
                graphs.push_back(std::move(g));
            }
            result.graph_instances=unsigned(graphs.size());
            for(unsigned rounds:{1u,8u})for(bool retain:{false,true})for(bool overlap:{false,true}){
                ExpertPipelineTrial trial;trial.retain=retain;trial.overlap=overlap;trial.rounds=rounds;
                const auto& plan=retain?retained:forced;
                std::vector<std::unique_ptr<StepEvents>> events;
                for(std::size_t i=0;i<trace.size();++i)events.push_back(std::make_unique<StepEvents>());
                Event origin,finished;
                std::array<std::size_t,2> previous{mem::resident_batch_none,mem::resident_batch_none};
                std::array<unsigned,2> identity{UINT32_MAX,UINT32_MAX};
                const auto begin=Clock::now();
                ck(cudaEventRecord(origin.e,copy.p));ck(cudaStreamWaitEvent(compute.p,origin.e,0));
                for(std::size_t i=0;i<trace.size();++i){
                    const auto s=plan[i];auto& ev=*events[i];unsigned e=trace[i],bank=unsigned(s.slot);
                    if(bank>=2||s.previous_consumer!=previous[bank])throw std::runtime_error("RCT pipeline invalid slot dependency");
                    if(s.copy){
                        // The serial control waits for all previous compute.
                        // The overlap route waits only for this bank's actual
                        // last consumer; the other bank may keep computing.
                        const auto wait=overlap?s.previous_consumer:(i?i-1:mem::resident_batch_none);
                        if(wait!=mem::resident_batch_none)
                            ck(cudaStreamWaitEvent(copy.p,events[wait]->compute_end.e,0));
                        ck(cudaEventRecord(ev.copy_begin.e,copy.p));
                        upload(e,bank,copy.p);
                        ck(cudaEventRecord(ev.copy_end.e,copy.p));
                        ck(cudaStreamWaitEvent(compute.p,ev.copy_end.e,0));
                        trial.copied_bytes+=all[e].layout.bytes;++trial.copies;identity[bank]=e;
                    }else{
                        if(identity[bank]!=e)throw std::runtime_error("RCT pipeline false hit");
                        ++trial.hits;
                    }
                    ck(cudaEventRecord(ev.compute_begin.e,compute.p));
                    for(unsigned r=0;r<rounds;++r){ck(cudaGraphLaunch(graphs[e*2+bank]->exec,compute.p));++trial.replays;}
                    // Keep one output per request without D2H or host barriers
                    // between experts. The final readback is outside timing.
                    ck(cudaMemcpyAsync(results.p+i*tail.rows,activation.back()->p,tail.rows*sizeof(float),cudaMemcpyDeviceToDevice,compute.p));
                    ck(cudaEventRecord(ev.compute_end.e,compute.p));
                    previous[bank]=i;
                }
                ck(cudaEventRecord(finished.e,compute.p));
                ck(cudaStreamSynchronize(copy.p));ck(cudaStreamSynchronize(compute.p));
                trial.wall_ms=host_ms(begin);trial.device_wall_ms=elapsed(origin,finished);
                auto stamp=[&](Event& e){return double(elapsed(origin,e));};
                std::vector<Interval> ci,gi;
                for(std::size_t i=0;i<trace.size();++i){
                    auto& ev=*events[i];
                    if(plan[i].copy){
                        ci.push_back({stamp(ev.copy_begin),stamp(ev.copy_end)});
                        trial.copy_ms+=std::max(0.0,ci.back().end-ci.back().start);
                    }
                    gi.push_back({stamp(ev.compute_begin),stamp(ev.compute_end)});
                    trial.compute_ms+=std::max(0.0,gi.back().end-gi.back().start);
                }
                trial.overlap_ms=intersect(ci,gi);
                trial.output.resize(trace.size()*tail.rows);
                ck(cudaMemcpy(trial.output.data(),results.p,trial.output.size()*sizeof(float),cudaMemcpyDeviceToHost));
                for(float v:trial.output)if(!std::isfinite(v))throw std::runtime_error("RCT pipeline nonfinite output");
                result.trials.push_back(std::move(trial));
            }
        }catch(...){
            if(capturing){cudaGraph_t abandoned=nullptr;(void)cudaStreamEndCapture(compute.p,&abandoned);if(abandoned)cudaGraphDestroy(abandoned);}
            if(cudaStreamSynchronize(copy.p)!=cudaSuccess||cudaStreamSynchronize(compute.p)!=cudaSuccess)std::abort();
            throw;
        }
        // Captured instances are retired and destroyed while all Fabric slots
        // and activation/LUT buffers are still live.
    });
    return result;
}
}

namespace roots::rct::assembly {
namespace {
__global__ void ffn_accumulate(float* dst,const float* src,unsigned n){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)dst[i]+=src[i];
}
__global__ void ffn_glu(float* gate,const float* up,unsigned n,Gate kind){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    float v=gate[i],g=0;
    switch(kind){
        case Gate::silu:g=v/(1+expf(-v));break;
        case Gate::gelu:g=.5f*v*(1+tanhf(.7978845608028654f*v*(1+.044715f*v*v)));break;
        case Gate::gelu_erf:g=.5f*v*(1+erff(v*.7071067811865475f));break;
        case Gate::relu:g=fmaxf(0,v);break;
    }
    gate[i]=g*up[i];
}
}
struct ResidentFfn::Impl{
    unsigned hidden,inner;Gate kind;int device;GraphMetrics m;
    StreamOwner stream;
    struct Entry{Projection role;unsigned row,col;std::unique_ptr<ResidentWeights> w;};
    std::vector<Entry> tiles;
    Device<float> input,gate,up,output,tmp,lut,rlut;
    GraphOwner graph;
    std::array<std::unique_ptr<GraphOwner>,3> projection_graphs;
    ResidentFfn::ProjectionMetrics pm;
    Impl(const FfnProgram& p,std::size_t budget,int dev):hidden(p.hidden),inner(p.inner),kind(p.activation),device(dev){
        auto start=Clock::now();
        auto weights=validate_ffn(p,budget);unsigned nl=0,nr=0,mr=0;
        for(const auto& t:p.tiles){auto s=t.object.shape;nl=std::max(nl,s.groups()*s.entries());if(s.corrections)nr=std::max(nr,s.groups()*16);mr=std::max(mr,s.rows);}
        auto scratch=sizeof(float)*(std::size_t(2)*hidden+std::size_t(2)*inner+mr+nl+nr);
        if(scratch>budget-weights)throw std::length_error("RFF1 GPU budget");
        std::size_t free=0,total=0;ck(cudaMemGetInfo(&free,&total));
        if(weights>free||scratch>free-weights)throw std::length_error("RFF1 VRAM capacity");
        for(const auto& t:p.tiles)tiles.push_back({t.role,t.row,t.col,std::make_unique<ResidentWeights>(t.object)});
        input.alloc(hidden);output.alloc(hidden);gate.alloc(inner);up.alloc(inner);tmp.alloc(mr);lut.alloc(nl);rlut.alloc(nr);
        m.weight_resident_bytes=m.weight_upload_bytes=weights;m.scratch_bytes=scratch;m.bind_ms=host_ms(start);
        start=Clock::now();bool capturing=false;
        try{
            ck(cudaMemsetAsync(input.p,0,hidden*sizeof(float),stream.p));
            submit();ck(cudaGetLastError());ck(cudaStreamSynchronize(stream.p));
            ck(cudaStreamBeginCapture(stream.p,cudaStreamCaptureModeThreadLocal));capturing=true;
            submit();ck(cudaGetLastError());
            auto status=cudaStreamEndCapture(stream.p,&graph.graph);capturing=false;ck(status);
            ck(cudaGraphInstantiate(&graph.exec,graph.graph,0));m.capture_ms=host_ms(start);
        }catch(...){
            if(capturing){cudaGraph_t abandoned=nullptr;(void)cudaStreamEndCapture(stream.p,&abandoned);if(abandoned)cudaGraphDestroy(abandoned);}
            if(cudaStreamSynchronize(stream.p)!=cudaSuccess)std::abort();throw;
        }
    }
    void projection(Projection role,const float* x,float* y,unsigned n){
        ck(cudaMemsetAsync(y,0,n*sizeof(float),stream.p));
        for(const auto& t:tiles)if(t.role==role){
            const auto& o=*t.w;auto s=o.s;const auto* v=x+t.col;
            float_lut<<<(s.groups()*s.entries()+255)/256,256,0,stream.p>>>(o.d.p,v,lut.p,s.groups(),s.entries());
            if(s.corrections)float_lut<<<(s.groups()*16+255)/256,256,0,stream.p>>>(o.rd.p,v,rlut.p,s.groups(),16);
            if(s.bits==4){
                if(s.corrections==64)project_launch<4,true>(o,lut.p,rlut.p,tmp.p,false,stream.p);
                else project_launch<4,false>(o,lut.p,rlut.p,tmp.p,false,stream.p);
            }else{
                if(s.corrections==64)project_launch<5,true>(o,lut.p,rlut.p,tmp.p,false,stream.p);
                else project_launch<5,false>(o,lut.p,rlut.p,tmp.p,false,stream.p);
            }
            ffn_accumulate<<<(s.rows+255)/256,256,0,stream.p>>>(y+t.row,tmp.p,s.rows);
        }
    }
    void submit(){
        projection(Projection::gate,input.p,gate.p,inner);projection(Projection::up,input.p,up.p,inner);
        ffn_glu<<<(inner+255)/256,256,0,stream.p>>>(gate.p,up.p,inner,kind);
        projection(Projection::down,gate.p,output.p,hidden);
    }
    ~Impl(){(void)cudaSetDevice(device);if(cudaStreamSynchronize(stream.p)!=cudaSuccess)std::abort();}
};
ResidentFfn::ResidentFfn(const FfnProgram& p,std::size_t budget){
    const int dev=choose_5080();ck(cudaSetDevice(dev));p_=std::make_unique<Impl>(p,budget,dev);
}
ResidentFfn::~ResidentFfn()=default;
GraphRun ResidentFfn::run(const std::vector<float>& input,unsigned repeat,bool replay){
    auto& g=*p_;ffn_require(input.size()==g.hidden&&repeat&&repeat<=10000,"RFF1 GPU request");
    for(float x:input)ffn_require(std::isfinite(x),"RFF1 GPU input");
    ck(cudaSetDevice(g.device));GraphRun result;result.output.resize(g.hidden);Event begin,end;
    try{
        ck(cudaMemcpyAsync(g.input.p,input.data(),input.size()*sizeof(float),cudaMemcpyHostToDevice,g.stream.p));
        g.m.activation_upload_bytes+=input.size()*sizeof(float);
        ck(cudaEventRecord(begin.e,g.stream.p));
        for(unsigned i=0;i<repeat;++i){
            if(replay){ck(cudaGraphLaunch(g.graph.exec,g.stream.p));++g.m.graph_launches;}
            else{g.submit();ck(cudaGetLastError());++g.m.ordinary_launches;}
            ++g.m.submissions;
        }
        ck(cudaEventRecord(end.e,g.stream.p));result.mean_device_ms=elapsed(begin,end)/repeat;
        ck(cudaMemcpyAsync(result.output.data(),g.output.p,result.output.size()*sizeof(float),cudaMemcpyDeviceToHost,g.stream.p));
        ck(cudaStreamSynchronize(g.stream.p));g.m.output_download_bytes+=result.output.size()*sizeof(float);
    }catch(...){if(cudaStreamSynchronize(g.stream.p)!=cudaSuccess)std::abort();throw;}
    for(float v:result.output)ffn_require(std::isfinite(v),"RFF1 GPU output");return result;
}
GraphMetrics ResidentFfn::metrics()const{return p_->m;}
}

namespace roots::rct::assembly {
void ResidentFfn::prepare_device_projections(){
    auto& g=*p_;ck(cudaSetDevice(g.device));
    if(g.projection_graphs[0]&&g.projection_graphs[1]&&g.projection_graphs[2])return;
    std::array<std::unique_ptr<GraphOwner>,3> built;
    bool capturing=false;
    try{
        for(auto role:{Projection::gate,Projection::up,Projection::down}){
            auto index=unsigned(role);auto graph=std::make_unique<GraphOwner>();
            const bool down=role==Projection::down;
            const auto* x=down?g.gate.p:g.input.p;
            auto* y=down?g.output.p:(role==Projection::gate?g.gate.p:g.up.p);
            unsigned n=down?g.hidden:g.inner;
            // Full graph warmup has already initialized kernels.
            ck(cudaStreamBeginCapture(g.stream.p,cudaStreamCaptureModeThreadLocal));capturing=true;
            g.projection(role,x,y,n);ck(cudaGetLastError());
            auto status=cudaStreamEndCapture(g.stream.p,&graph->graph);capturing=false;ck(status);
            ck(cudaGraphInstantiate(&graph->exec,graph->graph,0));
            built[index]=std::move(graph);
        }
        g.projection_graphs=std::move(built);
    }catch(...){
        if(capturing){cudaGraph_t abandoned=nullptr;(void)cudaStreamEndCapture(g.stream.p,&abandoned);if(abandoned)cudaGraphDestroy(abandoned);}
        if(cudaStreamSynchronize(g.stream.p)!=cudaSuccess)std::abort();throw;
    }
}
void ResidentFfn::project_device(Projection role,const float* input,float* output,unsigned tokens){
    auto& g=*p_;auto index=unsigned(role);
    ffn_require(index<3&&tokens>=1&&tokens<=128&&input&&output&&g.projection_graphs[index],"RFF1 live projection request");
    ck(cudaSetDevice(g.device));
    auto verify=[&](const void* ptr){
        cudaPointerAttributes a{};ck(cudaPointerGetAttributes(&a,ptr));
        ffn_require(a.type==cudaMemoryTypeDevice&&a.device==g.device,"RFF1 live device ownership");
    };
    verify(input);verify(output);
    const bool down=role==Projection::down;
    unsigned nx=down?g.inner:g.hidden,ny=down?g.hidden:g.inner;
    auto* x=down?g.gate.p:g.input.p;
    auto* y=down?g.output.p:(role==Projection::gate?g.gate.p:g.up.p);
    auto start=Clock::now();
    try{
        // Borrow GGML's device tensors only for this synchronous call. Stable
        // graph addresses are private; D2D copies avoid host payload staging.
        for(unsigned i=0;i<tokens;++i){
            ck(cudaMemcpyAsync(x,input+std::size_t(i)*nx,nx*sizeof(float),cudaMemcpyDeviceToDevice,g.stream.p));
            ck(cudaGraphLaunch(g.projection_graphs[index]->exec,g.stream.p));
            ck(cudaMemcpyAsync(output+std::size_t(i)*ny,y,ny*sizeof(float),cudaMemcpyDeviceToDevice,g.stream.p));
        }
        ck(cudaStreamSynchronize(g.stream.p));
    }catch(...){if(cudaStreamSynchronize(g.stream.p)!=cudaSuccess)std::abort();throw;}
    ++g.pm.calls;g.pm.token_projections+=tokens;g.pm.device_copy_bytes+=std::uint64_t(tokens)*(nx+ny)*sizeof(float);g.pm.wall_ms+=host_ms(start);
}
ResidentFfn::ProjectionMetrics ResidentFfn::projection_metrics()const{return p_->pm;}
}

namespace roots::rct::assembly {
namespace {
struct GatherTile{
    PageView codes,extra,scales;
    const I8* dict;const I8* residual;
    unsigned cols,tiles,bits,corrections,extra_bytes;
    bool wide;
};
__global__ void rwm_lookup(const GatherTile* tiles,const int32_t* ids,float* out,unsigned rows,unsigned cols,unsigned col_tiles,unsigned count){
    unsigned index=blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=cols*count)return;
    unsigned col=index%cols,token=index/cols;
    int id=ids[token];
    if(id<0||unsigned(id)>=rows){out[index]=nanf("");return;}
    auto t=tiles[(unsigned(id)/2048)*col_tiles+col/4096];
    unsigned c=col%4096,r=unsigned(id)%2048,b=r*t.tiles+c/256,g=(c%256)/4,z=c%4;
    int v=t.dict[4*t.codes.bits(b*(8*t.bits),g,t.bits)+z];
    for(unsigned j=0;j<t.corrections;++j){
        unsigned q=t.extra.bits(b*t.extra_bytes,j,t.corrections==64?4:10);
        if(g==(t.corrections==64?j:q>>4))v+=t.residual[4*(q&15)+z];
    }
    unsigned q=scale_at(t.scales,b,t.wide);
    out[index]=ldexpf(float(v)*float(64+(q&127)),int(q>>7)-262);
}
// A whole-matrix execution plan: all tile dictionaries share one LUT
// launch, and every output row is reduced across its column tiles in one
// kernel. The original RCP streams remain unchanged and addressable.
struct MatrixFastTile{
    PageView codes,extra,scales;
    const I8* dict;const I8* residual;
    unsigned col,groups,blocks,corrections,extra_bytes,lut_offset,bits;
    bool wide,prepare;
};
template<unsigned B>
__device__ __forceinline__ unsigned rwm_aligned_bits(PageView p,unsigned start,unsigned g){
    // Base blocks are 40 bytes; dense residual blocks are 32 bytes.
    // Both start at aligned 32-bit words. Read one word, two only if
    // the code straddles the boundary; no expanded index plane.
    unsigned bit=g*B,shift=bit%32,idx=start+bit/32;
    word v=p.get(idx)>>shift;
    if(shift+B>32)v|=p.get(idx+1)<<(32-shift);
    return v&((1u<<B)-1);
}
// Sparse residual blocks are byte-aligned but not necessarily word-aligned.
// Extract a 10-bit selector with at most two page lookups, rather than
// separately decompressing two or three bytes from the same page word.
__device__ __forceinline__ unsigned rwm_sparse_selector(PageView p,unsigned at,unsigned j){
    const unsigned bit=at*8+j*10,shift=bit%32,idx=bit/32;
    word v=p.get(idx)>>shift;
    if(shift>22)v|=p.get(idx+1)<<(32-shift);
    return v&1023u;
}
__device__ __forceinline__ unsigned rwm_base_selector(const MatrixFastTile& t,unsigned b,unsigned lane){
    if(t.bits==5)return rwm_aligned_bits<5>(t.codes,b*10,lane);
    if(t.bits==6)return rwm_aligned_bits<6>(t.codes,b*12,lane);
    return rwm_aligned_bits<8>(t.codes,b*16,lane);
}
__global__ void rwm_fast_lut(const MatrixFastTile* plan,const float* x,float* table,unsigned cols,std::size_t table_stride){
    x+=std::size_t(blockIdx.z)*cols;table+=std::size_t(blockIdx.z)*table_stride;
    const auto t=plan[blockIdx.y];
    if(!t.prepare)return;
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned entries=1u<<t.bits,stride=entries+16;
    if(i>=t.groups*stride)return;
    unsigned g=i/stride,j=i%stride;
    const I8* d=j<entries?t.dict+j*4:t.residual+(j-entries)*4;
    float v=0;
    for(unsigned z=0;z<4;++z)v=fmaf(float(d[z]),x[t.col+g*4+z],v);
    table[t.lut_offset+i]=v;
}
__device__ __forceinline__ void rwm_row(const MatrixFastTile* plan,const float* table,
                             float* out,unsigned rows,unsigned column_tiles,float* partial){
    unsigned row=blockIdx.x,lane=threadIdx.x%32,warp=threadIdx.x/32;
    if(row>=rows)return;
    unsigned first=(row/2048)*column_tiles,local=row%2048;
    float total=0;
    for(unsigned c=0;c<column_tiles;++c){
        auto t=plan[first+c];const float* lut=table+t.lut_offset;const unsigned entries=1u<<t.bits,stride=entries+16;
        float sum=0;
        for(unsigned b0=warp;b0<t.blocks;b0+=4){
            unsigned b=local*t.blocks+b0,g=b0*64+lane;
            unsigned a=rwm_base_selector(t,b,lane);
            unsigned h=rwm_base_selector(t,b,lane+32);
            float v=lut[g*stride+a]+lut[(g+32)*stride+h];
            if(t.corrections==64){
                unsigned u=rwm_aligned_bits<4>(t.extra,b*8,lane);
                unsigned w=rwm_aligned_bits<4>(t.extra,b*8,lane+32);
                v+=lut[g*stride+entries+u]+lut[(g+32)*stride+entries+w];
            }else{
                for(unsigned j=lane;j<t.corrections;j+=32){
                    unsigned id=rwm_sparse_selector(t.extra,b*t.extra_bytes,j);
                    v+=lut[(b0*64+(id>>4))*stride+entries+(id&15)];
                }
            }
            for(unsigned step=16;step;step>>=1)v+=__shfl_down_sync(0xffffffff,v,step);
            if(!lane){auto s=scale_at(t.scales,b,t.wide);sum+=ldexpf(v*float(64+(s&127)),int(s>>7)-262);}
        }
        if(!lane)partial[warp]=sum;
        __syncthreads();
        if(!threadIdx.x)total+=(partial[0]+partial[1])+(partial[2]+partial[3]);
        // No reuse of shared partials after the final column tile.
        if(c+1<column_tiles)__syncthreads();
    }
    if(!threadIdx.x)out[row]=total;
}
__global__ void rwm_fast_rows(const MatrixFastTile* plan,const float* table,
                             float* out,unsigned rows,unsigned column_tiles,std::size_t table_stride){
    __shared__ float partial[4];
    rwm_row(plan,table+std::size_t(blockIdx.y)*table_stride,
        out+std::size_t(blockIdx.y)*rows,rows,column_tiles,partial);
}
struct GroupOutput {
    const MatrixFastTile* plan;
    float* output;
    unsigned rows,columns;
};
struct GroupOutputs {GroupOutput items[3];};
__global__ void rwm_group_rows(GroupOutputs group,const float* table,std::size_t stride){
    const auto t=group.items[blockIdx.z];
    __shared__ float partial[4];
    rwm_row(t.plan,table+std::size_t(blockIdx.y)*stride,
        t.output+std::size_t(blockIdx.y)*t.rows,t.rows,t.columns,partial);
}
__global__ void rwm_single_lut(const MatrixFastTile* plan,const float* x,float* table,const std::uint32_t* memo_hit){
    if(memo_hit&&*memo_hit)return;
    const auto t=plan[blockIdx.y];
    if(!t.prepare)return;
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned entries=1u<<t.bits,stride=entries+16;
    if(i>=t.groups*stride)return;
    unsigned g=i/stride,j=i%stride;
    const I8* d=j<entries?t.dict+j*4:t.residual+(j-entries)*4;
    float v=0;
    for(unsigned z=0;z<4;++z)v=fmaf(float(d[z]),x[t.col+g*4+z],v);
    table[t.lut_offset+i]=v;
}
// Wide codebooks can be cheaper to evaluate on demand than to materialize
// and gather every possible activation-dependent entry. Retain the same
// four FMAs, residual addition and four-warp reduction order as the LUT path.
__device__ __forceinline__ float rwm_code_dot(const I8* d,const float* x){
    float v=0;
#pragma unroll
    for(unsigned z=0;z<4;++z)v=fmaf(float(d[z]),x[z],v);
    return v;
}
// A half-warp owns one activation group. Reuse its four activation
// registers across every dictionary entry, eliminating the per-entry
// division and repeated activation loads of the original wide LUT kernel.
__global__ void rwm_wide_lut(const MatrixFastTile* plan,const float* x,float* table,
                             unsigned cols,std::size_t table_stride,const std::uint32_t* memo_hit){
    if(memo_hit&&*memo_hit)return;
    x+=std::size_t(blockIdx.z)*cols;table+=std::size_t(blockIdx.z)*table_stride;
    const auto t=plan[blockIdx.y];
    const unsigned g=blockIdx.x*16+threadIdx.x/16,lane=threadIdx.x%16;
    if(g>=t.groups||!t.prepare)return;
    const unsigned entries=1u<<t.bits,stride=entries+16;
    const float* a=x+t.col+g*4;
    const float a0=a[0],a1=a[1],a2=a[2],a3=a[3];
    for(unsigned j=lane;j<stride;j+=16){
        const I8* d=j<entries?t.dict+j*4:t.residual+(j-entries)*4;
        float v=fmaf(float(d[0]),a0,0.f);
        v=fmaf(float(d[1]),a1,v);
        v=fmaf(float(d[2]),a2,v);
        v=fmaf(float(d[3]),a3,v);
        table[t.lut_offset+g*stride+j]=v;
    }
}
__global__ void rwm_direct_code_rows(const MatrixFastTile* plan,const float* input,
                                    float* out,unsigned rows,unsigned column_tiles,const std::uint32_t* memo_hit){
    if(memo_hit&&*memo_hit)return;
    const unsigned row=blockIdx.x,lane=threadIdx.x%32,warp=threadIdx.x/32;
    if(row>=rows)return;
    const unsigned first=(row/2048)*column_tiles,local=row%2048;
    __shared__ float partial[4];
    float total=0;
    for(unsigned c=0;c<column_tiles;++c){
        const auto t=plan[first+c];const auto* x=input+t.col;
        float sum=0;
        for(unsigned b0=warp;b0<t.blocks;b0+=4){
            const unsigned b=local*t.blocks+b0,g=b0*64+lane;
            const unsigned a=rwm_base_selector(t,b,lane),h=rwm_base_selector(t,b,lane+32);
            float v=rwm_code_dot(t.dict+4*a,x+4*g)+rwm_code_dot(t.dict+4*h,x+4*(g+32));
            if(t.corrections==64){
                const unsigned u=rwm_aligned_bits<4>(t.extra,b*8,lane);
                const unsigned w=rwm_aligned_bits<4>(t.extra,b*8,lane+32);
                v+=rwm_code_dot(t.residual+4*u,x+4*g)+rwm_code_dot(t.residual+4*w,x+4*(g+32));
            }else{
                for(unsigned j=lane;j<t.corrections;j+=32){
                    const unsigned id=rwm_sparse_selector(t.extra,b*t.extra_bytes,j);
                    v+=rwm_code_dot(t.residual+4*(id&15),x+4*(b0*64+(id>>4)));
                }
            }
            for(unsigned step=16;step;step>>=1)v+=__shfl_down_sync(0xffffffff,v,step);
            if(!lane){const auto scale=scale_at(t.scales,b,t.wide);
                sum+=ldexpf(v*float(64+(scale&127)),int(scale>>7)-262);}
        }
        if(!lane)partial[warp]=sum;
        __syncthreads();
        if(!threadIdx.x)total+=(partial[0]+partial[1])+(partial[2]+partial[3]);
        if(c+1<column_tiles)__syncthreads();
    }
    if(!threadIdx.x)out[row]=total;
}
__global__ void rwm_single_rows(const MatrixFastTile* plan,const float* table,
                             float* out,unsigned rows,unsigned column_tiles,const std::uint32_t* memo_hit){
    if(memo_hit&&*memo_hit)return;
    __shared__ float partial[4];
    rwm_row(plan,table,out,rows,column_tiles,partial);
}
// Alternative decode geometry: four independent rows per CTA, one warp
// per row. Preserve the four original warp accumulators and reduction
// order, eliminating the CTA-wide barriers and shared partial stores.
__device__ __forceinline__ void rwm_warp_row(const MatrixFastTile* plan,const float* table,
                             float* out,unsigned rows,unsigned column_tiles){
    const unsigned lane=threadIdx.x%32,row=blockIdx.x*4+threadIdx.x/32;
    if(row>=rows)return;
    const unsigned first=(row/2048)*column_tiles,local=row%2048;
    float total=0;
    for(unsigned c=0;c<column_tiles;++c){
        const auto t=plan[first+c];const float* lut=table+t.lut_offset;const unsigned entries=1u<<t.bits,stride=entries+16;
        float partial[4]={0,0,0,0};
        for(unsigned b0=0;b0<t.blocks;b0+=4){
#pragma unroll
            for(unsigned w=0;w<4;++w){
                if(b0+w>=t.blocks)continue;
                const unsigned block=b0+w,b=local*t.blocks+block,g=block*64+lane;
                const unsigned a=rwm_base_selector(t,b,lane);
                const unsigned h=rwm_base_selector(t,b,lane+32);
                float v=lut[g*stride+a]+lut[(g+32)*stride+h];
                if(t.corrections==64){
                    const unsigned u=rwm_aligned_bits<4>(t.extra,b*8,lane);
                    const unsigned z=rwm_aligned_bits<4>(t.extra,b*8,lane+32);
                    v+=lut[g*stride+entries+u]+lut[(g+32)*stride+entries+z];
                }else{
                    for(unsigned j=lane;j<t.corrections;j+=32){
                        const unsigned id=rwm_sparse_selector(t.extra,b*t.extra_bytes,j);
                        v+=lut[(block*64+(id>>4))*stride+entries+(id&15)];
                    }
                }
                for(unsigned step=16;step;step>>=1)v+=__shfl_down_sync(0xffffffff,v,step);
                if(!lane){const auto s=scale_at(t.scales,b,t.wide);
                    partial[w]+=ldexpf(v*float(64+(s&127)),int(s>>7)-262);}
            }
        }
        if(!lane)total+=(partial[0]+partial[1])+(partial[2]+partial[3]);
    }
    if(!lane)out[row]=total;
}
__global__ void rwm_warp_rows(const MatrixFastTile* plan,const float* table,
                             float* out,unsigned rows,unsigned column_tiles,const std::uint32_t* memo_hit){
    if(memo_hit&&*memo_hit)return;
    rwm_warp_row(plan,table,out,rows,column_tiles);
}
// Reuse the same exact per-warp reduction for the compressed group.
// No dense GGUF reconstruction, no extra activation buffers.
__global__ void rwm_group_warp_rows(GroupOutputs group,const float* table,std::size_t stride){
    const auto t=group.items[blockIdx.z];
    rwm_warp_row(t.plan,table+std::size_t(blockIdx.y)*stride,
        t.output+std::size_t(blockIdx.y)*t.rows,t.rows,t.columns);
}
enum class MatrixMode{legacy,fused_graph,fused_direct};
static MatrixMode rwm_mode(){
    const char* s=std::getenv("ROOTS_RCT_MATRIX_MODE");
    if(!s||std::string_view(s)=="legacy")return MatrixMode::legacy;
    if(std::string_view(s)=="fused-graph")return MatrixMode::fused_graph;
    if(std::string_view(s)=="fused-direct")return MatrixMode::fused_direct;
    throw std::invalid_argument("unknown ROOTS_RCT_MATRIX_MODE");
}
}
// One arena belongs to a single Whole. Its capacity is grown only
// during construction (before runtime submission), then frozen. Matrix
// objects keep strong references, never cache a reallocatable raw pointer.
// Share both single-token and batch LUT capacity; each submission owns
// a stream-ordered lease. No matrix-private LUT when the arena is active.
struct BatchWorkspace {
    float* data=nullptr;
    std::size_t words=0;
    int device=-1;
    bool sealed=false,recorded=false;
    cudaEvent_t retired=nullptr;
    cudaStream_t last_stream=nullptr;
    std::mutex mutex;
    BatchWorkspace()=default;
    BatchWorkspace(const BatchWorkspace&)=delete;
    BatchWorkspace& operator=(const BatchWorkspace&)=delete;
    std::size_t growth(std::size_t requested)const{
        ffn_require(!sealed&&requested&&requested<=32ull*1024*1024/sizeof(float),"RWM1 shared batch capacity");
        return requested>words?(requested-words)*sizeof(float):0;
    }
    void ensure(std::size_t requested,int dev){
        (void)growth(requested);
        ffn_require(device==-1||device==dev,"RWM1 shared batch device");
        device=dev;ck(cudaSetDevice(device));
        if(!retired)ck(cudaEventCreateWithFlags(&retired,cudaEventDisableTiming));
        if(requested<=words)return;
        ffn_require(!recorded,"RWM1 shared arena resize after submit");
        // Construction warmup is synchronously retired before the next
        // matrix can grow this arena.
        if(data){ck(cudaFree(data));data=nullptr;words=0;}
        ck(cudaMalloc(reinterpret_cast<void**>(&data),requested*sizeof(float)));words=requested;
    }
    float* acquire(cudaStream_t s,std::size_t required,int dev){
        ffn_require(sealed&&device==dev&&data&&required<=words&&s,"RWM1 shared batch lease");
        cudaStreamCaptureStatus status;
        ck(cudaStreamIsCapturing(s,&status));
        ffn_require(status==cudaStreamCaptureStatusNone,"RWM1 shared batch cannot enter independent graph capture");
        if(recorded&&last_stream!=s)ck(cudaStreamWaitEvent(s,retired,0));
        return data;
    }
    void release(cudaStream_t s){
        ck(cudaEventRecord(retired,s));last_stream=s;recorded=true;
    }
    ~BatchWorkspace(){
        if(device>=0)(void)cudaSetDevice(device);
        if(recorded&&(cudaEventSynchronize(retired)!=cudaSuccess))std::abort();
        if(retired)(void)cudaEventDestroy(retired);
        if(data)(void)cudaFree(data);
    }
};
// One bounded transfer ring per construction owner, not per matrix.
struct PackedBuildUpload {
    StreamOwner stream;
    roots::memory::packed_dma_upload dma{stream.p};
};
static thread_local std::shared_ptr<PackedBuildUpload> construction_upload;
static thread_local bool construction_upload_enabled=false;
static thread_local std::shared_ptr<BatchWorkspace> construction_batch_workspace;
BatchBuildScope::BatchBuildScope(std::shared_ptr<BatchWorkspace>& owner):previous_(construction_batch_workspace),previous_upload_(std::move(construction_upload)),previous_upload_enabled_(construction_upload_enabled){
    construction_upload_enabled=true;
    const char* enabled=std::getenv("ROOTS_RCT_SHARED_BATCH");
    if(enabled&&std::string_view(enabled)=="1")current_=std::make_shared<BatchWorkspace>();
    owner=current_;construction_batch_workspace=current_;
}
BatchBuildScope::~BatchBuildScope(){
    if(current_)current_->sealed=true;
    construction_upload=std::move(previous_upload_);
    construction_upload_enabled=previous_upload_enabled_;
    construction_batch_workspace=std::move(previous_);
}
std::size_t batch_workspace_bytes(const std::shared_ptr<BatchWorkspace>& owner)noexcept{
    return owner?owner->words*sizeof(float):0;
}

struct ResidentMatrix::Impl{
    unsigned rows,cols,ops;int device;Metrics m;
    MatrixMode mode=MatrixMode::legacy;
    unsigned column_tiles=0,max_lut_values=0,batch_tokens=1;
    bool warp_rows=[](){const auto* v=std::getenv("ROOTS_RCT_WARP_ROWS");return v&&std::string_view(v)=="1";}();
    bool wide_direct=false,wide_lut=false,wide_auto=false;
    unsigned max_activation_groups=0;
    std::size_t table_stride=0;
    StreamOwner stream;
    // Destroy the non-owning tile views before releasing their single slab.
    Device<U8> weight_slab;
    struct Entry{unsigned row,col;std::unique_ptr<ResidentWeights> w;};
    std::vector<Entry> tiles;
    Device<float> input,output,tmp,lut,rlut;
    Device<GatherTile> gather;
    Device<MatrixFastTile> fast_plan,fast_prepare;
    unsigned prepare_count=0;
    Device<float> fast_table;
    std::shared_ptr<BatchWorkspace> batch_workspace;
    GraphOwner graph;
    Impl(const MatrixProgram& p,std::size_t budget,int dev):rows(p.rows),cols(p.cols),ops(p.ops),device(dev),mode(rwm_mode()){
        m.weight_bytes=validate_matrix(p);
        unsigned nl=0,nr=0,mr=0;
        MatrixLutLayout lut_layout;
        if(mode!=MatrixMode::legacy&&(ops&1))lut_layout=compile_matrix_lut(p);
        const auto fast_entries=lut_layout.words;
        m.lut_tables=lut_layout.unique_tables;m.lut_shared_tables=lut_layout.offsets.size()-lut_layout.unique_tables;
        m.lut_saved_bytes=(lut_layout.unshared_words-lut_layout.words)*sizeof(float);
        column_tiles=(cols+4095)/4096;
        const auto* direct=std::getenv("ROOTS_RCT_WIDE_DIRECT");
        const auto* lut_policy=std::getenv("ROOTS_RCT_WIDE_LUT");
        const bool wide=mode==MatrixMode::fused_direct&&
            std::any_of(p.tiles.begin(),p.tiles.end(),[](const auto& t){return t.object.shape.bits>5;});
        wide_lut=wide&&(!lut_policy||std::string_view(lut_policy)!="0");
        wide_direct=wide&&direct&&std::string_view(direct)=="1";
        wide_auto=wide&&direct&&std::string_view(direct)=="auto"&&!std::getenv("ROOTS_RCT_ENCODER");
        for(auto& t:p.tiles){
            auto s=t.object.shape;nl=std::max(nl,s.groups()*s.entries());nr=std::max(nr,s.groups()*16);mr=std::max(mr,s.rows);
            max_lut_values=std::max(max_lut_values,s.groups()*(s.entries()+16));
            max_activation_groups=std::max(max_activation_groups,s.groups());
        }
        if(mode==MatrixMode::fused_direct){
            const char* value=std::getenv("ROOTS_RCT_BATCH_TOKENS");
            if(value){
                std::string text(value);std::size_t end=0;auto count=std::stoul(text,&end);
                ffn_require(end==text.size()&&count>=1&&count<=16,"RWM1 native batch extent");
                batch_tokens=unsigned(count);
            }
        }
        // Bound each additional token LUT to a 32 MiB per-matrix budget.
        // Fall back to fewer tokens rather than inflating large-model VRAM.
        table_stride=fast_entries;
        if(fast_entries)batch_tokens=unsigned(std::min<std::size_t>(batch_tokens,std::max<std::size_t>(1,(32ull*1024*1024)/(fast_entries*sizeof(float)))));
        if(mode==MatrixMode::fused_direct&&(ops&1))batch_workspace=construction_batch_workspace;
        if(ops&1){
            m.scratch_bytes=sizeof(float)*(std::size_t(rows)+cols);
            if(mode==MatrixMode::legacy)m.scratch_bytes+=sizeof(float)*std::size_t(mr+nl+nr);
            else{
                ffn_require(fast_entries<=UINT32_MAX&&p.tiles.size()<=65535,"RWM1 fused plan extent");
                // Charge each private table and only the arena's growth
                // to this matrix. The aggregate Whole budget sums exactly
                // the final arena capacity plus private allocation bytes.
                auto private_tokens=batch_workspace?0:batch_tokens;
                m.scratch_bytes+=fast_entries*private_tokens*sizeof(float)+(p.tiles.size()+lut_layout.unique_tables)*sizeof(MatrixFastTile);
                if(batch_workspace)m.scratch_bytes+=batch_workspace->growth(fast_entries*batch_tokens);
            }
        }
        if(ops&2)m.scratch_bytes+=p.tiles.size()*sizeof(GatherTile);
        std::size_t free=0,total=0;ck(cudaMemGetInfo(&free,&total));
        ffn_require(m.weight_bytes<=budget&&m.scratch_bytes<=budget-m.weight_bytes&&m.weight_bytes<=free&&m.scratch_bytes<=free-m.weight_bytes,"RWM1 device budget");
        if(std::getenv("ROOTS_RCT_ENCODER")){
            // Encoder candidate scoring is short-lived and already performs
            // its own staged transfers. Avoid allocating a DMA staging ring
            // for every temporary dictionary candidate.
            for(auto& t:p.tiles)tiles.push_back({t.row,t.col,std::make_unique<ResidentWeights>(t.object)});
        }else{
            const bool slab=mode==MatrixMode::fused_direct;
            PackedMatrixImage image;
            if(slab){
                image=compile_packed_matrix_image(p,m.weight_bytes);
                m.weight_bytes=image.bytes.size();
                ffn_require(m.weight_bytes<=budget&&m.scratch_bytes<=budget-m.weight_bytes&&m.weight_bytes<=free&&m.scratch_bytes<=free-m.weight_bytes,"RWM1 slab budget");
                weight_slab.alloc(image.bytes.size());
                for(std::size_t i=0;i<p.tiles.size();++i){
                    const auto& t=p.tiles[i];
                    tiles.push_back({t.row,t.col,std::make_unique<ResidentWeights>(t.object,weight_slab.p,image.bytes.size(),image.tiles[i])});
                }
            }else{
                for(auto& t:p.tiles)tiles.push_back({t.row,t.col,std::make_unique<ResidentWeights>(t.object,true)});
            }
            std::shared_ptr<PackedBuildUpload> upload;
            if(construction_upload_enabled){
                if(!construction_upload)construction_upload=std::make_shared<PackedBuildUpload>();
                upload=construction_upload;
            }else upload=std::make_shared<PackedBuildUpload>();
            auto& dma=upload->dma;
            const auto bytes=dma.bytes(),calls=dma.calls();
            try{
                if(slab)dma.append(weight_slab.p,image.bytes.data(),image.bytes.size());
                else for(std::size_t i=0;i<tiles.size();++i)tiles[i].w->upload(p.tiles[i].object,&dma);
                dma.finish();
            }catch(...){dma.finish();throw;}
            m.packed_dma_bytes=dma.bytes()-bytes;m.packed_dma_calls=dma.calls()-calls;
        }
        if(ops&2){
            std::vector<GatherTile> descriptors;
            for(auto& t:tiles){const auto& o=*t.w;auto s=o.s;
                descriptors.push_back({o.c.view(),o.e.view(),o.sc.view(),o.d.p,o.rd.p,s.cols,s.tiles(),s.bits,s.corrections,s.extra_bytes(),o.wide});}
            gather.alloc(descriptors.size());gather.upload(descriptors);
        }
        if(!(ops&1))return;
        const auto* runtime_audit=std::getenv("ROOTS_RCT_RUNTIME_AUDIT");
        const bool no_warmup=mode==MatrixMode::fused_direct&&runtime_audit&&std::string_view(runtime_audit)=="0";
        if(!no_warmup){input.alloc(cols);output.alloc(rows);}else m.scratch_bytes-=sizeof(float)*(std::size_t(rows)+cols);
        if(mode==MatrixMode::legacy){tmp.alloc(mr);lut.alloc(nl);rlut.alloc(nr);}
        else{
            std::vector<MatrixFastTile> descriptors;descriptors.reserve(tiles.size());
            for(std::size_t i=0;i<tiles.size();++i){
                const auto& t=tiles[i];const auto& o=*t.w;auto sh=o.s;
                descriptors.push_back({o.c.view(),o.e.view(),o.sc.view(),o.d.p,o.rd.p,t.col,sh.groups(),sh.tiles(),
                    sh.corrections,sh.extra_bytes(),lut_layout.offsets.at(i),sh.bits,o.wide,bool(lut_layout.prepare.at(i))});
            }
            fast_plan.alloc(descriptors.size());fast_plan.upload(descriptors);
            std::vector<MatrixFastTile> preparations;preparations.reserve(lut_layout.unique_tables);
            for(const auto& d:descriptors)if(d.prepare)preparations.push_back(d);
            prepare_count=unsigned(preparations.size());
            fast_prepare.alloc(prepare_count);fast_prepare.upload(preparations);
            if(batch_workspace)batch_workspace->ensure(fast_entries*batch_tokens,device);
            else fast_table.alloc(fast_entries*batch_tokens);
        }
        if(wide_auto)select_wide_route();
        if(no_warmup)return;
        bool capturing=false;
        try{
            ck(cudaMemsetAsync(input.p,0,cols*sizeof(float),stream.p));submit(stream.p);ck(cudaGetLastError());ck(cudaStreamSynchronize(stream.p));
            if(mode==MatrixMode::fused_direct)return;
            ck(cudaStreamBeginCapture(stream.p,cudaStreamCaptureModeThreadLocal));capturing=true;
            submit(stream.p);ck(cudaGetLastError());
            auto status=cudaStreamEndCapture(stream.p,&graph.graph);capturing=false;ck(status);
            ck(cudaGraphInstantiate(&graph.exec,graph.graph,0));
        }catch(...){
            if(capturing){cudaGraph_t abandoned=nullptr;(void)cudaStreamEndCapture(stream.p,&abandoned);if(abandoned)cudaGraphDestroy(abandoned);}
            if(cudaStreamSynchronize(stream.p)!=cudaSuccess)std::abort();throw;
        }
    }
    void select_wide_route(){
        // Explicit experimental tuning: no new persistent tensor data.
        // Compare exact outputs on a nonzero deterministic activation,
        // then use the faster route only with a modest timing margin.
        Device<float> x,a,b;
        x.alloc(cols);a.alloc(rows);b.alloc(rows);
        std::vector<float> hx(cols),ha(rows),hb(rows);
        for(unsigned i=0;i<cols;++i)hx[i]=float(int(i%131)-65)*0.0125f;
        x.upload(hx);
        wide_direct=false;
        fused(x.p,a.p,stream.p);ck(cudaStreamSynchronize(stream.p));
        wide_direct=true;
        fused(x.p,b.p,stream.p);ck(cudaStreamSynchronize(stream.p));
        ck(cudaMemcpy(ha.data(),a.p,rows*sizeof(float),cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(hb.data(),b.p,rows*sizeof(float),cudaMemcpyDeviceToHost));
        const bool exact=std::memcmp(ha.data(),hb.data(),rows*sizeof(float))==0;
        wide_direct=false;
        if(!exact){
            std::fprintf(stderr,"rct_wide_route=yes rows=%u cols=%u parity=no selected=lut\n",rows,cols);
            return;
        }
        Event start,end;
        const auto measure=[&](bool direct){
            wide_direct=direct;
            ck(cudaEventRecord(start.e,stream.p));
            for(unsigned i=0;i<5;++i)fused(x.p,a.p,stream.p);
            ck(cudaEventRecord(end.e,stream.p));
            return elapsed(start,end)/5.f;
        };
        const auto lut0=measure(false),direct0=measure(true);
        const auto direct1=measure(true),lut1=measure(false);
        const auto lm=(lut0+lut1)*.5f,dm=(direct0+direct1)*.5f;
        wide_direct=dm<lm*.97f;
        std::fprintf(stderr,"rct_wide_route=yes rows=%u cols=%u parity=yes lut_ms=%.6f direct_ms=%.6f selected=%s\n",
            rows,cols,lm,dm,wide_direct?"direct":"lut");
    }
    void fused(const float* x,float* y,cudaStream_t s,unsigned tokens=1,const std::uint32_t* memo_hit=nullptr){
        ffn_require(tokens&&tokens<=batch_tokens,"RWM1 fused batch extent");
        // No LUT preparation or arena lease is needed for direct dictionary
        // decode. Prefill retains the existing shared batched tables.
        if(tokens==1&&wide_direct){
            rwm_direct_code_rows<<<rows,128,0,s>>>(fast_plan.p,x,y,rows,column_tiles,memo_hit);
            ck(cudaGetLastError());return;
        }
        auto submit_batch=[&](float* table){
            if(tokens==1){
                dim3 grid((max_lut_values+255)/256,prepare_count);
                if(wide_lut)rwm_wide_lut<<<dim3((max_activation_groups+15)/16,prepare_count,1),256,0,s>>>(fast_prepare.p,x,table,cols,table_stride,memo_hit);
                else rwm_single_lut<<<grid,256,0,s>>>(fast_prepare.p,x,table,memo_hit);
                if(warp_rows)rwm_warp_rows<<<(rows+3)/4,128,0,s>>>(fast_plan.p,table,y,rows,column_tiles,memo_hit);
                else rwm_single_rows<<<rows,128,0,s>>>(fast_plan.p,table,y,rows,column_tiles,memo_hit);
                return;
            }
            dim3 grid((max_lut_values+255)/256,prepare_count,tokens);
            if(wide_lut)rwm_wide_lut<<<dim3((max_activation_groups+15)/16,prepare_count,tokens),256,0,s>>>(fast_prepare.p,x,table,cols,table_stride,nullptr);
            else rwm_fast_lut<<<grid,256,0,s>>>(fast_prepare.p,x,table,cols,table_stride);
            dim3 output_grid(rows,tokens);
            rwm_fast_rows<<<output_grid,128,0,s>>>(fast_plan.p,table,y,rows,column_tiles,table_stride);
        };
        if(batch_workspace){
            // Construction is single-owner and each warmup synchronizes
            // before another allocation can resize the unsealed arena.
            if(!batch_workspace->sealed){
                ffn_require(s==stream.p&&tokens==1,"RWM1 construction lease");
                submit_batch(batch_workspace->data);ck(cudaGetLastError());return;
            }
            // Keep both submissions and the lease event under a host lock.
            // CUDA ordering protects the table after the host lock releases.
            std::lock_guard<std::mutex> lock(batch_workspace->mutex);
            auto* table=batch_workspace->acquire(s,table_stride*tokens,device);
            submit_batch(table);ck(cudaGetLastError());batch_workspace->release(s);
        }else submit_batch(fast_table.p);
    }
    void submit(cudaStream_t s){
        if(mode!=MatrixMode::legacy){fused(input.p,output.p,s);return;}
        ck(cudaMemsetAsync(output.p,0,rows*sizeof(float),s));
        for(const auto& t:tiles){
            auto& o=*t.w;auto sh=o.s;auto* x=input.p+t.col;
            float_lut<<<(sh.groups()*sh.entries()+255)/256,256,0,s>>>(o.d.p,x,lut.p,sh.groups(),sh.entries());
            float_lut<<<(sh.groups()*16+255)/256,256,0,s>>>(o.rd.p,x,rlut.p,sh.groups(),16);
            if(sh.bits==8){
                if(sh.corrections==64)project_launch<8,true>(o,lut.p,rlut.p,tmp.p,false,s);
                else project_launch<8,false>(o,lut.p,rlut.p,tmp.p,false,s);
            }else if(sh.bits==6){
                if(sh.corrections==64)project_launch<6,true>(o,lut.p,rlut.p,tmp.p,false,s);
                else project_launch<6,false>(o,lut.p,rlut.p,tmp.p,false,s);
            }else if(sh.corrections==64)project_launch<5,true>(o,lut.p,rlut.p,tmp.p,false,s);
            else project_launch<5,false>(o,lut.p,rlut.p,tmp.p,false,s);
            ffn_accumulate<<<(sh.rows+255)/256,256,0,s>>>(output.p+t.row,tmp.p,sh.rows);
        }
    }
    void ptr(const void* p){
        cudaPointerAttributes a{};ck(cudaPointerGetAttributes(&a,p));
        ffn_require(a.type==cudaMemoryTypeDevice&&a.device==device,"RWM1 device ownership");
    }
    ~Impl(){(void)cudaSetDevice(device);if(cudaDeviceSynchronize()!=cudaSuccess)std::abort();}
};
ResidentMatrix::ResidentMatrix(const MatrixProgram& p,std::size_t budget){
    int dev=choose_5080();ck(cudaSetDevice(dev));p_=std::make_unique<Impl>(p,budget,dev);
}
ResidentMatrix::~ResidentMatrix()=default;
void ResidentMatrix::matmul(const float* input,float* output,unsigned tokens,void* stream){
    auto& g=*p_;ffn_require((g.ops&1)&&tokens&&tokens<=128&&stream&&input&&output,"RWM1 matmul request");
    ck(cudaSetDevice(g.device));g.ptr(input);g.ptr(output);auto s=reinterpret_cast<cudaStream_t>(stream);
    if(g.mode==MatrixMode::fused_direct){
        for(unsigned j=0;j<tokens;){
            auto n=std::min(g.batch_tokens,tokens-j);
            g.fused(input+std::size_t(j)*g.cols,output+std::size_t(j)*g.rows,s,n);
            ++rwm_direct_batches;rwm_direct_tokens+=n;
            j+=n;
        }
        ck(cudaGetLastError());
    }else{
        for(unsigned j=0;j<tokens;++j){
            ck(cudaMemcpyAsync(g.input.p,input+std::size_t(j)*g.cols,g.cols*sizeof(float),cudaMemcpyDeviceToDevice,s));
            ck(cudaGraphLaunch(g.graph.exec,s));
            ck(cudaMemcpyAsync(output+std::size_t(j)*g.rows,g.output.p,g.rows*sizeof(float),cudaMemcpyDeviceToDevice,s));
        }
        g.m.graph_replays+=tokens;g.m.d2d_bytes+=std::uint64_t(tokens)*(g.rows+g.cols)*sizeof(float);
    }
    ++g.m.matmul_calls;
}
bool ResidentMatrix::matmul_memo(const float* input,float* output,void* stream,
    roots::rax2::generic_memo::View view,unsigned tensor){
    auto& g=*p_;
    if(g.mode!=MatrixMode::fused_direct||!(g.ops&1)||!stream||!view.eligible(g.cols,g.rows))return false;
    ck(cudaSetDevice(g.device));g.ptr(input);g.ptr(output);
    auto s=reinterpret_cast<cudaStream_t>(stream);
    ck(roots::rax2::generic_memo::lookup(view,tensor,1,input,g.cols,output,g.rows,s));
    g.fused(input,output,s,1,view.state);
    ck(cudaPeekAtLastError());
    ck(roots::rax2::generic_memo::save(view,tensor,1,input,g.cols,output,g.rows,s));
    ++g.m.matmul_calls;++rwm_direct_batches;++rwm_direct_tokens;
    return true;
}
void ResidentMatrix::lookup(const int32_t* ids,float* output,unsigned tokens,void* stream){
    auto& g=*p_;ffn_require((g.ops&2)&&tokens&&tokens<=128&&stream&&ids&&output,"RWM1 lookup request");
    ck(cudaSetDevice(g.device));g.ptr(ids);g.ptr(output);auto s=reinterpret_cast<cudaStream_t>(stream);
    unsigned n=g.cols*tokens;
    rwm_lookup<<<(n+255)/256,256,0,s>>>(g.gather.p,ids,output,g.rows,g.cols,(g.cols+4095)/4096,tokens);
    ck(cudaGetLastError());++g.m.lookup_calls;
}
ResidentMatrix::Metrics ResidentMatrix::metrics()const{return p_->m;}

struct ResidentProjectionGroup::Impl {
    std::array<ResidentMatrix::Impl*,3> matrices{};
    std::array<unsigned,3> offsets{};
    std::shared_ptr<BatchWorkspace> workspace;
    Device<MatrixFastTile> plan,preparations;
    unsigned count=0,cols=0,max_rows=0,max_lut_values=0,batch=0,prepare_count=0;
    std::size_t stride=0,shared=0;
    std::uint64_t saved=0;
    int device=-1;
    bool warp_rows=true;
};
ResidentProjectionGroup::ResidentProjectionGroup(const std::vector<ResidentMatrix*>& matrices,
        const std::vector<const MatrixProgram*>& programs){
    if(matrices.size()<2||matrices.size()>3||matrices.size()!=programs.size())return;
    auto g=std::make_unique<Impl>();
    for(std::size_t i=0;i<matrices.size();++i){
        if(!matrices[i]||!programs[i])return;
        auto& m=*matrices[i]->p_;
        if(m.wide_direct||m.mode!=MatrixMode::fused_direct||!(m.ops&1)||!m.batch_workspace||
            !m.batch_workspace->sealed||m.rows!=programs[i]->rows||m.cols!=programs[i]->cols)return;
        if(!i){g->workspace=m.batch_workspace;g->device=m.device;g->cols=m.cols;}
        if(m.batch_workspace!=g->workspace||m.device!=g->device||m.cols!=g->cols)return;
        g->warp_rows&=m.warp_rows;
        g->matrices[i]=&m;g->max_rows=std::max(g->max_rows,m.rows);
        g->max_lut_values=std::max(g->max_lut_values,m.max_lut_values);
    }
    const auto layout=compile_projection_lut(programs);
    if(!layout.words||layout.words>g->workspace->words||layout.unique_tables>65535)return;
    g->stride=layout.words;g->batch=unsigned(std::min<std::size_t>(16,g->workspace->words/g->stride));
    g->count=unsigned(matrices.size());g->shared=layout.offsets.size()-layout.unique_tables;
    std::vector<MatrixFastTile> rows,prep;
    rows.reserve(layout.offsets.size());prep.reserve(layout.unique_tables);
    for(unsigned i=0;i<g->count;++i){
        const auto& m=*g->matrices[i];g->offsets[i]=unsigned(rows.size());
        for(const auto& tile:m.tiles){
            const auto& o=*tile.w;const auto sh=o.s;
            const auto j=rows.size();
            MatrixFastTile d{o.c.view(),o.e.view(),o.sc.view(),o.d.p,o.rd.p,tile.col,sh.groups(),sh.tiles(),
                sh.corrections,sh.extra_bytes(),layout.offsets[j],sh.bits,o.wide,bool(layout.prepare[j])};
            rows.push_back(d);if(d.prepare)prep.push_back(d);
        }
    }
    // Cache only immutable descriptors; reuse the existing bounded LUT
    // arena. No activation or output data is retained between invocations.
    ck(cudaSetDevice(g->device));
    g->plan.alloc(rows.size());g->plan.upload(rows);
    g->prepare_count=unsigned(prep.size());
    g->preparations.alloc(prep.size());g->preparations.upload(prep);
    p_=std::move(g);
}
ResidentProjectionGroup::~ResidentProjectionGroup()=default;
bool ResidentProjectionGroup::matmul(const float* input,float* const* outputs,unsigned tokens,void* stream){
    if(!p_||!input||!outputs||!stream||!tokens||tokens>128)return false;
    auto& g=*p_;
    const unsigned launches=(tokens+g.batch-1)/g.batch;
    unsigned separate=0;
    for(unsigned i=0;i<g.count;++i){
        const auto& m=*g.matrices[i];
        separate+=(tokens+m.batch_tokens-1)/m.batch_tokens;
    }
    if(launches>=separate)return false; // no launch-count regression
    const auto overlap=[](const void* a,std::size_t an,const void* b,std::size_t bn){
        const auto x=reinterpret_cast<std::uintptr_t>(a),y=reinterpret_cast<std::uintptr_t>(b);
        return x<=y?y-x<an:x-y<bn;
    };
    const auto input_bytes=std::size_t(tokens)*g.cols*sizeof(float);
    for(unsigned i=0;i<g.count;++i){
        const auto size=std::size_t(tokens)*g.matrices[i]->rows*sizeof(float);
        if(!outputs[i]||overlap(input,input_bytes,outputs[i],size))return false;
        for(unsigned j=0;j<i;++j)
            if(overlap(outputs[j],std::size_t(tokens)*g.matrices[j]->rows*sizeof(float),outputs[i],size))return false;
    }
    ck(cudaSetDevice(g.device));
    g.matrices[0]->ptr(input);
    for(unsigned i=0;i<g.count;++i)g.matrices[i]->ptr(outputs[i]);
    auto s=reinterpret_cast<cudaStream_t>(stream);
    std::lock_guard<std::mutex> lock(g.workspace->mutex);
    for(unsigned j=0;j<tokens;){
        const unsigned n=std::min(g.batch,tokens-j);
        auto* table=g.workspace->acquire(s,g.stride*n,g.device);
        GroupOutputs bindings{};
        for(unsigned i=0;i<g.count;++i){
            const auto& m=*g.matrices[i];
            bindings.items[i]={g.plan.p+g.offsets[i],outputs[i]+std::size_t(j)*m.rows,m.rows,m.column_tiles};
        }
        dim3 prep_grid((g.max_lut_values+255)/256,g.prepare_count,n);
        rwm_fast_lut<<<prep_grid,256,0,s>>>(g.preparations.p,input+std::size_t(j)*g.cols,table,g.cols,g.stride);
        // Honor the chosen compressed decode geometry in grouped windows
        // as well as standalone matrices. Preserve the existing batch path.
        if(n==1&&g.warp_rows)
            rwm_group_warp_rows<<<dim3((g.max_rows+3)/4,n,g.count),128,0,s>>>(bindings,table,g.stride);
        else rwm_group_rows<<<dim3(g.max_rows,n,g.count),128,0,s>>>(bindings,table,g.stride);
        ck(cudaGetLastError());g.workspace->release(s);
        ++rwm_direct_batches;rwm_direct_tokens+=std::uint64_t(n)*g.count;j+=n;
    }
    for(unsigned i=0;i<g.count;++i)++g.matrices[i]->m.matmul_calls;
    g.saved+=separate-launches;
    return true;
}
std::size_t ResidentProjectionGroup::shared_tables()const noexcept{return p_?p_->shared:0;}
std::uint64_t ResidentProjectionGroup::launch_pairs_saved()const noexcept{return p_?p_->saved:0;}
}
