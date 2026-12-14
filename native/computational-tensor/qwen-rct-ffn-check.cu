// Real Qwen SwiGLU full-block RFF1 qualification against the original Q8_0.
// The existing RVQ encoder runs offline, not in the speech request path.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define RCT_REFINE_NO_MAIN
#include "refine-bench.cpp"
#include "ffn-executable.h"
#include <filesystem>
namespace ra=roots::rct::assembly;
namespace fs=std::filesystem;
static void check_cuda(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> struct gpu_mem {
    T* p=nullptr;
    explicit gpu_mem(size_t n){check_cuda(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
    ~gpu_mem(){if(p)cudaFree(p);}
    gpu_mem(const gpu_mem&)=delete;gpu_mem& operator=(const gpu_mem&)=delete;
};
struct stream_guard{
    cudaStream_t p=nullptr;
    stream_guard(){check_cuda(cudaStreamCreateWithFlags(&p,cudaStreamNonBlocking));}
    ~stream_guard(){if(p){cudaStreamSynchronize(p);cudaStreamDestroy(p);}}
};
struct graph_guard{
    cudaGraph_t graph=nullptr;cudaGraphExec_t exec=nullptr;
    ~graph_guard(){if(exec)cudaGraphExecDestroy(exec);if(graph)cudaGraphDestroy(graph);}
};
__global__ static void q8_projection(const unsigned char* w,const float* x,float* y,unsigned k){
    const unsigned r=blockIdx.x,tid=threadIdx.x;
    const auto* row=w+size_t(r)*(k/32)*34;
    float acc=0;
    for(unsigned j=tid;j<k;j+=blockDim.x){
        const auto* block=row+(j/32)*34;
        const auto scale=__half2float(__ushort_as_half(static_cast<unsigned short>(unsigned(block[0])|(unsigned(block[1])<<8))));
        const int code=block[2+j%32];
        acc=__fmaf_rn(scale*float(code<128?code:code-256),x[j],acc);
    }
    __shared__ float sums[128];sums[tid]=acc;__syncthreads();
    for(unsigned n=64;n;n/=2){if(tid<n)sums[tid]+=sums[tid+n];__syncthreads();}
    if(!tid)y[r]=sums[0];
}
__global__ static void swiglu(float* gate,const float* up,unsigned n){
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){float g=gate[i];gate[i]=g/(1.f+expf(-g))*up[i];}
}
template<class T> static std::vector<T> read_exact(const fs::path& path,size_t n){
    std::vector<T> v(n);std::ifstream f(path,std::ios::binary);
    require(bool(f.read(reinterpret_cast<char*>(v.data()),std::streamsize(n*sizeof(T))))&&f.peek()==EOF,"Qwen fixture extent");
    return v;
}
static std::vector<float> read_tile(const fs::path& path,unsigned rows,unsigned cols){
    std::ifstream f(path,std::ios::binary);unsigned h[2]{};
    require(bool(f.read(reinterpret_cast<char*>(h),8))&&h[0]==rows&&h[1]==cols,"Qwen tile header");
    std::vector<float> v(size_t(rows)*cols);
    require(bool(f.read(reinterpret_cast<char*>(v.data()),v.size()*4))&&f.peek()==EOF,"Qwen tile extent");
    return v;
}
static double nrmse(const std::vector<float>& a,const std::vector<float>& b){
    require(a.size()==b.size(),"Qwen oracle shape");
    double err=0,ref=0;
    for(size_t i=0;i<a.size();++i){require(std::isfinite(a[i])&&std::isfinite(b[i]),"Qwen nonfinite output");double d=double(a[i])-b[i];err+=d*d;ref+=double(b[i])*b[i];}
    require(ref>0,"Qwen degenerate output");return std::sqrt(err/ref);
}
int main(int argc,char** argv)try{
    require(argc==3||argc==4,"usage: roots-qwen-rct-ffn-check fixture-directory output.rff1 [correction-quota]");
    const unsigned quota=argc==4?unsigned(std::stoul(argv[3])):8;
    require(quota<=64,"RCT correction quota");
    fs::path root=argv[1],archive=argv[2];std::ifstream meta(root/"geometry.txt");
    std::string magic;unsigned hidden=0,inner=0;
    require(bool(meta>>magic>>hidden>>inner)&&magic=="QWFFN1"&&hidden>=256&&inner>=256&&hidden%256==0&&inner%256==0&&hidden<=16384&&inner<=16384&&uint64_t(hidden)*inner*3<=64000000,"Qwen FFN shape");
    int count=0;check_cuda(cudaGetDeviceCount(&count));int device=-1;
    for(int i=0;i<count;++i){cudaDeviceProp prop{};check_cuda(cudaGetDeviceProperties(&prop,i));if(std::string(prop.name).find("RTX 5080")!=std::string::npos){device=i;break;}}
    require(device>=0,"Qwen RTX 5080 unavailable");check_cuda(cudaSetDevice(device));
    ra::FfnProgram p;p.hidden=hidden;p.inner=inner;p.activation=ra::Gate::silu;
    const auto encode_begin=Clock::now();
    // One bounded preferred profile. Rejection keeps the validated original Q8
    // route; no repeated training or quality relaxation.
    for(unsigned role=0;role<3;++role){
        const unsigned nr=role==2?hidden:inner,nc=role==2?inner:hidden;
        for(unsigned r=0;r<nr;r+=2048)for(unsigned c=0;c<nc;c+=4096){
            const unsigned rows=std::min(2048u,nr-r),cols=std::min(4096u,nc-c);
            auto w=read_tile(root/("w-"+std::to_string(role)+"-"+std::to_string(r)+"-"+std::to_string(c)+".bin"),rows,cols);
            auto variants=compress(w,{rows,cols,5,0},int(quota));require(variants.size()==1,"preferred RCT profile");
            const auto& v=variants[0];
            p.tiles.push_back({ra::Projection(role),r,c,ra::bind(v.s,v.dict,v.residual,v.scales,v.codes,v.extra)});
        }
        std::cout<<"qwen_rct_projection_encoded=yes role="<<role<<std::endl;
    }
    const double encode_ms=ms(encode_begin);
    auto bytes=ra::validate_ffn(p,ra::ffn_wire::max_file);
    ra::save_ffn(p,archive);auto restored=ra::load_ffn(archive);
    ra::ResidentFfn rct(restored,256*1024*1024);
    const size_t raw_bytes=size_t(hidden)*inner/32*34;
    stream_guard stream;graph_guard graph;
    gpu_mem<unsigned char> wg(raw_bytes),wu(raw_bytes),wd(raw_bytes);
    gpu_mem<float> x(hidden),g(inner),u(inner),y(hidden);
    for(unsigned role=0;role<3;++role){
        auto v=read_exact<unsigned char>(root/("q8-"+std::to_string(role)+".bin"),raw_bytes);
        auto ptr=role==0?wg.p:role==1?wu.p:wd.p;
        check_cuda(cudaMemcpy(ptr,v.data(),raw_bytes,cudaMemcpyHostToDevice));
    }
    auto launch=[&](){
        q8_projection<<<inner,128,0,stream.p>>>(wg.p,x.p,g.p,hidden);
        q8_projection<<<inner,128,0,stream.p>>>(wu.p,x.p,u.p,hidden);
        swiglu<<<(inner+255)/256,256,0,stream.p>>>(g.p,u.p,inner);
        q8_projection<<<hidden,128,0,stream.p>>>(wd.p,g.p,y.p,inner);
    };
    std::vector<float> input(hidden),baseline(hidden);std::mt19937 rng(5080);
    for(auto& v:input)v=float(int(rng()%257)-128)/128.f;
    check_cuda(cudaMemcpy(x.p,input.data(),hidden*4,cudaMemcpyHostToDevice));launch();check_cuda(cudaStreamSynchronize(stream.p));
    check_cuda(cudaStreamBeginCapture(stream.p,cudaStreamCaptureModeThreadLocal));launch();
    check_cuda(cudaStreamEndCapture(stream.p,&graph.graph));check_cuda(cudaGraphInstantiate(&graph.exec,graph.graph,0));
    double max_error=0,q8_ms=0,rct_ms=0;
    struct events{cudaEvent_t begin{},end{};events(){check_cuda(cudaEventCreate(&begin));check_cuda(cudaEventCreate(&end));}~events(){cudaEventDestroy(begin);cudaEventDestroy(end);}} timing;
    constexpr unsigned samples=3,repeats=40;
    for(unsigned sample=0;sample<samples;++sample){
        for(auto& v:input)v=float(int(rng()%257)-128)/128.f;
        check_cuda(cudaMemcpy(x.p,input.data(),hidden*4,cudaMemcpyHostToDevice));
        check_cuda(cudaGraphLaunch(graph.exec,stream.p));check_cuda(cudaStreamSynchronize(stream.p));
        check_cuda(cudaEventRecord(timing.begin,stream.p));
        for(unsigned i=0;i<repeats;++i)check_cuda(cudaGraphLaunch(graph.exec,stream.p));
        check_cuda(cudaEventRecord(timing.end,stream.p));check_cuda(cudaEventSynchronize(timing.end));
        float elapsed=0;check_cuda(cudaEventElapsedTime(&elapsed,timing.begin,timing.end));q8_ms+=elapsed/repeats;
        check_cuda(cudaMemcpy(baseline.data(),y.p,hidden*4,cudaMemcpyDeviceToHost));
        const auto trial=rct.run(input,repeats,true);rct_ms+=trial.mean_device_ms;
        const auto independent=ra::execute_ffn(restored,input);
        std::vector<float> oracle(independent.begin(),independent.end());
        require(nrmse(trial.output,oracle)<2e-4,"RCT independent packed parity");
        max_error=std::max(max_error,nrmse(trial.output,baseline));
    }
    q8_ms/=samples;rct_ms/=samples;
    // Do not authorize a live speech route from synthetic activations. Mark
    // whether this candidate merits real-token / waveform qualification.
    const bool candidate=max_error<=.015&&rct_ms<q8_ms*.98;
    std::cout<<std::setprecision(9)<<"qwen_rct_ffn_qualified=yes hidden="<<hidden<<" inner="<<inner
        <<" correction_quota="<<quota<<" tiles="<<restored.tiles.size()<<" q8_bytes="<<raw_bytes*3<<" rct_bytes="<<bytes
        <<" q8_ms="<<q8_ms<<" rct_ms="<<rct_ms<<" max_output_nrmse="<<max_error
        <<" encode_ms="<<encode_ms<<" synthetic_activations=yes candidate="<<(candidate?"yes":"no")
        <<" live_route=not_enabled\n";
    return 0;
}catch(const std::exception& e){std::cerr<<"qwen-rct-ffn: "<<e.what()<<'\n';return 1;}
