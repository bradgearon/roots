#include "attention-evaluation.cuh"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace a=roots::rax2::attention;
static void check(cudaError_t rc){if(rc!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(rc));}
static void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
template<class T> struct Buffer {
    T* ptr=nullptr;
    explicit Buffer(std::size_t n){check(cudaMallocManaged(reinterpret_cast<void**>(&ptr),n*sizeof(T)));}
    ~Buffer(){if(ptr)cudaFree(ptr);}
    Buffer(const Buffer&)=delete;
};
struct Stream {
    cudaStream_t stream{};
    Stream(){check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));}
    ~Stream(){cudaStreamDestroy(stream);}
};
static void run(int count,int dk,int dv,float softcap,int mask_heads,bool all_masked=false){
    a::Plan p;
    p.tokens=count;p.query_heads=4;p.key_heads=2;p.value_heads=2;p.mask_heads=mask_heads;
    p.key_dims=dk;p.value_dims=dv;p.scale=0.125f;p.softcap=softcap;
    const int qs=dk+5,ks=dk+7,vs=dv+3,ms=count+11;
    p.query_head_stride=qs*sizeof(float);
    p.key_token_stride=ks*sizeof(__half);
    p.key_head_stride=std::size_t(count)*p.key_token_stride;
    p.value_token_stride=vs*sizeof(__half);
    p.value_head_stride=std::size_t(count)*p.value_token_stride;
    p.mask_head_stride=ms*sizeof(__half);
    require(p.valid(),"plan rejected");
    Buffer<float> q(p.query_heads*qs),out(p.query_heads*dv),scratch(std::max<std::size_t>(1,p.workspace_floats()));
    Buffer<__half> k(p.key_heads*count*ks),v(p.value_heads*count*vs),mask(mask_heads*ms);
    for(int i=0;i<p.query_heads*qs;++i)q.ptr[i]=std::sin(i*0.17f);
    for(int i=0;i<p.key_heads*count*ks;++i)k.ptr[i]=__float2half(std::cos(i*0.031f));
    for(int i=0;i<p.value_heads*count*vs;++i)v.ptr[i]=__float2half(std::sin(i*0.071f));
    for(int h=0;h<mask_heads;++h)for(int i=0;i<count;++i){
        const bool omit=all_masked||(i+1<count&&(i/int(a::page_tokens)==1||((i+h)%7==0)));
        mask.ptr[h*ms+i]=__float2half(omit?-std::numeric_limits<float>::infinity():float((i+h)%5)*-0.125f);
    }
    Stream stream;
    const a::Operands operands{q.ptr,k.ptr,v.ptr,mask.ptr,out.ptr};
    auto validate=[&]{
        check(cudaStreamSynchronize(stream.stream));
        for(int h=0;h<p.query_heads;++h){
            if(all_masked){
                for(int d=0;d<dv;++d)require(std::isnan(out.ptr[h*dv+d]),"empty output policy");
                continue;
            }
            std::vector<double> scores(count);double m=-INFINITY;
            const auto* key=k.ptr+std::size_t(h/2)*count*ks;
            const auto* value=v.ptr+std::size_t(h/2)*count*vs;
            for(int i=0;i<count;++i){
                const double bias=__half2float(mask.ptr[(h%mask_heads)*ms+i]);
                if(bias==-INFINITY){scores[i]=-INFINITY;continue;}
                double dot=0;
                for(int d=0;d<dk;++d)dot+=double(q.ptr[h*qs+d])*__half2float(key[i*ks+d]);
                double s=dot*p.scale;
                if(softcap!=0)s=softcap*std::tanh(s/softcap);
                scores[i]=s+bias;m=std::max(m,scores[i]);
            }
            double denominator=0;std::vector<double> n(dv,0);
            for(int i=0;i<count;++i){
                const double w=std::exp(scores[i]-m);denominator+=w;
                if(w!=0)for(int d=0;d<dv;++d)n[d]+=w*__half2float(value[i*vs+d]);
            }
            for(int d=0;d<dv;++d){
                const double expected=n[d]/denominator;
                require(std::abs(double(out.ptr[h*dv+d])-expected)<5e-4*(1+std::abs(expected)),"CUDA attention versus dense oracle");
            }
        }
    };
    check(a::submit(p,operands,p.workspace_floats()?scratch.ptr:nullptr,p.workspace_floats(),stream.stream));validate();
    // Capture/replay with the same addresses but changed query values.
    cudaGraph_t graph{};cudaGraphExec_t exec{};
    check(cudaStreamBeginCapture(stream.stream,cudaStreamCaptureModeThreadLocal));
    check(a::submit(p,operands,p.workspace_floats()?scratch.ptr:nullptr,p.workspace_floats(),stream.stream));
    check(cudaStreamEndCapture(stream.stream,&graph));
    check(cudaGraphInstantiate(&exec,graph,0));
    for(int i=0;i<p.query_heads*qs;++i)q.ptr[i]=-q.ptr[i]+0.125f;
    check(cudaGraphLaunch(exec,stream.stream));validate();
    check(cudaGraphExecDestroy(exec));check(cudaGraphDestroy(graph));
}
int main()try{
    check(cudaSetDevice(0));
    unsigned cases=0;
    for(int count:{1,127,128,129,257,1027})for(int width:{33,128,256})
    for(float cap:{0.0f,4.0f})for(int mh:{1,2}){
        run(count,width,width/2+1,cap,mh);++cases;
    }
    run(257,64,64,0,1,true);++cases;
    run(128,64,64,0,1,true);++cases;
    run(129,1024,1024,4,2);++cases;
    run(16513,33,65,0,1);++cases; // multiple reduction chunks
    std::cout<<"rax_recursive_attention_cuda=pass cases="<<cases<<" graph_replay=yes gqa=yes masked_pages=yes"<<std::endl;
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
