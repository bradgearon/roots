#include "tensor-cuda-executor.h"
#include <iostream>
#include <iomanip>
#include <random>
using namespace roots::memory;
namespace t=compute::tensor;
int main(int argc,char** argv){
    int count=0;if(cuInit(0)!=CUDA_SUCCESS||cuDeviceGetCount(&count)!=CUDA_SUCCESS||!count)return 77;
    try{
        if(argc!=5)throw std::invalid_argument("usage: roots-tensor-projection-bench M N K Q4_K|Q6_K");
        auto dim=[](const char* s){auto n=std::stoull(s);if(!n||n>65536)throw std::invalid_argument("dimension 1..65536");return n;};
        uint64_t m=dim(argv[1]),n=dim(argv[2]),k=dim(argv[3]);
        std::string name=argv[4];
        auto type=name=="Q4_K"?t::dtype::q4_k:name=="Q6_K"?t::dtype::q6_k:throw std::invalid_argument("benchmark format");
        auto fmt=t::format_of(type);
        if(k%fmt.values||m*n>t::max_work||n*k>t::max_work||m*k>t::max_work||m*n*k>t::max_program_work)
            throw std::invalid_argument("benchmark geometry or work budget");
        uint64_t wb=t::storage_bytes(type,n*k),ab=m*k*4,db=m*n*4;
        std::vector<unsigned char> weights(host_size(wb));
        std::vector<float> input(host_size(m*k));
        // Nonuniform, finite, exactly FP16-representable decoded weights.
        for(uint64_t block=0;block<n*k/256;++block){
            auto* p=weights.data()+block*fmt.bytes;
            for(unsigned j=0;j<fmt.bytes;++j)p[j]=static_cast<unsigned char>((block*13+j*29)%256);
            if(type==t::dtype::q4_k){p[0]=0;p[1]=0x1c;p[2]=0;p[3]=0x18;}
            else{
                for(unsigned j=0;j<16;++j)p[192+j]=static_cast<unsigned char>(int((block+j)%15)-7);
                p[208]=0;p[209]=0x1c;
            }
        }
        for(uint64_t j=0;j<m*k;++j)input[j]=float(int(j%31)-15)/64;
        auto ctx=std::make_shared<native_cuda_context>();fabric f;
        f.add_device("gpu",std::make_shared<native_cuda_provider>(ctx,false),wb+ab+db+4096);
        auto a=f.allocate("gpu",ab),b=f.allocate("gpu",wb),d=f.allocate("gpu",db);
        f.upload(a,input.data(),host_size(ab));f.upload(b,weights.data(),host_size(wb));
        t::program p{{{{1,0,ab},t::dtype::f32,2,{m,k,0,0}},{{2,0,wb},type,2,{n,k,0,0}},
            {{3,0,db},t::dtype::f32,2,{m,n,0,0}}},{{t::op::matmul_quantized,2,0,1}},t::max_program_work};
        std::vector<t::cuda_binding> bindings{{1,a,ab,false},{2,b,wb,false},{3,d,db}};
        t::cuda_executor exec(ctx);
        std::vector<std::pair<uint64_t,double>> expected;
        // Deterministic 32 spread-out outputs, including the two endpoints.
        for(uint64_t j=0;j<std::min<uint64_t>(32,m*n);++j){
            uint64_t index=j*(m*n-1)/std::max<uint64_t>(1,std::min<uint64_t>(32,m*n)-1);
            double sum=0;
            for(uint64_t col=0;col<k;++col)sum+=double(input[(index/n)*k+col])*t::read_quantized(type,weights.data(),(index%n)*k+col);
            expected.emplace_back(index,sum);
        }
        CUdevice dev=0;int major=0;native_cuda_check(cuDeviceGet(&dev,0),"benchmark device");
        native_cuda_check(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,dev),"benchmark capability");
        std::cout<<std::fixed<<std::setprecision(5);
        for(auto policy:{t::projection_policy::generic,t::projection_policy::automatic,t::projection_policy::tiled,t::projection_policy::tiled8,t::projection_policy::tiled16,t::projection_policy::tensor_fp16,t::projection_policy::tensor_shared}){
            if((policy==t::projection_policy::tiled||policy==t::projection_policy::tiled8||policy==t::projection_policy::tiled16)&&m<2)continue;
            if((policy==t::projection_policy::tiled8||policy==t::projection_policy::tiled16)&&major<7)continue;
            if(policy==t::projection_policy::tensor_shared&&(major<7||m%32||n%16||k%16))continue;
            if(policy==t::projection_policy::tensor_fp16&&(major<7||m%16||n%16||k%16))continue;
            const char* route=policy==t::projection_policy::automatic?"auto":policy==t::projection_policy::generic?"generic":policy==t::projection_policy::tiled?"tiled4":policy==t::projection_policy::tiled8?"tiled8":policy==t::projection_policy::tiled16?"tiled16":policy==t::projection_policy::tensor_shared?"tensor_shared":"tensor_fp16";
            for(bool graph:{false,true}){
                t::execution_options opts;opts.projection=policy;opts.graph=graph;opts.tune_gemv=policy==t::projection_policy::automatic&&m==1;
                for(int trial=0;trial<4;++trial){
                    auto stats=exec.execute(f,p,bindings,t::cuda_route::interpreter,true,opts);
                    double error=0;
                    for(auto sample:expected){
                        float actual=0;f.download(fabric::offset(d,sample.first*4),&actual,4);
                        error=std::max(error,std::abs(double(actual)-sample.second));
                        if(!std::isfinite(actual)||std::abs(double(actual)-sample.second)>0.002*(1+std::abs(sample.second)))
                            throw std::runtime_error("projection benchmark numerical mismatch");
                    }
                    if(stats.payload_h2d||stats.payload_d2h||(graph&&trial&&stats.graph_hits!=1))throw std::runtime_error("projection benchmark residency/cache");
                    std::cout<<"format="<<name<<" m="<<m<<" n="<<n<<" k="<<k<<" route="<<route
                        <<" graph="<<graph<<" trial="<<trial<<" launches="<<stats.launches<<" graph_hits="<<stats.graph_hits
                        <<" gemv="<<stats.specialized_gemv<<" tiled="<<stats.tiled_gemm<<" tensor="<<stats.packed_tensor
                        <<" tune_hits="<<stats.tune_hits<<" tune_misses="<<stats.tune_misses<<" tune_ms="<<stats.tune_ms
                        <<" chunks="<<stats.projection_chunks<<" kernel_ms="<<stats.kernel_ms<<" wall_ms="<<stats.wall_ms
                        <<" packed_GBps="<<(stats.kernel_ms?double(wb)/stats.kernel_ms/1e6:0)
                        <<" effective_TFLOPS="<<(stats.kernel_ms?2.0*m*n*k/stats.kernel_ms/1e9:0)
                        <<" sampled_max_error="<<error<<" payload_h2d=0 payload_d2h=0 sampled_validated=yes"<<std::endl;
                }
            }
        }
        f.release(d);f.release(b);f.release(a);return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
