#include "tensor-cuda-executor.h"
#include <iostream>
#include <iomanip>
using namespace roots::memory;
namespace t=compute::tensor;
using t::op;
static void require(bool b){if(!b)throw std::runtime_error("tensor accelerated check failed");}
int main(int argc,char** argv){
    int devices=0;if(cuInit(0)!=CUDA_SUCCESS||cuDeviceGetCount(&devices)!=CUDA_SUCCESS||!devices)return 77;
    try{
        uint64_t side=argc==2?std::stoull(argv[1]):32;
        if(argc>2||side<16||side>512||side%16)throw std::invalid_argument("matrix side 16..512, multiple of 16");
        auto ctx=std::make_shared<native_cuda_context>();fabric f;
        uint64_t n=side*side;
        f.add_device("gpu",std::make_shared<native_cuda_provider>(ctx,false),64ull*1024*1024);
        auto a=f.allocate("gpu",n*2),b=f.allocate("gpu",n*2),c=f.allocate("gpu",n*4),s=f.allocate("gpu",4);
        std::vector<uint16_t> ha(n,0x3c00),hb(n,0x3800);std::vector<float> hc(n);
        f.upload(a,ha.data(),host_size(n*2));f.upload(b,hb.data(),host_size(n*2));
        t::program p{{{{1,0,n*2},t::dtype::f16,2,{side,side,0,0}},
            {{2,0,n*2},t::dtype::f16,2,{side,side,0,0}},
            {{3,0,n*4},t::dtype::f32,2,{side,side,0,0}},
            {{4,0,4},t::dtype::f32,1,{1,0,0,0}}},
            {{op::matmul,2,0,1},{op::scale,2,2,t::none,0.5f},{op::add,2,2,2},{op::sum_parallel,3,2}}};
        std::vector<t::cuda_binding> bindings{{1,a,n*2,false},{2,b,n*2,false},{3,c,n*4},{4,s,4}};
        t::cuda_executor exec(ctx);
        CUdevice dev;int major=0;{native_cuda_context::scope scope(*ctx);native_cuda_check(cuCtxGetDevice(&dev),"test device");
            native_cuda_check(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,dev),"test capability");}
        for(auto route:{assembly::matrix_route::scalar,assembly::matrix_route::automatic,assembly::matrix_route::tensor}){
            if(route==assembly::matrix_route::tensor&&major<7)continue;
            p.code[0].matrix=route;
            for(int trial=0;trial<3;++trial){
                auto q=exec.execute(f,p,bindings,trial==0?t::cuda_route::interpreter:t::cuda_route::compiled);
                require(q.launches==4&&q.passes==3&&q.parallel_reductions==1&&q.payload_h2d==0&&q.payload_d2h==0);
                if(route==assembly::matrix_route::tensor)require(q.matrix_tensor==1);
                if(route==assembly::matrix_route::scalar)require(q.matrix_scalar==1);
                f.download(c,hc.data(),host_size(n*4));float sum=0;f.download(s,&sum,4);
                for(float v:hc)require(v==float(side)*0.5f);
                require(sum==float(n)*float(side)*0.5f);
                std::cout<<std::fixed<<std::setprecision(4)<<"side="<<side<<" matrix_tensor="<<q.matrix_tensor
                    <<" matrix_scalar="<<q.matrix_scalar<<" trial="<<trial<<" launches="<<q.launches
                    <<" kernel_ms="<<q.kernel_ms<<" wall_ms="<<q.wall_ms
                    <<" parallel_reductions="<<q.parallel_reductions<<" payload_h2d=0 payload_d2h=0 validated=yes\n";
            }
        }
        // Nonuniform, odd-size reduction across multiple blocks; match CPU tree.
        uint64_t count=100003;
        auto x=f.allocate("gpu",count*4);std::vector<float> hx(count);
        for(size_t i=0;i<hx.size();++i)hx[i]=float(int(i%37)-18)*0.125f;
        f.upload(x,hx.data(),host_size(count*4));
        t::program reduction{{{{5,0,count*4},t::dtype::f32,1,{count,0,0,0}},p.registers[3]},{{op::sum_parallel,1,0}}};
        auto q=exec.execute(f,reduction,{{5,x,count*4,false},{4,s,4}});
        float actual=0;f.download(s,&actual,4);
        require(q.launches==2&&actual==t::parallel_reference(reinterpret_cast<unsigned char*>(hx.data()),count));
        // Check nonuniform external-RHS reuse and self operations against CPU.
        t::program chain{{reduction.registers[0],{{6,0,count*4},t::dtype::f32,1,{count,0,0,0}}},
            {{op::add,1,0,0},{op::mul,1,1,0},{op::add,1,1,1}}};
        auto y=f.allocate("gpu",count*4);std::vector<float> hy(count);
        for(auto r:{t::cuda_route::interpreter,t::cuda_route::compiled}){
            auto z=exec.execute(f,chain,{{5,x,count*4,false},{6,y,count*4}},r);
            require(z.launches==1);f.download(y,hy.data(),host_size(count*4));for(size_t i=0;i<hy.size();++i)require(hy[i]==4*hx[i]*hx[i]);
        }
        f.release(y);f.release(x);f.release(s);f.release(c);f.release(b);f.release(a);
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
