#include "tensor-cuda-executor.h"
#include "gguf-cuda-range-loader.h"
#include <fstream>
#include <iostream>
#include <chrono>
using namespace roots::memory;
namespace t=compute::tensor;
int main(int argc,char** argv){
    int devices=0;if(cuInit(0)!=CUDA_SUCCESS||cuDeviceGetCount(&devices)!=CUDA_SUCCESS||!devices)return 77;
    try{
        if(argc!=8)throw std::invalid_argument("usage: audio-range-projection-check MODEL OFFSET ROWS COLS F16|Q8_0|F32 ORACLE REPEAT");
        auto source=std::filesystem::u8path(argv[1]);
        auto offset=std::stoull(argv[2]),rows=std::stoull(argv[3]),cols=std::stoull(argv[4]);
        std::string format=argv[5];auto repeats=std::stoul(argv[7]);
        if(!rows||!cols||rows>65536||cols>65536||rows>t::max_work/cols||!repeats||repeats>100)
            throw std::invalid_argument("projection bounds");
        auto type=format=="F16"?t::dtype::f16:format=="Q8_0"?t::dtype::q8_0:format=="F32"?t::dtype::f32:throw std::invalid_argument("weight format");
        auto bytes=t::storage_bytes(type,rows*cols);
        if(bytes>128ull*1024*1024||(type==t::dtype::q8_0&&cols%32))throw std::invalid_argument("weight extent");
        auto size=std::filesystem::file_size(source);check_range(size,offset,bytes);
        std::vector<float> x(cols),expected(rows),y(rows);
        std::ifstream in(std::filesystem::u8path(argv[6]),std::ios::binary);
        if(!in.read(reinterpret_cast<char*>(x.data()),cols*4)||!in.read(reinterpret_cast<char*>(expected.data()),rows*4)||in.peek()!=EOF)
            throw std::invalid_argument("projection oracle extent");
        auto ctx=std::make_shared<native_cuda_context>();fabric mem;
        mem.add_device("gpu",std::make_shared<native_cuda_provider>(ctx,false),bytes+(rows+cols)*4+64ull*1024*1024);
        auto input=mem.allocate("gpu",cols*4),weight=mem.allocate("gpu",bytes),output=mem.allocate("gpu",rows*4);
        striped::file file(source,false);gguf_cuda_range_loader loader(ctx);
        const auto start=std::chrono::steady_clock::now();
        loader.load(mem,weight,bytes,file,offset,size);
        auto load_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        mem.upload(input,x.data(),cols*4);
        t::program p;p.work_budget=t::max_program_work;
        p.registers={{{1,0,cols*4},t::dtype::f32,2,{1,cols,0,0}},
                     {{2,0,bytes},type,2,{rows,cols,0,0}},
                     {{3,0,rows*4},t::dtype::f32,2,{1,rows,0,0}}};
        auto code=type==t::dtype::f16?t::op::matmul_f16_weight:type==t::dtype::q8_0?t::op::matmul_quantized:t::op::matmul_f32_t;
        p.code.push_back({code,2,0,1});
        std::vector<t::cuda_binding> bindings{{1,input,cols*4,false},{2,weight,bytes,false},{3,output,rows*4,true}};
        t::cuda_executor exec(ctx);t::execution_options opts;opts.graph=true;
        t::cuda_executor::prepared_graph prepared;
        for(unsigned i=0;i<repeats;++i){
            t::cuda_stats stats{};
            if(!prepared.ready()||!exec.replay(mem,prepared,stats))
                stats=exec.execute(mem,p,bindings,t::cuda_route::compiled,true,opts,nullptr,&prepared);
            if(stats.payload_h2d||stats.payload_d2h)throw std::runtime_error("projection payload transfer");
            if(!i||i+1==repeats){
                mem.download(output,y.data(),rows*4);
                for(size_t j=0;j<y.size();++j)
                    if(!std::isfinite(y[j])||!std::isfinite(expected[j])||std::abs(y[j]-expected[j])>0.003f*(1+std::abs(expected[j])))
                        throw std::runtime_error("native checkpoint projection numerical mismatch");
            }
            std::cout<<"audio_range_projection format="<<format<<" iteration="<<i+1<<" kernel_ms="<<stats.kernel_ms
                     <<" prepared_hit="<<stats.prepared_hits<<" payload_h2d=0 payload_d2h=0\n";
        }
        std::cout<<"audio_range_projection_validated=yes format="<<format<<" rows="<<rows<<" cols="<<cols
                 <<" weight_bytes="<<bytes<<" physical_read="<<loader.physical_read<<" unbuffered="<<loader.unbuffered
                 <<" staged_dma_bytes="<<loader.uploaded<<" load_ms="<<load_ms<<"\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
