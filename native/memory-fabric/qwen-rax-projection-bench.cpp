// Compare RAX2 against the SAME compiled tensor graph used by Qwen,
// with original full-sized Q8_0 matrices, no requantization of weights.
// Timing uses CUDA events and synchronous graph replay for both routes.
#include "tensor-cuda-executor.h"
#include "rax-runtime.h"
#include <cuda_runtime_api.h>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <random>
#include <chrono>
using namespace roots::memory;
namespace t=compute::tensor;
namespace rt=roots::rax2::runtime;
static void need(bool b,const char* msg){if(!b)throw std::runtime_error(msg);}
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
using clock_type=std::chrono::steady_clock;
struct graph_resources{
    CUstream stream{};CUevent begin{},end{};CUgraph graph{};CUgraphExec exec{};
    graph_resources(){
        native_cuda_check(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING),"RAX stream");
        native_cuda_check(cuEventCreate(&begin,0),"RAX start");
        native_cuda_check(cuEventCreate(&end,0),"RAX stop");
    }
    ~graph_resources(){
        if(stream)cuStreamSynchronize(stream);
        if(exec)cuGraphExecDestroy(exec);if(graph)cuGraphDestroy(graph);
        if(begin)cuEventDestroy(begin);if(end)cuEventDestroy(end);if(stream)cuStreamDestroy(stream);
    }
};
int main(int argc,char** argv)try{
    need(argc==4||argc==5,"usage: roots-qwen-rax-projection-bench raw-q8.bin rows cols [activation.f32]");
    const uint64_t rows=std::stoull(argv[2]),cols=std::stoull(argv[3]);
    need(rows&&cols&&rows<=32768&&cols<=32768&&cols%32==0&&rows*cols<=64ull*1024*1024,"Qwen projection bounds");
    const uint64_t wb=rows*cols/32*34,ab=cols*4,db=rows*4;
    std::vector<unsigned char> weight(host_size(wb));
    std::ifstream in(std::filesystem::u8path(argv[1]),std::ios::binary);
    need(bool(in.read(reinterpret_cast<char*>(weight.data()),weight.size()))&&in.peek()==EOF,"Q8 fixture length");
    auto ctx=std::make_shared<native_cuda_context>();fabric mem;
    mem.add_device("gpu",std::make_shared<native_cuda_provider>(ctx,false),wb+ab+db+32*1024*1024);
    auto x=mem.allocate("gpu",ab),w=mem.allocate("gpu",wb),y=mem.allocate("gpu",db);
    mem.upload(w,weight.data(),weight.size());
    t::program p{{{{1,0,ab},t::dtype::f32,2,{1,cols,0,0}},{{2,0,wb},t::dtype::q8_0,2,{rows,cols,0,0}},{{3,0,db},t::dtype::f32,2,{1,rows,0,0}}},
        {{t::op::matmul_quantized,2,0,1}},t::max_program_work};
    std::vector<t::cuda_binding> bindings{{1,x,ab,false},{2,w,wb,false},{3,y,db,true}};
    t::cuda_executor baseline(ctx);t::execution_options opts;opts.graph=true;
    t::cuda_executor::prepared_graph ticket;
    std::vector<std::vector<float>> inputs;
    if(argc==5){
        std::ifstream f(std::filesystem::u8path(argv[4]),std::ios::binary);
        const auto n=std::filesystem::file_size(std::filesystem::u8path(argv[4]));
        need(n%ab==0&&n/ab>=3&&n/ab<=128,"activation fixture bounds");
        for(size_t i=0;i<n/ab;++i){inputs.emplace_back(cols);need(bool(f.read(reinterpret_cast<char*>(inputs.back().data()),ab)),"activation read");}
    }else{
        std::mt19937 rng(5080);for(unsigned i=0;i<8;++i){inputs.emplace_back(cols);for(float& v:inputs.back())v=float(int(rng()%4097)-2048)/1024;}
    }
    for(auto& v:inputs)for(float z:v)need(std::isfinite(z),"nonfinite activation");
    mem.upload(x,inputs[0].data(),ab);
    baseline.execute(mem,p,bindings,t::cuda_route::compiled,true,opts,nullptr,&ticket);
    t::cuda_stats st;need(ticket.ready()&&baseline.replay(mem,ticket,st),"native Q8 graph");
    std::vector<std::vector<float>> references;
    double base_ms=0,base_wall=0;constexpr unsigned reps=30;
    for(auto& input:inputs){
        mem.upload(x,input.data(),ab);
        need(baseline.replay(mem,ticket,st),"native Q8 replay");
        references.emplace_back(rows);mem.download(y,references.back().data(),db);
        for(unsigned i=0;i<reps;++i){need(baseline.replay(mem,ticket,st),"native Q8 replay");base_ms+=st.kernel_ms;base_wall+=st.wall_ms;}
    }
    base_ms/=inputs.size()*reps;base_wall/=inputs.size()*reps;
    for(auto route:{rt::Route::fp32,rt::Route::digit8,rt::Route::digit8_residual,rt::Route::q8_1_compat,rt::Route::q8_1_ordered}){
        rt::Plan plan;need(rt::prepare(plan,8,uint32_t(rows),uint32_t(cols),1,route),"RAX plan");
        need(plan.weight_bytes==wb,"RAX weight coverage");
        auto scratch=mem.allocate("gpu",std::max<size_t>(1,plan.workspace_bytes));
        std::vector<fabric::native_binding> ranges{{x,ab,false},{w,wb,false},{y,db,true},{scratch,std::max<size_t>(1,plan.workspace_bytes),true}};
        double gpu_ms=0,wall_ms=0,error=0;
        mem.with_allocations(ranges,[&](const std::vector<fabric::native_span>& spans){
            native_cuda_context::scope scope(*ctx);
            auto ptr=[&](size_t i){auto* b=dynamic_cast<native_cuda_buffer*>(spans.at(i).data);need(b&&b->context()==ctx.get(),"RAX device span");return b->native_range(spans[i].offset,spans[i].length);};
            auto xp=ptr(0),wp=ptr(1),yp=ptr(2),sp=ptr(3);
            graph_resources g;
            auto submit=[&]{ck(rt::submit(plan,0,reinterpret_cast<void*>(wp),wb,reinterpret_cast<const float*>(xp),ab,
                reinterpret_cast<float*>(yp),db,reinterpret_cast<void*>(sp),plan.workspace_bytes,reinterpret_cast<cudaStream_t>(g.stream)));};
            submit();native_cuda_check(cuStreamSynchronize(g.stream),"RAX warm");
            native_cuda_check(cuStreamBeginCapture(g.stream,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),"RAX capture");
            submit();native_cuda_check(cuStreamEndCapture(g.stream,&g.graph),"RAX capture end");
            native_cuda_check(cuGraphInstantiate(&g.exec,g.graph,0),"RAX instantiate");
            std::vector<float> actual(rows);
            for(size_t j=0;j<inputs.size();++j){
                native_cuda_check(cuMemcpyHtoD(xp,inputs[j].data(),ab),"RAX activation");
                native_cuda_check(cuGraphLaunch(g.exec,g.stream),"RAX graph warm");
                native_cuda_check(cuStreamSynchronize(g.stream),"RAX warm retirement");
                native_cuda_check(cuMemcpyDtoH(actual.data(),yp,db),"RAX output");
                double se=0,ss=0;
                for(size_t i=0;i<rows;++i){need(std::isfinite(actual[i])&&std::isfinite(references[j][i]),"nonfinite projection");double d=double(actual[i])-references[j][i];se+=d*d;ss+=double(references[j][i])*references[j][i];}
                error=std::max(error,std::sqrt(se/std::max(1e-30,ss)));
                for(unsigned i=0;i<reps;++i){
                    auto begin=clock_type::now();
                    native_cuda_check(cuEventRecord(g.begin,g.stream),"RAX timing start");
                    native_cuda_check(cuGraphLaunch(g.exec,g.stream),"RAX graph");
                    native_cuda_check(cuEventRecord(g.end,g.stream),"RAX timing end");
                    native_cuda_check(cuEventSynchronize(g.end),"RAX timing retire");
                    float ms=0;native_cuda_check(cuEventElapsedTime(&ms,g.begin,g.end),"RAX timing");
                    gpu_ms+=ms;wall_ms+=std::chrono::duration<double,std::milli>(clock_type::now()-begin).count();
                }
            }
        });
        gpu_ms/=inputs.size()*reps;wall_ms/=inputs.size()*reps;
        const char* name=route==rt::Route::fp32?"fp32":route==rt::Route::digit8?"digit8":route==rt::Route::digit8_residual?"digit8_residual":route==rt::Route::q8_1_compat?"q8_1_compat":"q8_1_ordered";
        const double tol=route==rt::Route::fp32?2e-5:0.005;
        std::cout<<std::setprecision(8)<<"qwen_rax_native_comparison=yes rows="<<rows<<" cols="<<cols<<" route="<<name
                 <<" native_ms="<<base_ms<<" rax_ms="<<gpu_ms<<" speedup="<<base_ms/std::max(gpu_ms,1e-12)
                 <<" native_wall_ms="<<base_wall<<" rax_wall_ms="<<wall_ms<<" max_output_nrmse="<<error
                 <<" weight_bytes="<<wb<<" scratch_bytes="<<plan.workspace_bytes<<" samples="<<inputs.size()
                 <<" synthetic_activations="<<(argc==5?"no":"yes")
                 <<" candidate="<<(error<=tol&&gpu_ms<base_ms*.95&&wall_ms<base_wall?"yes":"no")
                 <<" live_route=not_enabled\n";
        mem.release(scratch);
    }
    return 0;
}catch(const std::exception& e){std::cerr<<"qwen-rax-native: "<<e.what()<<"\n";return 1;}
