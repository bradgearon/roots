#include "tensor-cuda-executor.h"
#include <iostream>
#include <random>
using namespace roots::memory;
namespace t=compute::tensor;
int main()try{
    auto ctx=std::make_shared<native_cuda_context>();fabric f;
    f.add_device("gpu",std::make_shared<native_cuda_provider>(ctx,false),16*1024*1024);
    auto logits=f.allocate("gpu",8192),params=f.allocate("gpu",16),result=f.allocate("gpu",4);
    t::program p{{{{1,0,8192},t::dtype::f32,2,{1,2048,0,0}},{{2,0,16},t::dtype::u32,2,{1,4,0,0}},{{3,0,4},t::dtype::f32,2,{1,1,0,0}}},
        {{t::op::predictor_sample,2,0,1}},t::max_program_work};
    std::vector<t::cuda_binding> bindings{{1,logits,8192,false},{2,params,16,false},{3,result,4,true}};
    t::cuda_executor exec(ctx);t::execution_options opts;opts.graph=true;
    t::cuda_executor::prepared_graph graph;
    std::mt19937 rng(5080);std::array<float,2048> values{};std::array<double,2> control{};
    float expected=0,actual=0;size_t cases=0;
    for(unsigned trial=0;trial<64;++trial){
        for(auto& v:values)v=trial%4==0?0.f:float(int(rng()%1024)-512)/64.f;
        if(trial%4==1){values[7]=20;values[19]=20;}
        if(trial==63)values[42]=std::numeric_limits<float>::quiet_NaN();
        control={double(rng())/4294967296.,trial%3==0?0.:trial%3==1?.9:.1};
        std::vector<t::host_binding> host{{1,reinterpret_cast<unsigned char*>(values.data()),8192,false},
            {2,reinterpret_cast<unsigned char*>(control.data()),16,false},{3,reinterpret_cast<unsigned char*>(&expected),4,true}};
        t::execute_reference(p,host);
        f.upload(logits,values.data(),8192);f.upload(params,control.data(),16);
        t::cuda_stats stats;
        if(!exec.replay(f,graph,stats))stats=exec.execute(f,p,bindings,t::cuda_route::compiled,true,opts,nullptr,&graph);
        f.download(result,&actual,4);
        if(actual!=expected)throw std::runtime_error("predictor sample token mismatch case "+std::to_string(trial));
        ++cases;
    }
    std::cout<<"predictor_sample_gpu_contract=yes cases="<<cases<<" greedy=yes sampled=yes stable_ties=yes nonfinite_guard=yes graph_replay=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
