#pragma once
// Explicit, metadata-only compute compilation. No model weights, KV, sampling,
// numerical memo, prompt, or graph is opened. The backend owns executable code.
#include "rax-runtime.h"
#include "connectors/routed-expert-connector.h"
#include "../roots-llama/roots-model-byte-source.h"
#include "gguf.h"
#include <charconv>
#include <chrono>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <string_view>
#include <tuple>
#include <vector>

namespace roots::compute {
namespace rt=roots::rax2::runtime;
namespace routed=roots::rax2::routed_connector;
namespace inventory=roots::rax2::routed_inventory;
struct Request {
    rt::RoutedPlan plan{};
    bool indirect=false,dense=false,stock_glu=false;
};
using Key=std::tuple<unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,bool,bool,bool>;
struct Catalog {
    std::map<Key,Request> requests;
    std::size_t tensors=0,covered=0;
    void add(const rt::RoutedPlan& p,bool indirect,bool dense,bool stock_glu=false){
        const auto& m=p.matrix;
        requests.try_emplace(Key{m.type,m.rows,m.cols,m.experts,p.slots,p.input_vectors,
            unsigned(m.route),indirect,dense,stock_glu},Request{p,indirect,dense,stock_glu});
    }
};
inline Catalog inspect(const gguf_context* meta){
    Catalog out;
    const auto slots=routed::route_slots(meta);
    for(int64_t i=0;i<gguf_get_n_tensors(meta);++i){
        ++out.tensors;
        const auto* ne=gguf_get_tensor_ne(meta,i);
        const auto type=unsigned(gguf_get_tensor_type(meta,i));
        if(!ne||ne[0]<=0||ne[0]>65536||ne[1]<=1||ne[1]>262144||
            ne[2]<=0||ne[2]>rt::max_routed_experts||ne[3]!=1||
            !rt::routed_quant_supported(type))continue;
        const auto rows=unsigned(ne[1]),cols=unsigned(ne[0]),experts=unsigned(ne[2]);
        const bool dense=experts==1;
        const auto role=inventory::role(gguf_get_tensor_name(meta,i));
        if(!dense&&(role==inventory::Role::other||!slots||slots>experts))continue;
        const unsigned active=dense?1:slots;
        const unsigned vectors=dense?1:inventory::vectors(role,slots);
        bool covered=false;
        // The runtime supports ordered arithmetic for all five formats, and
        // two additional shared activation policies for Q4_K/Q5_K. Enumerate
        // legal permutations, not expert IDs or individual weight values.
        for(auto route:{rt::Route::q8_1_ordered,rt::Route::q8_1_shared,rt::Route::q8_1_paired}){
            rt::RoutedPlan p{};
            if(!rt::prepare_routed(p,type,rows,cols,experts,active,vectors,route)||
                p.matrix.weight_bytes!=gguf_get_tensor_size(meta,i))continue;
            covered=true;
            out.add(p,false,dense);
            if(!dense)out.add(p,true,false);
            if(dense&&(type==8||type==14)&&route==rt::Route::q8_1_ordered)
                out.add(p,false,true,true);
        }
        out.covered+=covered;
    }
    return out;
}
inline int command(int argc,char** argv){
    const char* model=nullptr;
    int device=0;
    bool plan_only=false;
    for(int i=2;i<argc;++i){
        const std::string_view arg=argv[i];
        if(arg=="--help"||arg=="-h"){
            std::cout<<"roots-rax-host --compile-compute --model MODEL.gguf|MODEL.rootsmap [--device N] [--plan-only]\n";
            return 0;
        }
        if(arg=="--model"&&i+1<argc&&!model)model=argv[++i];
        else if(arg=="--device"&&i+1<argc){
            const std::string_view s=argv[++i];
            const auto result=std::from_chars(s.data(),s.data()+s.size(),device);
            if(result.ec!=std::errc{}||result.ptr!=s.data()+s.size()||device<0){
                std::cerr<<"roots_compute_error=invalid_device\n";return 2;
            }
        }else if(arg=="--plan-only")plan_only=true;
        else{std::cerr<<"roots_compute_error=invalid_argument "<<arg<<"\n";return 2;}
    }
    if(!model||!*model){std::cerr<<"roots_compute_error=missing_model\n";return 2;}
    std::unique_ptr<gguf_context,decltype(&gguf_free)> meta(
        roots::model_bytes::metadata(model,gguf_init_params{true,nullptr}),gguf_free);
    if(!meta){std::cerr<<"roots_compute_error=metadata\n";return 1;}
    const auto catalog=inspect(meta.get());
    std::cout<<"roots_compute_plan=yes tensors="<<catalog.tensors<<" covered_tensors="<<catalog.covered
        <<" unique_kernels="<<catalog.requests.size()<<" plan_only="<<(plan_only?"yes":"no")<<std::endl;
    if(catalog.requests.empty()){std::cerr<<"roots_compute_error=no_supported_kernels\n";return 1;}
    if(plan_only){
        for(const auto& [key,r]:catalog.requests){
            const auto& p=r.plan;const auto& m=p.matrix;
            std::cout<<"roots_compute_kernel type="<<m.type<<" rows="<<m.rows<<" cols="<<m.cols
                <<" experts="<<m.experts<<" slots="<<p.slots<<" vectors="<<p.input_vectors
                <<" route="<<unsigned(m.route)<<" dense="<<r.dense<<" indirect="<<r.indirect
                <<" stock_glu="<<r.stock_glu<<'\n';
        }
        return 0;
    }
    cudaDeviceProp prop{};
    if(cudaGetDeviceProperties(&prop,device)!=cudaSuccess){
        std::cerr<<"roots_compute_error=cuda_device\n";return 1;
    }
    const auto sm=unsigned(prop.major*10+prop.minor);
    std::cout<<"roots_compute_target=cuda sm="<<sm<<" device="<<device
        <<" name=\""<<prop.name<<"\""<<std::endl;
    std::size_t compiled=0,hits=0,failed=0,done=0;
    const auto started=std::chrono::steady_clock::now();
    for(const auto& [key,r]:catalog.requests){
        const auto& m=r.plan.matrix;
        const auto begin=std::chrono::steady_clock::now();
        std::cout<<"roots_compute_build type="<<m.type<<" rows="<<m.rows<<" cols="<<m.cols
            <<" experts="<<m.experts<<" slots="<<r.plan.slots<<" vectors="<<r.plan.input_vectors
            <<" route="<<unsigned(m.route)<<" dense="<<r.dense<<" indirect="<<r.indirect
            <<" stock_glu="<<r.stock_glu<<std::endl;
        const auto result=rt::compile_compute_kernel(r.plan,r.indirect,r.dense,r.stock_glu,sm);
        if(result==rt::ComputeCompileResult::compiled)++compiled;
        else if(result==rt::ComputeCompileResult::disk_hit)++hits;
        else if(result==rt::ComputeCompileResult::unavailable){
            std::cerr<<"roots_compute_error=compiler_unavailable (enable ROOTS_RAX_NATIVE_EXECUTABLE_CACHE and rebuild numerical runtime)\n";
            return 1;
        }else ++failed;
        std::cout<<"roots_compute_progress completed="<<++done<<" total="<<catalog.requests.size()
            <<" compiled="<<compiled<<" disk_hits="<<hits<<" failed="<<failed
            <<" kernel_ms="<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count()<<std::endl;
    }
    std::cout<<"roots_compute_complete="<<(failed?"partial":"yes")<<" compiled="<<compiled
        <<" disk_hits="<<hits<<" failed="<<failed<<" qualification=not_run"
        <<" numerical_memo=untouched wall_ms="
        <<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count()<<std::endl;
    return failed?1:0;
}
} // namespace roots::compute
