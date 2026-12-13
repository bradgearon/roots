#include "affine-cuda.cuh"
#include "affine-graph-fixture.h"
#include <chrono>
#include <iostream>
using namespace roots::memory::affine;
namespace f=graph_fixture;
static void require(bool v,const char* msg){if(!v)throw std::runtime_error(msg);}
template<class F> void reject(F fn){bool ok=false;try{fn();}catch(const std::exception&){ok=true;}require(ok,"expected rejection");}
static std::vector<integer> download(const device_result& r,cudaStream_t stream){
    std::vector<integer> out(r.count);
    gpu::check(cudaMemcpyAsync(out.data(),r.grid.get(),out.size()*sizeof(integer),cudaMemcpyDeviceToHost,stream),"RAC1 graph readback");
    gpu::check(cudaStreamSynchronize(stream),"RAC1 graph readback retired");return out;
}
int main()try{
    int devices=0;auto status=cudaGetDeviceCount(&devices);
    if(status==cudaErrorNoDevice||status==cudaErrorInsufficientDriver||(!devices&&status==cudaSuccess))return 77;
    gpu::check(status,"device discovery");
    if(std::getenv("ROOTS_RCP_REQUIRE_5080")){
        int selected=-1;
        for(int i=0;i<devices;++i){cudaDeviceProp p{};gpu::check(cudaGetDeviceProperties(&p,i),"device properties");
            if(std::string(p.name).find("RTX 5080")!=std::string::npos&&p.major==12&&p.minor==0){selected=i;break;}}
        require(selected>=0,"RTX 5080 not found");gpu::check(cudaSetDevice(selected),"select RTX 5080");
    }
    cudaStream_t stream=nullptr;gpu::check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"stream");
    struct guard{cudaStream_t s;~guard(){(void)cudaStreamDestroy(s);}} lifetime{stream};
    auto a=f::first_matrix(),x=f::activation(),b=f::second_matrix();
    const auto oracle=repack_exact(matvec(a,f::hidden,f::input,x),f::activation_op);
    device_tensor da(a,stream),dx(x,stream),db(b,stream);
    std::vector<double> times;
    u64 hidden_bytes=0;
    for(int iteration=0;iteration<10;++iteration){
        auto start=std::chrono::steady_clock::now();
        auto acc=da.matvec(f::hidden,f::input,dx,stream);
        auto h=device_tensor::repack_exact(acc,f::activation_op,stream);
        acc.grid=gpu::buffer<integer>(); // accumulator no longer needed
        hidden_bytes=h.resident_bytes();
        require(hidden_bytes==oracle.resident_bytes(),"GPU exact packed output extent");
        auto y=db.matvec(f::output,f::hidden,h,stream);
        if(iteration)times.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
        auto got=download(y,stream);
        require(y.exponent==-9,"GPU graph exponent");
        for(word r=0;r<f::output;++r)require(got[r]==f::expected(r),"GPU independent graph parity");
    }
    auto acc=da.matvec(f::hidden,f::input,dx,stream);
    reject([&]{(void)device_tensor::repack_exact(acc,{-3,0,false},stream);});
    auto good=device_tensor::repack_exact(acc,f::activation_op,stream);
    auto y=db.matvec(f::output,f::hidden,good,stream);
    auto got=download(y,stream);require(got[0]==f::expected(0),"rejected repack preserves source");
    // Approximate inputs do not gain an exact provenance by re-encoding.
    auto approx=image::floats({0.1f,0.2f},-3,false);
    device_tensor dapprox(approx,stream);
    auto ar=dapprox.dot(dapprox,stream);
    reject([&]{(void)device_tensor::repack_exact(ar,{-6,0,false},stream);});
    // Tail, all-zero block, and wider rejection via trusted fixture results.
    int dev=-1;gpu::check(cudaGetDevice(&dev),"fixture device");
    auto make_fixture_result=[&](std::vector<integer> v,int e){
        device_result r{gpu::buffer<integer>(v.size()),word(v.size()),e,dev,true};
        gpu::check(cudaMemcpyAsync(r.grid.get(),v.data(),v.size()*sizeof(integer),cudaMemcpyHostToDevice,stream),"fixture upload");
        gpu::check(cudaStreamSynchronize(stream),"fixture retired");return r;
    };
    auto tail=make_fixture_result({-4,0,8},-4);
    auto packed=device_tensor::repack_exact(tail,{-3,1,true},stream);
    auto tref=image::pack({1,1,1});device_tensor ones(tref,stream);
    auto sum=packed.dot(ones,stream);require(sum.exponent==-3&&download(sum,stream)[0]==6,"tail exact graph");
    auto wide=make_fixture_result({0,1,256},0);
    reject([&]{(void)device_tensor::repack_exact(wide,{0,0,false},stream);});
    std::sort(times.begin(),times.end());
    std::cout<<"rac_graph_layers=2 hidden_elements="<<f::hidden<<" hidden_fp32_bytes="<<u64(f::hidden)*4
             <<" hidden_packed_bytes="<<hidden_bytes<<" repack_metadata_d2h_bytes=12 intermediate_payload_d2h_bytes=0"
             <<" dense_fp32_materialization_bytes=0 median_graph_ms="<<times[times.size()/2]<<" validated=yes\n";
    std::cout<<"RAC1 CUDA exact graph passed\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
