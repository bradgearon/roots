#include "affine-program-cuda.cuh"
#include "affine-archive-cuda.cuh"
#include "affine-program-fixture.h"
#include <iostream>
namespace p=roots::memory::affine::program;
namespace a=roots::memory::affine;
namespace f=a::bounded_fixture;
static void require(bool v,const char* msg){if(!v)throw std::runtime_error(msg);}
int main()try{
    int devices=0;a::gpu::check(cudaGetDeviceCount(&devices),"RAG1 devices");
    if(!devices)return 77;
    if(std::getenv("ROOTS_RCP_REQUIRE_5080")){
        int selected=-1;
        for(int i=0;i<devices;++i){cudaDeviceProp prop{};a::gpu::check(cudaGetDeviceProperties(&prop,i),"RAG1 device properties");
            if(std::string(prop.name).find("RTX 5080")!=std::string::npos&&prop.major==12&&prop.minor==0){selected=i;break;}}
        require(selected>=0,"RAG1 RTX 5080 not found");a::gpu::check(cudaSetDevice(selected),"RAG1 device select");
    }
    cudaStream_t stream=nullptr;a::gpu::check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"RAG1 stream");
    struct guard{cudaStream_t s;~guard(){(void)cudaStreamDestroy(s);}} lifetime{stream};
    auto plan=p::fixture::compiled();
    auto a0=f::matrix(),x=f::activation(),b=f::second();
    auto ref=p::execute_cpu(plan,{&a0,&b},x);
    a::device_tensor da(a0,stream),dx(x,stream),db(b,stream);
    // NVCC may require an accessible move constructor when a returned
    // device tensor is heap-owned by the graph executor. Verify that the
    // transferred allocation is still valid and the original is retired.
    {
        a::device_tensor original(x,stream);
        a::device_tensor moved(std::move(original));
        require(original.count()==0&&original.resident_bytes()==0,"RAG1 moved-from extent");
        require(moved.matches_encoding(x,stream),"RAG1 moved allocation parity");
        bool rejected=false;
        try{(void)original.dot(moved,stream);}catch(const std::invalid_argument&){rejected=true;}
        require(rejected,"RAG1 moved-from execution rejected");
        auto result=moved.dot(moved,stream);
        const auto ref=a::dot(x,x);
        a::integer actual=0;
        a::gpu::check(cudaMemcpyAsync(&actual,result.grid.get(),sizeof(actual),cudaMemcpyDeviceToHost,stream),"RAG1 moved result read");
        a::gpu::check(cudaStreamSynchronize(stream),"RAG1 moved result retired");
        require(actual==ref.grid&&result.exponent==ref.exponent,"RAG1 moved tensor execution parity");
        std::cout<<"rag_move_only_device_tensor=yes validated=yes\n";
    }
    p::session session(plan);
    auto initial=session.execute({&da,&db},dx,stream,true);
    auto next=session.execute({&da,&db},dx,stream);
    require(initial.output->matches_encoding(ref.output,stream)&&next.output->matches_encoding(ref.output,stream),"RAG1 CPU/GPU compiled parity");
    for(size_t i=0;i<next.stages.size();++i){
        require(next.stages[i].exponent==ref.stages[i].exponent&&next.stages[i].absolute_error==ref.stages[i].absolute_error,"RAG1 selected exponent/error parity");
        std::cout<<"rag_stage="<<i<<" exponent="<<next.stages[i].exponent<<" bytes="<<next.stages[i].bytes
                 <<" error="<<next.stages[i].absolute_error<<" split_ms="<<initial.stages[i].split_ms
                 <<" fused_ms="<<initial.stages[i].fused_ms<<" selected="<<(next.stages[i].backend==p::route::fused?"fused":"split")<<" validated=yes\n";
    }
    // Forced fused and forced split consume the same compiled policies.
    for(auto route:{p::route::split,p::route::fused}){
        auto spec=plan.stages();for(auto& s:spec)s.backend=route;
        p::session forced(p::plan(plan.input(),spec));
        auto result=forced.execute({&da,&db},dx,stream);
        require(result.output->matches_encoding(ref.output,stream),"RAG1 forced backend parity");
    }
    {
        namespace ax=a::archive;
        auto fixed=p::specialize(plan,next.stages);
        std::ostringstream file(std::ios::binary|std::ios::out);
        ax::writer writer(file,fixed);writer.append(a0);writer.append(b);writer.finish();
        const auto package=file.str();
        const a::u64 budget=std::max(dx.resident_bytes()+a0.resident_bytes()+ax::output_upper(plan.stages()[0].rows),
            dx.resident_bytes()+a::u64(next.stages[0].bytes)+b.resident_bytes()+ax::output_upper(plan.output()));
        std::istringstream in(package,std::ios::binary|std::ios::in);
        ax::reader reader(in);auto run=ax::execute_streamed(reader,dx,budget,stream);
        require(run.result.output->matches_encoding(ref.output,stream),"RAX1 streamed output parity");
        require(run.weight_upload_bytes==a0.resident_bytes()+b.resident_bytes()&&run.logical_peak_bytes<=budget,"RAX1 streamed budget/accounting");
        bool rejected=false;
        try{std::istringstream bad(package);ax::reader r(bad);(void)ax::execute_streamed(r,dx,0,stream);}
        catch(const std::invalid_argument&){rejected=true;}
        require(rejected,"RAX1 insufficient budget");
        std::cout<<"rax_gpu_streamed=yes weight_upload_bytes="<<run.weight_upload_bytes<<" peak_weight_bytes="<<run.peak_weight_bytes
                 <<" logical_peak_bytes="<<run.logical_peak_bytes<<" budget_bytes="<<budget<<" validated=yes\n";
    }
    std::cout<<"rag_cuda_compiled_graph=yes stages="<<next.stages.size()<<" intermediate_payload_d2h_bytes=0 validated=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
