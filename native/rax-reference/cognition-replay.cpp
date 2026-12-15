// Standalone, observed routed projection replay. No llama model or tokenizer.
#include "rax-runtime.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace rt=roots::rax2::runtime;
static void need(bool b,const char* msg){if(!b)throw std::runtime_error(msg);}
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> static void read(std::istream& in,T* dst,std::size_t n){
    need(n<=512ull*1024*1024/sizeof(T),"read extent");
    need(bool(in.read(reinterpret_cast<char*>(dst),std::streamsize(n*sizeof(T)))),"truncated replay package");
}
template<class T> struct Device {
    T* p=nullptr;std::size_t n;
    explicit Device(std::size_t count):n(count){ck(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
    ~Device(){if(p)cudaFree(p);}
    Device(const Device&)=delete;Device& operator=(const Device&)=delete;
    void upload(const std::vector<T>& data){need(data.size()==n,"upload extent");ck(cudaMemcpy(p,data.data(),n*sizeof(T),cudaMemcpyHostToDevice));}
    std::vector<T> download(){std::vector<T> v(n);ck(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));return v;}
};
struct Stream{cudaStream_t s=nullptr;Stream(){ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));}~Stream(){if(s)cudaStreamDestroy(s);}};
#include "cognition-group.h"
int main(int argc,char** argv)try{
    if(argc==5&&std::string(argv[1])=="--group")
        return cognition_group::run(argv[2],argv[3],argv[4]);
    static_assert(std::endian::native==std::endian::little);
    const bool invoke=argc==5&&std::string(argv[2])=="--invoke";
    need(invoke||argc==2||argc==3,
         "usage: rax-cognition-replay package.rxc [full-output.f32] | package.rxc --invoke inputs.bin output.f32 | --group manifest inputs.bin output.f32");
    const std::filesystem::path source(argv[1]);
    const auto bytes=std::filesystem::file_size(source);
    std::ifstream in(source,std::ios::binary);need(bool(in),"open replay package");
    char magic[8];read(in,magic,8);
    const bool dense=std::string(magic,8)=="RAXCG002";
    const bool extended=std::string(magic,8)=="RAXCG003";
    need(dense||extended||std::string(magic,8)=="RAXCG001","replay magic");
    std::array<std::uint32_t,9> h{};read(in,h.data(),h.size());
    const auto [type,rows,cols,experts,slots,route,width,count,cases]=h;
    std::uint32_t vectors=1;if(extended)read(in,&vectors,1);
    need(vectors==1||vectors==slots,"routed input vector count");
    need(rows&&rows<=(dense?262144u:65536u)&&cols&&cols<=65536&&
        experts&&experts<=1024&&slots&&slots<=32&&slots<=experts&&width&&width<=rows&&(width==16||width==rows)&&
        count&&count<=experts&&cases&&cases<=4096,"unsupported replay geometry");
    rt::RoutedPlan p{};
    if(dense){
        need(experts==1&&slots==1&&count==1&&route>=3&&route<=6&&
            rt::prepare(p.matrix,type,rows,cols,1,rt::Route(route)),"prepare recorded dense RAX route");
        p.slots=1;p.input_vectors=1;p.input_bytes=std::size_t(cols)*4;p.output_bytes=std::size_t(rows)*4;
        p.id_bytes=4;p.status_bytes=4;p.workspace_bytes=p.matrix.workspace_bytes;
    }else need(rt::prepare_routed(p,type,rows,cols,experts,slots,vectors,rt::Route(route)),"prepare recorded routed RAX route");
    need(p.matrix.expert_bytes*std::uint64_t(count)<=512ull*1024*1024,"weight budget");
    const auto fixtures=std::uint64_t(cases)*(p.id_bytes+p.input_bytes+4ull*slots*width);
    need(fixtures<=512ull*1024*1024,"fixture budget");
    const auto expected=(extended?48ull:44ull)+count*(4ull+p.matrix.expert_bytes)+fixtures;
    need(expected==bytes,"replay file extent");
    ck(cudaSetDevice(0));
    std::vector<rt::ExpertRegion> regions(experts);
    std::vector<std::unique_ptr<Device<std::uint8_t>>> weights;
    std::vector<std::uint8_t> raw(p.matrix.expert_bytes);
    for(unsigned i=0;i<count;++i){
        std::uint32_t id;read(in,&id,1);need(id<experts&&!regions[id].address,"invalid/duplicate expert binding");
        read(in,raw.data(),raw.size());
        auto dev=std::make_unique<Device<std::uint8_t>>(raw.size());dev->upload(raw);
        regions[id]={std::uint64_t(reinterpret_cast<std::uintptr_t>(dev->p)),raw.size()};
        weights.push_back(std::move(dev));
    }
    Device<rt::ExpertRegion> table(experts);table.upload(regions);
    Device<float> x(p.input_bytes/sizeof(float)),y(std::size_t(rows)*slots);
    Device<std::int32_t> ids(slots);Device<std::uint32_t> status(slots);
    Device<std::uint8_t> work(p.workspace_bytes);Stream stream;
    std::ifstream supplied;
    std::uint64_t trials=cases;
    if(invoke){
        const std::filesystem::path path(argv[3]);
        const auto input_size=std::filesystem::file_size(path);
        const auto record=p.id_bytes+p.input_bytes;
        need(record&&input_size&&input_size%record==0,"invocation input extent");
        trials=input_size/record;
        need(trials<=4096&&trials*p.output_bytes<=512ull*1024*1024,"invocation budget");
        supplied.open(path,std::ios::binary);need(bool(supplied),"open invocation inputs");
    }
    std::ofstream full;
    if(invoke||argc==3){
        const std::filesystem::path destination(argv[invoke?4:2]);
        need(!std::filesystem::exists(destination),"full-output destination exists");
        full.open(destination,std::ios::binary);need(bool(full),"open full output");
    }
    std::vector<float> input(p.input_bytes/sizeof(float)),oracle(std::size_t(width)*slots);
    std::vector<std::int32_t> selected(slots);
    std::size_t exact=0,total=0,native=0;
    float max_abs=0;
    for(unsigned trial=0;trial<trials;++trial){
        auto& source_stream=invoke?static_cast<std::istream&>(supplied):static_cast<std::istream&>(in);
        read(source_stream,selected.data(),selected.size());read(source_stream,input.data(),input.size());
        if(!invoke)read(in,oracle.data(),oracle.size());
        for(auto id:selected)need(id>=0&&unsigned(id)<experts&&regions[id].address,"case references absent weight");
        for(auto v:input)need(std::isfinite(v),"nonfinite input");
        for(auto v:oracle)need(std::isfinite(v),"nonfinite oracle");
        x.upload(input);ids.upload(selected);
        (void)rt::native_cache_take_executable();
        if(dense)ck(rt::submit(p.matrix,0,weights.front()->p,p.matrix.weight_bytes,x.p,p.input_bytes,
            y.p,p.output_bytes,work.p,p.workspace_bytes,stream.s));
        else ck(rt::submit_routed_indirect(p,table.p,table.n*sizeof(rt::ExpertRegion),x.p,p.input_bytes,
            ids.p,p.id_bytes,y.p,p.output_bytes,status.p,p.status_bytes,work.p,p.workspace_bytes,stream.s));
        const auto* key=rt::native_cache_take_executable();
        const std::string executable=key?key:"";
        ck(cudaStreamSynchronize(stream.s));
        if(!dense)for(auto s:status.download())need(s==0,"replay expert status");
        auto got=y.download();
        for(auto v:got)need(std::isfinite(v),"nonfinite replay output");
        unsigned matched=0;
        if(!invoke)for(unsigned j=0;j<slots;++j)for(unsigned k=0;k<width;++k){
            const float a=got[std::size_t(j)*rows+k],b=oracle[std::size_t(j)*width+k];
            matched+=std::bit_cast<std::uint32_t>(a)==std::bit_cast<std::uint32_t>(b);
            max_abs=std::max(max_abs,std::fabs(a-b));
        }
        native+=!executable.empty();
        if(!invoke){
            total+=oracle.size();exact+=matched;
            std::cout<<"rax_cognition_replay_case="<<trial<<" exact="<<matched<<"/"<<oracle.size()
                <<" executable="<<(executable.empty()?"static":executable)<<std::endl;
        }else std::cout<<"rax_cognition_invoke_case="<<trial<<" executable="
                <<(executable.empty()?"static":executable)<<std::endl;
        if(full.is_open()){
            full.write(reinterpret_cast<const char*>(got.data()),std::streamsize(got.size()*sizeof(float)));
            need(bool(full),"full output write");
        }
    }
    if(full.is_open()){full.flush();need(bool(full),"full output flush");}
    if(invoke){
        std::cout<<"rax_cognition_projection_invoke=yes cases="<<trials<<" native_calls="<<native
            <<" output_bytes="<<trials*p.output_bytes<<" model_loaded=no"<<std::endl;
        return 0;
    }
    std::cout<<"rax_cognition_projection_replay="<<(exact==total?"yes":"no")<<" cases="<<cases
        <<" exact_samples="<<exact<<"/"<<total<<" max_abs="<<max_abs<<" native_calls="<<native
        <<" weight_bytes="<<std::uint64_t(count)*p.matrix.expert_bytes
        <<" original_tensor_bytes="<<std::uint64_t(experts)*p.matrix.expert_bytes
        <<" full_output_oracle="<<(width==rows?"yes":"no")
        <<" input_vectors="<<vectors<<" execution_kind="<<(dense?"dense":"routed")
        <<" model_loaded=no admitted_cognitive_programs=0"<<std::endl;
    return exact==total?0:1;
}catch(const std::exception& e){std::cerr<<"rax_cognition_replay_error="<<e.what()<<std::endl;return 1;}
