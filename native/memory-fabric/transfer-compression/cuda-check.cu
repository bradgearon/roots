#include "compression-cuda.cuh"
#include "fixture.h"
#include <chrono>
#include <iostream>
using namespace roots::memory::compression;
int main()try{
    int devices=0;const auto status=cudaGetDeviceCount(&devices);
    if(status==cudaErrorNoDevice||status==cudaErrorInsufficientDriver||(!devices&&status==cudaSuccess))return 77;
    gpu::check(status,"device discovery");
    if(std::getenv("ROOTS_RCP_REQUIRE_5080")){
        int selected=-1;
        for(int i=0;i<devices;++i){
            cudaDeviceProp p{};gpu::check(cudaGetDeviceProperties(&p,i),"RCP1 device properties");
            if(std::string(p.name).find("RTX 5080")!=std::string::npos&&p.major==12&&p.minor==0){selected=i;break;}
        }
        require(selected>=0,"RTX 5080 SM120 not found by CUDA");
        gpu::check(cudaSetDevice(selected),"RCP1 select RTX 5080");
    }
    int selected_device=0;gpu::check(cudaGetDevice(&selected_device),"RCP1 selected device");
    cudaDeviceProp device_prop{};gpu::check(cudaGetDeviceProperties(&device_prop,selected_device),"RCP1 selected device properties");
    std::cout<<"device="<<device_prop.name<<" sm="<<device_prop.major<<device_prop.minor<<"\n";
    cudaStream_t stream=nullptr;
    gpu::check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"stream");
    struct guard{cudaStream_t s;~guard(){(void)cudaStreamDestroy(s);}} lifetime{stream};
    for(word n:{1u,256u,257u,1029u,4194307u}){
        auto v=fixture(n);auto ref=execute(pack_u32{n},v);
        gpu::buffer<word> input(n),output(n);
        gpu::check(cudaMemcpyAsync(input.get(),v.data(),size_t(n)*4,cudaMemcpyHostToDevice,stream),"ingress");
        const auto t=std::chrono::steady_clock::now();
        auto x=device_image::execute(pack_u32{n},input.get(),stream);
        const auto pack_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
        if(ref.bytes()>=size_t(n)*4){require(!x,"raw fallback");continue;}
        require(x&&x->bytes()==ref.bytes(),"GPU packed extent");
        input=gpu::buffer<word>(); // prove decode does not retain raw allocation
        const auto d=std::chrono::steady_clock::now();
        x->execute(unpack_u32{0,page_count(n)},output.get(),n,stream);
        const auto unpack_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-d).count();
        std::vector<word> result(n);
        gpu::check(cudaMemcpyAsync(result.data(),output.get(),size_t(n)*4,cudaMemcpyDeviceToHost,stream),"egress");
        gpu::check(cudaStreamSynchronize(stream),"egress retired");
        require(result==v,"full GPU bitwise parity");
        const word last=page_count(n)-1,count=page_length(n,last);
        x->execute(unpack_u32{last,1},output.get(),count,stream);
        result.resize(count);
        gpu::check(cudaMemcpyAsync(result.data(),output.get(),size_t(count)*4,cudaMemcpyDeviceToHost,stream),"page read");
        gpu::check(cudaStreamSynchronize(stream),"page retired");
        require(result==std::vector<word>(v.end()-count,v.end()),"GPU tail parity");
        bool rejected=false;try{x->execute(unpack_u32{last,1},output.get(),count+1,stream);}catch(const std::invalid_argument&){rejected=true;}
        require(rejected,"GPU destination extent rejection");
        std::cout<<"words="<<n<<" raw_bytes="<<std::uint64_t(n)*4<<" resident_bytes="<<x->bytes()
                 <<" size_d2h_bytes=4 codec_payload_host_bytes=0 pack_ms="<<pack_ms<<" unpack_ms="<<unpack_ms<<" validated=yes\n";
    }
    auto v=fixture(4096,true);gpu::buffer<word> raw(v.size());
    gpu::check(cudaMemcpyAsync(raw.get(),v.data(),v.size()*4,cudaMemcpyHostToDevice,stream),"random ingress");
    require(!device_image::execute(pack_u32{word(v.size())},raw.get(),stream),"incompressible rejection");
    std::vector<word> copy(v.size());gpu::check(cudaMemcpyAsync(copy.data(),raw.get(),copy.size()*4,cudaMemcpyDeviceToHost,stream),"raw retention");
    gpu::check(cudaStreamSynchronize(stream),"raw retired");require(copy==v,"source unchanged");
    std::cout<<"RCP1 CUDA validation passed\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
