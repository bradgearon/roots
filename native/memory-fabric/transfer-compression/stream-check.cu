#include "resident-transfer.cuh"
#include "fixture.h"
#include <iostream>
using namespace roots::memory::compression;
int main()try{
    int devices=0;
    const auto status=cudaGetDeviceCount(&devices);
    if(status==cudaErrorNoDevice||status==cudaErrorInsufficientDriver||(!devices&&status==cudaSuccess))return 77;
    gpu::check(status,"device discovery");
    if(std::getenv("ROOTS_RCP_REQUIRE_5080")){
        int selected=-1;
        for(int i=0;i<devices;++i){
            cudaDeviceProp p{};gpu::check(cudaGetDeviceProperties(&p,i),"device properties");
            if(std::string(p.name).find("RTX 5080")!=std::string::npos&&p.major==12&&p.minor==0){selected=i;break;}
        }
        require(selected>=0,"RTX 5080 SM120 not found");
        gpu::check(cudaSetDevice(selected),"select RTX 5080");
    }
    cudaStream_t stream=nullptr;
    gpu::check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"stream");
    struct guard{cudaStream_t s;~guard(){(void)cudaStreamDestroy(s);}} lifetime{stream};
    {
        const auto a=fixture(4097),b=fixture(4096,true),c=fixture(257);
        resident_transfer object(stream,8192,512,65536);
        object.append(a.data(),word(a.size()));object.append(b.data(),word(b.size()));object.append(c.data(),word(c.size()));
        require(object.metrics().packed_chunks==2&&object.metrics().raw_chunks==1,"mixed segment modes");
        std::vector<word> expected=a;expected.insert(expected.end(),b.begin(),b.end());expected.insert(expected.end(),c.begin(),c.end());
        std::vector<word> result(expected.size());
        object.read(0,result.data(),result.size());
        require(result==expected,"stream whole object parity");
        result.resize(4350);
        object.read(4000,result.data(),result.size());
        require(result==std::vector<word>(expected.begin()+4000,expected.begin()+8350),"stream partial cross-chunk parity");
        bool rejected=false;try{object.read(object.words(),result.data(),1);}catch(const std::invalid_argument&){rejected=true;}
        require(rejected,"stream invalid range");
        resident_transfer limited(stream,8192,512,128);
        const std::vector<word> constant(256,42);
        limited.append(constant.data(),256);
        rejected=false;try{limited.append(b.data(),word(b.size()));}catch(const std::length_error&){rejected=true;}
        require(rejected&&limited.words()==256&&limited.metrics().resident_bytes==16,"budget rejection publication");
        result.resize(256);limited.read(0,result.data(),256);require(result==constant,"budget rejection preserves object");
        std::cout<<"stream_range_budget_validation=yes\n";
    }
    constexpr word chunk=16u*1024*1024; // 64 MiB
    constexpr word window=1024u*1024; // 4 MiB
    const auto v=fixture(chunk);
    std::vector<word> got(chunk);
    for(unsigned mib:{64u,256u,1024u}){
        const auto total=std::uint64_t(mib)*1024*1024;
        resident_transfer object(stream,chunk,window,total);
        for(unsigned i=0;i<mib/64;++i)object.append(v.data(),chunk);
        for(unsigned i=0;i<mib/64;++i){
            object.read(std::uint64_t(i)*chunk,got.data(),chunk);
            require(got==v,"stream large bitwise parity");
        }
        const auto& m=object.metrics();
        require(m.logical_bytes==total&&m.h2d_bytes==total&&m.d2h_bytes==total,"stream transfer accounting");
        require(m.resident_bytes<total&&m.raw_chunks==0,"stream compression accounting");
        std::cout<<"stream_mib="<<mib<<" raw_bytes="<<m.logical_bytes<<" resident_bytes="<<m.resident_bytes
                 <<" chunks="<<m.packed_chunks<<" size_d2h_bytes="<<m.size_d2h_bytes
                 <<" h2d_bytes="<<m.h2d_bytes<<" d2h_bytes="<<m.d2h_bytes
                 <<" upload_ms="<<m.upload_ms<<" pack_ms="<<m.pack_ms
                 <<" unpack_ms="<<m.unpack_ms<<" download_ms="<<m.download_ms
                 <<" decode_window_bytes="<<std::uint64_t(window)*4<<" validated=yes\n";
    }
    std::cout<<"RCP1 streaming qualification passed\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
