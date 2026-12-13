#include "rfc-library.h"
#include <iostream>
#include <vector>
#include <string>
#include <stdexcept>
#include <memory>
static void require(bool v,const char* why){if(!v)throw std::runtime_error(why);}
static void ok(int32_t status){
    if(status){char err[1024]{};rfc_last_error(err,sizeof(err));throw std::runtime_error(err);}
}
int main(int argc,char** argv){
    try{
        require(argc==2,"expected graph or resident mode");
        const bool resident=std::string(argv[1])=="resident";
        rfc_info info{};ok(rfc_program_info(&info));require(info.abi_version==1,"ABI");
        require(info.parameter_count==(resident?1u:0u),"parameter count");
        require(info.return_count==(resident?1u:2u),"return count");
        rfc_context* raw=nullptr;ok(rfc_context_create(&raw));
        std::unique_ptr<rfc_context,decltype(&rfc_context_destroy)> ctx(raw,rfc_context_destroy);
        uint32_t written=0;
        require(rfc_context_run(raw,nullptr,0,&written,nullptr)==RFC_BUFFER_SMALL&&written==info.return_count,"small result buffer");
        if(resident){
            uint64_t size=0;ok(rfc_parameter_size(raw,"x",&size));require(size==1048576,"parameter size");
            uint32_t x=5,zero=1;ok(rfc_parameter_read(raw,"x",4,&zero,4));require(zero==0,"zero initialization");
            ok(rfc_parameter_write(raw,"x",0,&x,4));
            require(rfc_parameter_write(raw,"x",size,&x,4)==RFC_INVALID,"bounds");
        }
        std::vector<uint64_t> results(info.return_count);
        for(uint64_t i=1;i<=3;++i){
            rfc_run_report report{};ok(rfc_context_run(raw,results.data(),info.return_count,&written,&report));
            require(written==info.return_count&&report.invocation==i,"invocation");
            require(report.retained_bytes==(resident?1048576u:0u),"retained bytes");
            if(resident){
                const uint64_t base=(uint64_t(1)<<i)*7-7;
                const uint64_t first=base+(uint64_t(1)<<i)*5;
                require(results[0]==base*(262144-1)+first,"resident result");
                uint32_t x=0;ok(rfc_parameter_read(raw,"x",0,&x,4));require(x==first,"resident mutation");
            }else require(results[0]==10485774&&results[1]==10485794,"graph result");
            auto n=rfc_context_log(raw,nullptr,0);std::vector<char> log(static_cast<size_t>(n));
            require(n&&rfc_context_log(raw,log.data(),n)==n,"log copy");
            std::cout<<"invocation="<<i<<" elapsed_ms="<<report.elapsed_ms<<" retained_bytes="<<report.retained_bytes<<'\n'<<log.data();
        }
        std::cout<<"library qualification passed\n";return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
