#include "../apps/cli/posix-rax.h"
#include <fstream>
#include <iostream>
namespace r=roots_posix;
int main(int argc,char** argv)try{
    if(argc==2&&std::string(argv[1])=="--fixture"){
        std::cout<<"rax_api_ready token_streaming=yes context_capacity=8192"<<std::endl;
        std::string line;
        while(std::getline(std::cin,line)){
            if(line=="quit")return 0;
            if(line=="status"){std::cout<<"rax_api_status kv_owner=rax_vmm"<<std::endl;continue;}
            if(line=="stream_chat 8 "+r::hex("say \"hello\"")){
                std::cout<<"rax_api_delta content_hex="<<r::hex("hello")<<std::endl;
                std::cout<<"rax_api_result content_hex="<<r::hex("hello")<<" generated=1 tokens_per_second=80"<<std::endl;
            }else std::cout<<"rax_api_error code=invalid_request"<<std::endl;
        }return 0;
    }
    std::signal(SIGPIPE,SIG_IGN);
    r::Child host({std::filesystem::read_symlink("/proc/self/exe").string(),"--fixture"});
    auto ready=host.receive("rax_api_ready",false);
    if(r::get(ready,"context_capacity")!="8192")throw std::runtime_error("readiness");
    host.send("status");
    if(r::get(host.receive("rax_api_status",false),"kv_owner")!="rax_vmm")throw std::runtime_error("status");
    for(int i=0;i<2;++i){
        host.send("stream_chat 8 "+r::hex("say \"hello\""));
        auto result=host.receive("rax_api_result",false,true);
        if(r::unhex(r::get(result,"content_hex"))!="hello")throw std::runtime_error("stream result");
    }
    host.send("invalid");
    bool rejected=false;try{host.receive("rax_api_result",false);}catch(const std::runtime_error&){rejected=true;}
    if(!rejected||host.finish())throw std::runtime_error("protocol retirement");
    std::cout<<"\nroots_sdk_posix_transport=yes\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
