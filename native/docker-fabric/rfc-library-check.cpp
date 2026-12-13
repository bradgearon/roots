#include "rfc-library.h"
#include <iostream>
#include <vector>
#include <string>
#include <string_view>
#include <stdexcept>
#include <memory>
#include <algorithm>
#include <cstdlib>
#include <iomanip>
static void require(bool v,const char* why){if(!v)throw std::runtime_error(why);}
static void ok(int32_t status){
    if(status){char err[1024]{};rfc_last_error(err,sizeof(err));throw std::runtime_error(err);}
}
int main(int argc,char** argv){
    try{
        require(argc==2||argc==3,"usage: rfc-library-check graph|resident [iterations]");
        const auto iterations=argc==3?std::stoull(argv[2]):3ULL;
        require(iterations>=3&&iterations<=1000000,"iterations must be 3..1000000");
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
        std::vector<double> warm;warm.reserve(static_cast<size_t>(iterations-1));
        uint32_t base=0,first=5;
        double cold=0;size_t replay_hits=0,descriptor_hits=0,cpu_hits=0,avx2_hits=0,direct_hits=0,fusion_hits=0;
        for(uint64_t i=1;i<=iterations;++i){
            rfc_run_report report{};ok(rfc_context_run(raw,results.data(),info.return_count,&written,&report));
            require(written==info.return_count&&report.invocation==i,"invocation");
            require(report.retained_bytes==(resident?1048576u:0u),"retained bytes");
            if(resident){
                base=base*2u+7u;first=first*2u+7u;
                require(results[0]==uint64_t(base)*(262144-1)+first,"resident result");
                if(i<=3||i==iterations){uint32_t x=0;ok(rfc_parameter_read(raw,"x",0,&x,4));require(x==first,"resident mutation");}
            }else require(results[0]==10485774&&results[1]==10485794,"graph result");
            auto n=rfc_context_log(raw,nullptr,0);std::vector<char> log(static_cast<size_t>(n));
            require(n&&rfc_context_log(raw,log.data(),n)==n,"log copy");
            const std::string_view detail(log.data());
            if(detail.find("graph_replay=yes")!=std::string_view::npos)++replay_hits;
            if(detail.find("descriptor_cache_hit=yes")!=std::string_view::npos)++descriptor_hits;
            if(detail.find("cpu_lowering=x64_aot")!=std::string_view::npos)++cpu_hits;
            if(detail.find("cpu_isa=avx2")!=std::string_view::npos)++avx2_hits;
            if(detail.find("cpu_direct_bytes=1048576")!=std::string_view::npos)++direct_hits;
            if(detail.find("affine_reduce_fused=1")!=std::string_view::npos)++fusion_hits;
            if(i==1)cold=report.elapsed_ms;else warm.push_back(report.elapsed_ms);
            if(i<=3||i==iterations)std::cout<<"invocation="<<i<<" elapsed_ms="<<report.elapsed_ms<<" retained_bytes="<<report.retained_bytes<<'\n'<<log.data();
        }
        std::sort(warm.begin(),warm.end());
        const auto median=(warm[(warm.size()-1)/2]+warm[warm.size()/2])/2;
        const auto p95=warm[(warm.size()*95+99)/100-1];
        const auto* required=std::getenv("ROOTS_RFC_REQUIRE_REPLAY");
        if(required&&std::string_view(required)=="1")require(replay_hits==iterations-1,"expected every warm invocation to replay");
        const auto* require_cpu=std::getenv("ROOTS_RFC_REQUIRE_CPU");
        if(require_cpu&&std::string_view(require_cpu)=="1")require(cpu_hits==iterations,"expected native CPU lowering on every invocation");
        auto enabled=[](const char* key){auto* e=std::getenv(key);return e&&std::string_view(e)=="1";};
        if(enabled("ROOTS_RFC_REQUIRE_FUSION"))require(fusion_hits==iterations,"expected fused affine reduction on every call");
        if(enabled("ROOTS_RFC_REQUIRE_UNFUSED"))require(!fusion_hits,"expected unfused execution");
        if(enabled("ROOTS_RFC_REQUIRE_AVX2"))require(avx2_hits==iterations,"expected AVX2 on every call");
        std::cout<<std::setprecision(9)<<"benchmark iterations="<<iterations<<" cold_ms="<<cold
                 <<" warm_median_ms="<<median<<" warm_p95_ms="<<p95<<" warm_min_ms="<<warm.front()
                 <<" graph_replay_hits="<<replay_hits<<" descriptor_cache_hits="<<descriptor_hits<<" cpu_native_hits="<<cpu_hits<<" cpu_avx2_hits="<<avx2_hits
                 <<" cpu_direct_hits="<<direct_hits<<" affine_reduce_hits="<<fusion_hits
                 <<" validated=yes\n";
        std::cout<<"library qualification passed\n";return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
