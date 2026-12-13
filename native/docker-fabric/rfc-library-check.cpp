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
static bool enabled(const char* key){auto* e=std::getenv(key);return e&&std::string_view(e)=="1";}
static bool nonzero_metric(std::string_view text,std::string_view key){
    size_t at=0;
    while((at=text.find(key,at))!=std::string_view::npos){
        at+=key.size();
        if(at<text.size()&&text[at]>='1'&&text[at]<='9')return true;
    }
    return false;
}
static void prepared_fixture(){
    rfc_info info{};ok(rfc_program_info(&info));require(info.return_count==3&&info.parameter_count==1,"prepared fixture ABI");
    rfc_context* raw=nullptr;ok(rfc_context_create(&raw));
    std::unique_ptr<rfc_context,decltype(&rfc_context_destroy)> ctx(raw,rfc_context_destroy);
    uint32_t first=1;ok(rfc_parameter_write(raw,"x",0,&first,4));
    for(uint64_t i=1;i<=3;++i){
        uint64_t result[3]{};uint32_t written=0;rfc_run_report report{};
        ok(rfc_context_run(raw,result,3,&written,&report));
        require(written==3&&report.invocation==i&&result[0]==i+1&&result[1]==1&&result[2]==i+1,"prepared scalar observations");
        auto n=rfc_context_log(raw,nullptr,0);std::vector<char> log(static_cast<size_t>(n));
        require(n&&rfc_context_log(raw,log.data(),n)==n,"prepared log");
        const std::string_view detail(log.data());
        if(enabled("ROOTS_RFC_REQUIRE_PREPARED"))require(detail.find("prepared_plan=yes")!=std::string_view::npos,"prepared fixture route");
        if(enabled("ROOTS_RFC_REQUIRE_INTERPRETED"))require(detail.find("prepared_plan=yes")==std::string_view::npos,"legacy fixture route");
        if(enabled("ROOTS_RFC_REQUIRE_SYNC_READBACK"))require(detail.find("async_scalar_readback=yes")==std::string_view::npos,"legacy scalar retrieval");
        if(enabled("ROOTS_RFC_REQUIRE_ASYNC_READBACK")){
            require(detail.find("async_scalar_readback=yes")!=std::string_view::npos,"async scalar route");
            require(detail.find("scalar_readback_bytes=16")!=std::string_view::npos,"two noncontiguous scalar slots");
        }
        if(enabled("ROOTS_RFC_REQUIRE_HOST_VALIDATION")&&i>1)
            require(detail.find("host_validation_hit=yes")!=std::string_view::npos,"prepared GPU validation cache");
        std::cout<<detail;
    }
    // After a failed assertion, no result buffer may be published; future
    // calls on the possibly modified context must fail closed.
    first=99;ok(rfc_parameter_write(raw,"x",0,&first,4));
    uint64_t result[3]={11,22,33};uint32_t written=777;
    require(rfc_context_run(raw,result,3,&written,nullptr)==RFC_FAILED,"expected assertion failure");
    require(written==0&&result[0]==11&&result[1]==22&&result[2]==33,"failed assertion published results");
    require(rfc_context_run(raw,result,3,&written,nullptr)==RFC_POISONED,"failed context must be poisoned");
    std::cout<<"prepared multi-result and poison contract passed\n";
}
int main(int argc,char** argv){
    try{
        require(argc==2||argc==3,"usage: rfc-library-check graph|resident [iterations] or prepared");
        if(argc==2&&std::string_view(argv[1])=="prepared"){prepared_fixture();return 0;}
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
        double cold=0;size_t replay_hits=0,descriptor_hits=0,cpu_hits=0,avx2_hits=0,direct_hits=0,fusion_hits=0,prepared_hits=0,async_hits=0,host_validation_hits=0;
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
            if(nonzero_metric(detail,"cpu_direct_bytes="))++direct_hits;
            if(detail.find("prepared_plan=yes")!=std::string_view::npos)++prepared_hits;
            if(detail.find("async_scalar_readback=yes")!=std::string_view::npos)++async_hits;
            if(detail.find("host_validation_hit=yes")!=std::string_view::npos)++host_validation_hits;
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
        if(enabled("ROOTS_RFC_REQUIRE_FUSION"))require(fusion_hits==iterations,"expected fused affine reduction on every call");
        if(enabled("ROOTS_RFC_REQUIRE_UNFUSED"))require(!fusion_hits,"expected unfused execution");
        if(enabled("ROOTS_RFC_REQUIRE_AVX2"))require(avx2_hits==iterations,"expected AVX2 on every call");
        if(enabled("ROOTS_RFC_REQUIRE_PREPARED"))require(prepared_hits==iterations,"expected prepared plan every call");
        if(enabled("ROOTS_RFC_REQUIRE_INTERPRETED"))require(!prepared_hits,"expected legacy interpreter");
        if(enabled("ROOTS_RFC_REQUIRE_ASYNC_READBACK"))require(async_hits==iterations,"expected integrated readback every call");
        if(enabled("ROOTS_RFC_REQUIRE_SYNC_READBACK"))require(!async_hits,"expected separate readback");
        if(enabled("ROOTS_RFC_REQUIRE_HOST_VALIDATION"))require(host_validation_hits==iterations-1,"expected cached GPU host validation");
        std::cout<<std::setprecision(9)<<"benchmark iterations="<<iterations<<" cold_ms="<<cold
                 <<" warm_median_ms="<<median<<" warm_p95_ms="<<p95<<" warm_min_ms="<<warm.front()
                 <<" graph_replay_hits="<<replay_hits<<" descriptor_cache_hits="<<descriptor_hits<<" cpu_native_hits="<<cpu_hits<<" cpu_avx2_hits="<<avx2_hits
                 <<" cpu_direct_hits="<<direct_hits<<" affine_reduce_hits="<<fusion_hits
                 <<" prepared_plan_hits="<<prepared_hits<<" async_readback_hits="<<async_hits<<" host_validation_hits="<<host_validation_hits
                 <<" validated=yes\n";
        std::cout<<"library qualification passed\n";return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
