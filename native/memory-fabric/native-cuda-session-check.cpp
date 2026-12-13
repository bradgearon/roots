#include "native-cuda-resident-session.h"
#include <iostream>
#include <iomanip>
using namespace roots::memory;
#define CHECK(x) do{if(!(x))throw std::runtime_error(#x);}while(false)
int main(int argc,char** argv){
    int devices=0;if(cuInit(0)!=CUDA_SUCCESS||cuDeviceGetCount(&devices)!=CUDA_SUCCESS||!devices)return 77;
    try{
        const bytes mib=argc==2?std::stoull(argv[1]):16;
        if(argc>2||!mib||mib>512)throw std::invalid_argument("region MiB 1..512");
        const bytes n=mib*1024*1024,words=n/4;
        auto ctx=std::make_shared<native_cuda_context>();
        native_cuda_resident_session runtime(ctx,n,3,3);
        unsigned loads=0;
        auto add=[&](const char* key,const char* version,uint32_t value){
            runtime.register_region(key,version,0,[&](fabric& f,const std::string& hw,bytes,bytes length){
                auto a=f.allocate(hw,length);
                try{f.with_allocation(a,length,[&](allocation& p,bytes o,bytes k){
                    auto* data=static_cast<uint32_t*>(p.mapped_write(o,k));if(!data)throw std::runtime_error("pinned mapping");
                    std::fill(data,data+host_size(k/4),value);p.finish_mapped_write();
                });++loads;return a;}catch(...){f.release(a);throw;}
            });
        };
        add("a","v1",11);add("b","v1",22);add("c","v1",33);
        const std::vector<std::string> keys{"a","b","a","c","a","b","a","c"};
        constexpr unsigned rounds=16;
        std::vector<uint64_t> expected{11,22,11,33,11,22,11,33};
        for(auto& x:expected)x*=words*rounds;
        // Warm JIT and allocations, then test explicit trim and repeated
        // requests. Cold here means device-empty, not a storage cold start.
        CHECK(runtime.sum(keys,rounds).sums==expected);
        for(unsigned trial=0;trial<3;++trial){
            runtime.trim_device();CHECK(runtime.stats().device_bytes==0);
            auto cold=runtime.sum(keys,rounds);auto hot=runtime.sum(keys,rounds);
            CHECK(cold.sums==expected&&hot.sums==expected);
            CHECK(cold.promoted==3*n&&cold.cache_hits==5&&hot.promoted==0&&hot.cache_hits==8);
            CHECK(loads==3&&runtime.stats().ram_bytes==3*n&&runtime.stats().resident_slots==3);
            std::cout<<std::fixed<<std::setprecision(4)<<"trial="<<trial+1<<" region_mib="<<mib
                     <<" cold_promoted_bytes="<<cold.promoted<<" hot_promoted_bytes="<<hot.promoted
                     <<" cold_wall_ms="<<cold.wall_ms<<" hot_wall_ms="<<hot.wall_ms
                     <<" cold_plan_ms="<<cold.plan_ms<<" hot_plan_ms="<<hot.plan_ms
                     <<" hot_hits="<<hot.cache_hits<<" source_loads="<<loads<<" validated=yes\n";
        }
        runtime.invalidate("v1");CHECK(runtime.stats().ram_bytes==0&&runtime.stats().resident_slots==0);
        bool rejected=false;try{runtime.sum({"a"});}catch(const std::out_of_range&){rejected=true;}CHECK(rejected);
        add("a","v2",44);
        auto fresh=runtime.sum({"a"});CHECK(fresh.sums==std::vector<uint64_t>{44*words}&&fresh.promoted==n);
        CHECK(loads==4);
        std::cout<<"cross_request_residency_validated=yes version_invalidation_validated=yes backend=cuda-driver\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
