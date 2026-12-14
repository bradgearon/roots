#include "residency-policy.h"
#include <iostream>
using namespace roots::rax2::policy;
static void need(bool ok){if(!ok)throw std::runtime_error("policy regression");}
int main()try{
    constexpr std::uint64_t one=2230272,total=30ull*128*one;
    auto p=plan(10ull*1024*mib,total,one,unlimited,{unlimited,1500*mib});
    need(p.pool==std::min<std::uint64_t>(total,(10ull*1024-1500)*mib)/one*one);
    auto capped=plan(10ull*1024*mib,total,one,8192*mib,{4096*mib,1500*mib});
    need(capped.pool==4096*mib/one*one);
    need(plan(100*mib,total,one,unlimited,{unlimited,1500*mib}).pool==0);
    need(plan(UINT64_MAX,total,one,unlimited,{0,0}).pool==0);
    need(plan(UINT64_MAX,total,one,unlimited,{unlimited,0}).pool==total);
    need(restrict({4096*mib,1500*mib},{8192*mib,2048*mib}).cap==4096*mib);
    need(restrict({4096*mib,1500*mib},{8192*mib,2048*mib}).floor==2048*mib);
    need(parse_mib("auto",true)==unlimited&&parse_mib("0",false)==0);
    bool invalid=false;try{(void)parse_mib("-1",false);}catch(const std::invalid_argument&){invalid=true;}need(invalid);
    std::uint64_t cases=0;
    for(std::uint64_t free=0;free<16384;free+=73)
        for(std::uint64_t cap=0;cap<8192;cap+=113)
            for(std::uint64_t floor:{0ull,256ull,1500ull,4096ull}){
                const auto r=plan(free*mib,total,one,cap*mib,{unlimited,floor*mib},64*mib);
                need(r.pool%one==0&&r.pool<=total&&r.pool<=cap*mib&&r.pool<=r.available);
                const auto bound=std::min(r.cap,r.available);
                need(bound-r.pool<one);
                ++cases;
            }
    std::cout<<"rax_residency_policy_validated=yes cases="<<cases<<" full_and_zero_pool=yes owner_limits=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
