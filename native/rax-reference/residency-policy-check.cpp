#include "residency-policy.h"
#include <iostream>
#include <numeric>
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
    need(parse_memo_mib("4096")==4096*mib&&parse_memo_mib("131072")==131072*mib);
    need(parse_memo_mib("0")==0);
    for(const auto* bad:{"-1","auto","18446744073709551615",""}){
        bool rejected=false;try{(void)parse_memo_mib(bad);}catch(const std::invalid_argument&){rejected=true;}need(rejected);
    }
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
    // Replay the observed 4 GB -> smaller -> 4 GB feedback loop.
    // A larger post-release sample cannot override the smaller target.
    constexpr std::uint64_t catalog=14ull*128*one;
    auto round=[&](std::uint64_t n){return n/one*one;};
    Plan fresh{catalog,catalog,catalog,1500*mib};
    PoolResize resize;
    auto low=round(2422075392ull);
    Plan pressure{low,low,catalog,1500*mib};
    auto target=resize.decide(catalog,pressure,one,1000,true);
    need(target&&*target<catalog&&*target<=low);
    auto allocated=epoch_pool(fresh,*target,one);
    need(allocated==*target);
    need(!resize.decide(allocated,fresh,one,1001,true));
    resize.settled();
    // A transient zero after release remains zero until the growth
    // cooldown and stable observation interval have both elapsed.
    Plan empty{0,0,catalog,1500*mib};
    need(epoch_pool(empty,*target,one)==0);
    need(!resize.decide(0,fresh,one,2000,false));
    need(!resize.decide(0,fresh,one,61000,false));
    need(!resize.decide(0,fresh,one,65999,false));
    auto grow=resize.decide(0,fresh,one,66000,false);
    need(grow&&*grow==catalog);
    // Repeated cap reductions cannot evict unrelated safe capacity.
    PoolResize retries;
    auto current=catalog;
    for(unsigned i=0;i<3;++i){
        Plan smaller{current-one,current-one,current-one,1500*mib};
        auto shrink=retries.decide(current,smaller,one,1000+i,true);
        need(shrink&&*shrink==current-one);
        current=epoch_pool(fresh,*shrink,one);
    }
    need(current==catalog-3*one);
    // Reproduce the observed 5.11 -> 4.92 -> 4.25 GiB startup.
    // The third pressure sample still permits several GiB of experts.
    PoolResize fluctuating;
    current=round(5488699392ull);
    for(auto budget:{5341501440ull,4587669504ull,4282122240ull}){
        const auto usable=round(budget);
        Plan observed{usable,usable,total,1500*mib};
        if(usable>=current)continue;
        auto shrink=fluctuating.decide(current,observed,one,1000,true);
        need(shrink&&*shrink<current&&*shrink>0&&*shrink<=usable);
        current=*shrink;
    }
    need(current>3ull*1024*mib);
    need(!fluctuating.decide(current,fresh,one,1001,true));
    auto exhaust=fluctuating.decide(current,empty,one,1002,true);
    need(exhaust&&*exhaust==0&&!fluctuating.decide(0,empty,one,1003,true));
    // Explicit cap reduction is honored without margin or cooldown.
    PoolResize cap_change;
    Plan capped_live{round(512*mib),catalog,512*mib,1500*mib};
    auto limit=cap_change.decide(catalog,capped_live,one,1000,false);
    need(limit&&*limit==capped_live.pool);
    // Laguna mixed Q4_K/Q6_K pool: the actual physical allocation
    // below caused the initial host reconcile to throw "unaligned resize".
    constexpr std::uint64_t q4=589824,q6=860160;
    constexpr auto mixed_alignment=std::gcd(q4,q6);
    constexpr std::uint64_t mixed_total=25088*q4+4864*q6;
    constexpr std::uint64_t mixed_actual=16776*q4+3264*q6;
    static_assert(mixed_alignment==24576&&mixed_total==18981322752ull);
    static_assert(mixed_actual==12702449664ull&&mixed_actual%q6!=0);
    static_assert(mixed_actual%mixed_alignment==0);
    PoolResize mixed;
    const auto same=plan(mixed_actual+1500*mib,mixed_total,mixed_alignment,unlimited,{unlimited,1500*mib});
    need(same.pool==mixed_actual&&!mixed.decide(mixed_actual,same,mixed_alignment,1000,true));
    const auto full_mixed=plan(UINT64_MAX,mixed_total,mixed_alignment,unlimited,{unlimited,0});
    need(full_mixed.pool==mixed_total&&epoch_pool(full_mixed,unlimited,mixed_alignment)==mixed_total);
    const auto cap_bytes=mixed_actual-q4;
    const auto cap_plan=plan(UINT64_MAX,mixed_total,mixed_alignment,cap_bytes,{unlimited,0});
    const auto cap_target=mixed.decide(mixed_actual,cap_plan,mixed_alignment,1001,true);
    need(cap_target&&*cap_target==cap_bytes);
    const auto pressure_mixed=plan(8ull*1024*mib,mixed_total,mixed_alignment,unlimited,{unlimited,1500*mib});
    const auto pressure_target=mixed.decide(cap_bytes,pressure_mixed,mixed_alignment,1002,true);
    need(pressure_target&&*pressure_target<=pressure_mixed.pool&&*pressure_target%mixed_alignment==0);
    need(mixed.decide(*pressure_target,empty,mixed_alignment,1003,true)==std::optional<std::uint64_t>{0});
    // Keep the invariant for uniform pools; do not simply remove the guard.
    bool rejected_uniform=false;
    try{(void)mixed.decide(mixed_actual,same,q6,1004,true);}
    catch(const std::invalid_argument&){rejected_uniform=true;}
    need(rejected_uniform);
    PoolResize mixed_growth;
    need(!mixed_growth.decide(mixed_actual,full_mixed,mixed_alignment,1000,false));
    need(mixed_growth.decide(mixed_actual,full_mixed,mixed_alignment,6000,false)==std::optional<std::uint64_t>{mixed_total});
    std::cout<<"rax_mixed_pool_resize_validated=yes alignment="<<mixed_alignment<<" actual_bytes="<<mixed_actual<<" full_bytes="<<mixed_total<<"\n";
    std::uint64_t epoch_cases=0;
    for(std::uint64_t old=0;old<=catalog;old+=one*17)
        for(std::uint64_t sample=0;sample<=catalog;sample+=one*29){
            Plan observed{sample,sample,catalog,1500*mib};
            auto admitted=epoch_pool(observed,old,one);
            need(admitted<=old&&admitted<=sample&&admitted%one==0);
            ++epoch_cases;
        }
    std::cout<<"rax_pool_resize_validated=yes epoch_bound_cases="<<epoch_cases
        <<" monotone_shrink=yes preserves_safe_capacity=yes mapped_only_fallback=yes growth_cooldown=yes\n";
    std::cout<<"rax_residency_policy_validated=yes cases="<<cases<<" full_and_zero_pool=yes owner_limits=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
