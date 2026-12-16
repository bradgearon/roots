#include "native-cuda-provider.h"
#include <iostream>
#include <iomanip>
using namespace roots::memory;
int main(int argc,char** argv){
    int devices=0;
    if(cuInit(0)!=CUDA_SUCCESS||cuDeviceGetCount(&devices)!=CUDA_SUCCESS||!devices)return 77;
    try{
        auto number=[&](int i,bytes def,bytes max){
            if(argc<=i)return def;
            std::string text=argv[i];size_t used=0;auto n=std::stoull(text,&used);
            if(used!=text.size()||!n||n>max)throw std::invalid_argument("invalid pipeline parameter");
            return bytes(n);
        };
        const std::string mode=argc>=6?argv[5]:"";
        const bool adaptive=mode=="adaptive";
        const bool cache_mode=mode=="cache"||adaptive;
        if(argc>7||(argc>=6&&!cache_mode)||(argc==7&&!adaptive))
            throw std::invalid_argument("usage: native-cuda-pipeline-check [MiB 1..512] [rounds 1..64] [stages 4..32] [pairs 1..10] [cache|adaptive] [slots 2..3, adaptive only]");
        const unsigned slot_count=adaptive?static_cast<unsigned>(number(6,2,3)):2;
        if(slot_count<2)throw std::invalid_argument("at least two slots");
        const bytes mib=number(1,64,512),n=mib*1024*1024;
        const unsigned rounds=static_cast<unsigned>(number(2,16,64));
        const auto stages=number(3,8,32),pairs=number(4,3,10);
        if(stages<4)throw std::invalid_argument("at least four stages");
        auto ctx=std::make_shared<native_cuda_context>();
        native_cuda_engine engine(ctx);
        fabric f;
        const unsigned source_count=cache_mode?3:2;
        f.add_device("ram",std::make_shared<native_cuda_provider>(ctx,true),source_count*n);
        f.add_device("gpu",std::make_shared<native_cuda_provider>(ctx,false),slot_count*n);
        std::vector<address> sources,slots;
        for(unsigned i=0;i<source_count;++i){
            auto a=f.allocate("ram",n);sources.push_back(a);
            if(i<slot_count)slots.push_back(f.allocate("gpu",n));
            f.with_allocation(a,n,[&](allocation& p,bytes o,bytes k){
                auto* data=static_cast<uint32_t*>(p.mapped_write(o,k));
                if(!data)throw std::runtime_error("missing pinned mapping");
                for(bytes j=0;j<k/4;++j)data[j]=uint32_t(j%251+1+i);
                p.finish_mapped_write();
            });
        }
        std::vector<address> plan;std::vector<uint64_t> expected;
        const bytes words=n/4;
        const auto sum=(words/251)*(251*252/2)+(words%251)*(words%251+1)/2;
        for(bytes i=0;i<stages;++i){
            // Uncached: 0,1,1,0,0,1,1,0 changes the contents on every
            // round-robin slot reuse. Cached: 0,1,0,2,0,1,0,2 exercises
            // hits and eviction with three regions and two device slots.
            const auto src=cache_mode?(i%2?1+(i/2)%2:0):(i/2+i%2)%2;
            plan.push_back(sources[src]);expected.push_back((sum+src*words)*rounds);
        }
        // Warm identical module, streams and allocations before timing.
        auto warm=engine.pipeline_sum_u32(f,plan,slots,n,rounds,false);
        if(warm.sums!=expected)throw std::runtime_error("warmup mismatch");
        if(adaptive){
            // Calibrate on the same warmed uncached workload. Independent
            // verification of each policy uses rotated order, not these
            // calibration samples. Select by measured host wall time PLUS
            // plan construction (not by estimated GPU time alone).
            auto cal=engine.pipeline_sum_u32(f,plan,slots,n,rounds,true);
            if(cal.sums!=expected)throw std::runtime_error("calibration mismatch");
            const resident_batch_cost cost{cal.copy_ms/stages,cal.compute_ms/stages};
            const auto predicted=plan_resident_batch_timed(plan,slots.size(),cost);
            const auto retained_plan=plan_resident_batch(plan,slots.size(),true);
            auto hits=[](const auto& schedule){
                bytes count=0;for(const auto& step:schedule)count+=!step.copy;return count;
            };
            const bytes expected_hits[3]={0,hits(retained_plan),hits(predicted)};
            const char* labels[3]={"uncached","retained","timed"};
            std::vector<double> times[3];
            std::cout<<"calibration_copy_ms="<<cost.copy_ms<<" calibration_compute_ms="<<cost.compute_ms
                     <<" slots="<<slots.size()<<"\n";
            for(bytes pair=0;pair<pairs;++pair){
                for(unsigned pass=0;pass<3;++pass){
                    const unsigned policy=static_cast<unsigned>((pair+pass)%3);
                    auto r=engine.pipeline_sum_u32(f,plan,slots,n,rounds,true,policy==1,
                        policy==2?std::optional<resident_batch_cost>(cost):std::nullopt);
                    const auto hit=expected_hits[policy];
                    if(r.sums!=expected||r.cache_hits!=hit||r.promoted!=n*(stages-hit)||
                       r.kernels!=stages*rounds)throw std::runtime_error("adaptive result mismatch");
                    const double total=r.wall_ms+r.plan_ms;
                    times[policy].push_back(total);
                    std::cout<<std::fixed<<std::setprecision(4)
                        <<"pair="<<pair+1<<" mode="<<labels[policy]<<" slots="<<slots.size()
                        <<" wall_ms="<<r.wall_ms<<" plan_ms="<<r.plan_ms<<" total_ms="<<total
                        <<" predicted_ms="<<r.predicted_ms<<" promoted_bytes="<<r.promoted
                        <<" cache_hits="<<r.cache_hits<<" overlap_ms="<<r.overlap_ms
                        <<" kernels="<<r.kernels<<" validated=yes\n";
                }
            }
            auto median=[](std::vector<double> v){
                std::sort(v.begin(),v.end());const auto mid=v.size()/2;
                return v.size()%2?v[mid]:(v[mid-1]+v[mid])/2;
            };
            unsigned best=0;
            double best_gain=0;
            for(unsigned policy=1;policy<3;++policy){
                std::vector<double> savings;unsigned wins=0;
                for(size_t i=0;i<times[0].size();++i){
                    double gain=100*(times[0][i]-times[policy][i])/times[0][i];
                    savings.push_back(gain);wins+=gain>0;
                }
                const auto gain=median(savings);
                std::cout<<"policy="<<labels[policy]<<" median_total_ms="<<median(times[policy])
                         <<" paired_savings_pct="<<gain<<" wins="<<wins<<"/"<<pairs<<"\n";
                if(wins>pairs/2&&gain>=1.0&&gain>best_gain){best=policy;best_gain=gain;}
            }
            std::cout<<"qualified_pairs="<<pairs<<" selected_policy="<<labels[best]
                     <<" median_paired_savings_pct="<<best_gain<<" backend=cuda-driver\n";
            return 0;
        }
        std::vector<double> gains;
        for(bytes pair=0;pair<pairs;++pair){
            double wall[2]{};
            for(unsigned pass=0;pass<2;++pass){
                const bool overlap=((pair+pass)%2)!=0;
                const bool retain=cache_mode&&overlap;
                auto r=engine.pipeline_sum_u32(f,plan,slots,n,rounds,cache_mode||overlap,retain);
                const bytes hits=retain?(stages-1)/2:0;
                if(r.sums!=expected||r.promoted!=n*(stages-hits)||r.cache_hits!=hits||r.kernels!=rounds*stages)
                    throw std::runtime_error("pipeline result mismatch");
                wall[overlap?1:0]=r.wall_ms;
                std::cout<<std::fixed<<std::setprecision(4)
                    <<"pair="<<pair+1<<" mode="<<(cache_mode?(overlap?"retained":"uncached"):(overlap?"pipeline":"serial"))
                    <<" region_mib="<<mib<<" stages="<<stages<<" rounds="<<rounds
                    <<" promoted_bytes="<<r.promoted<<" cache_hits="<<r.cache_hits<<" gpu_slot_bytes="<<2*n
                    <<" wall_ms="<<r.wall_ms<<" copy_ms="<<r.copy_ms
                    <<" compute_ms="<<r.compute_ms<<" overlap_ms="<<r.overlap_ms
                    <<" scalar_readback_ms="<<r.readback_ms<<" readback_bytes="<<8*stages
                    <<" kernels="<<r.kernels<<" validated=yes\n";
            }
            gains.push_back(wall[0]/wall[1]);
        }
        std::sort(gains.begin(),gains.end());
        const auto mid=gains.size()/2;
        const double median=gains.size()%2?gains[mid]:(gains[mid-1]+gains[mid])/2;
        std::cout<<"qualified_pairs="<<pairs<<" median_paired_speedup="<<median
                 <<" backend=cuda-driver\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
