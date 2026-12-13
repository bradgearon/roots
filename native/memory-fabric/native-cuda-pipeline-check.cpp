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
        if(argc>5)throw std::invalid_argument("usage: native-cuda-pipeline-check [MiB 1..512] [rounds 1..64] [stages 4..32] [pairs 1..10]");
        const bytes mib=number(1,64,512),n=mib*1024*1024;
        const unsigned rounds=static_cast<unsigned>(number(2,16,64));
        const auto stages=number(3,8,32),pairs=number(4,3,10);
        if(stages<4)throw std::invalid_argument("at least four stages");
        auto ctx=std::make_shared<native_cuda_context>();
        native_cuda_engine engine(ctx);
        fabric f;
        f.add_device("ram",std::make_shared<native_cuda_provider>(ctx,true),2*n);
        f.add_device("gpu",std::make_shared<native_cuda_provider>(ctx,false),2*n);
        std::vector<address> sources,slots;
        for(unsigned i=0;i<2;++i){
            auto a=f.allocate("ram",n);sources.push_back(a);slots.push_back(f.allocate("gpu",n));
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
            // Alternating contents detects premature slot reuse.
            plan.push_back(sources[i%2]);expected.push_back((sum+(i%2)*words)*rounds);
        }
        // Warm identical module, streams and allocations before timing.
        auto warm=engine.pipeline_sum_u32(f,plan,slots,n,rounds,false);
        if(warm.sums!=expected)throw std::runtime_error("warmup mismatch");
        std::vector<double> gains;
        for(bytes pair=0;pair<pairs;++pair){
            double wall[2]{};
            for(unsigned pass=0;pass<2;++pass){
                const bool overlap=((pair+pass)%2)!=0;
                auto r=engine.pipeline_sum_u32(f,plan,slots,n,rounds,overlap);
                if(r.sums!=expected||r.promoted!=n*stages||r.kernels!=rounds*stages)
                    throw std::runtime_error("pipeline result mismatch");
                wall[overlap?1:0]=r.wall_ms;
                std::cout<<std::fixed<<std::setprecision(4)
                    <<"pair="<<pair+1<<" mode="<<(overlap?"pipeline":"serial")
                    <<" region_mib="<<mib<<" stages="<<stages<<" rounds="<<rounds
                    <<" promoted_bytes="<<r.promoted<<" gpu_slot_bytes="<<2*n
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
