#include "ready-groups.h"
#include <iostream>
#include <set>
using roots::rax2::ready::Groups;
static void need(bool ok){if(!ok)throw std::runtime_error("ready groups regression");}
int main()try{
    Groups memo(2);
    std::uint32_t a[]={0,1,2,3,4,5,6,7},b[]={7,6,5,4,3,2,1,0},c[]={8,8,9,9,10,10,11,11};
    memo.begin();memo.observe(0,a,8);memo.observe(0,b,8);memo.observe(1,a,8);memo.observe(0,c,8);memo.finish();
    need(memo.lookups()==4&&memo.hits()==1&&memo.group_count()==3);
    need(memo.heat()[0]==2&&memo.heat()[8]==2&&memo.heat()[128]==1);
    need(memo.refill_order(0).empty());
    auto full=memo.refill_order(256);need(full.size()==20&&std::set<std::size_t>(full.begin(),full.end()).size()==20);
    memo.retire(12);need(memo.retired()==12&&memo.refill_order(256)==full);
    memo.begin();memo.observe(1,c,8);memo.finish();need(memo.heat()[0]==1&&memo.heat()[128]==0);
    bool bad=false;memo.begin();a[0]=128;try{memo.observe(0,a,8);}catch(const std::invalid_argument&){bad=true;}need(bad);memo.finish();
    {
        Groups learner(2,true);
        std::uint32_t from[]={0,1,2,3,4,5,6,7},to[]={40,41,42,43,44,45,46,47};
        learner.begin();
        for(unsigned token=0;token<20;++token){learner.observe(0,from,8);learner.observe(1,to,8);}
        auto p=learner.predict();
        for(unsigned e=0;e<128;++e)need((p[128+e]>0)==(e>=40&&e<48));
        learner.finish();auto saved=learner.profile();
        Groups restored(2,true);need(restored.restore_profile(saved));
        need(restored.heat()==learner.heat()&&restored.refill_order(16)==learner.refill_order(16));
        restored.begin();restored.observe(0,from,8);restored.observe(1,to,8);
        need(restored.predict()==p);restored.finish();
        saved.pop_back();need(!restored.restore_profile(saved));
    }
    // An interrupted live request must be checkpointable without
    // changing its in-memory counters or applying decay twice.
    {
        Groups learner(2,false,256,8);
        std::uint32_t ids[]={248,249,250,251,252,253,254,255};
        learner.begin();learner.observe(0,ids,8);
        Groups restored(2,false,256,8);
        need(restored.restore_profile(learner.profile(true)));
        need(restored.heat()[255]==1&&restored.refill_order(8).size()==8);
        need(learner.heat()[255]==0&&learner.lookups()==1);
        learner.observe(0,ids,8);learner.finish();
        need(learner.heat()[255]==2);
        learner.begin();learner.observe(0,ids,8);
        need(restored.restore_profile(learner.profile(true))&&restored.heat()[255]==2);
        learner.finish();need(learner.heat()==restored.heat());
    }
    std::uint64_t cases=0;
    for(std::size_t layers=1;layers<=32;++layers){
        Groups g(layers);
        for(unsigned request=0;request<4;++request){
            g.begin();
            for(std::size_t l=0;l<layers;++l)for(unsigned t=0;t<100;++t){
                std::uint32_t ids[8];for(unsigned j=0;j<8;++j)ids[j]=(t*19+j*13+unsigned(l)*7+request*3)%128;
                g.observe(l,ids,8);
            }
            g.finish();need(g.group_count()<=layers*64);
            for(std::size_t cap=0;cap<=layers*128;cap+=29){
                auto order=g.refill_order(cap);std::set<std::size_t> seen(order.begin(),order.end());
                need(seen.size()==order.size()&&order.size()<=cap);
                auto threshold=UINT64_MAX;
                for(auto e:order){need(e<g.heat().size()&&g.heat()[e]>0);threshold=std::min(threshold,g.heat()[e]);}
                for(std::size_t e=0;e<g.heat().size();++e)if(!seen.count(e)&&order.size()==cap&&cap)need(g.heat()[e]<=threshold);
                g.retire(order.size());need(g.refill_order(cap)==order);++cases;
            }
        }
    }
    // High expert IDs and a different top-k must not alias Gemma's bank.
    for(unsigned experts:{256u,512u,1024u,2048u,8192u}){
        const unsigned active=10;
        Groups generic(2,false,experts,active);
        std::vector<std::uint32_t> ids(active);
        for(unsigned i=0;i<active;++i)ids[i]=experts-active+i;
        generic.begin();generic.observe(0,ids.data(),ids.size());generic.observe(1,ids.data(),ids.size());generic.finish();
        need(generic.heat().size()==2*experts&&generic.heat()[experts-1]==1&&generic.heat()[2*experts-1]==1);
        Groups restored(2,false,experts,active);need(restored.restore_profile(generic.profile()));
        need(restored.heat()==generic.heat()&&restored.refill_order(20).size()==20);
        ++cases;
    }
    // Exercise both previous ceilings simultaneously, including a
    // high expert ID and a high projection ordinal across restoration.
    {
        Groups large(513,true,2049,12);
        std::uint32_t ids[]={2037,2038,2039,2040,2041,2042,2043,2044,2045,2046,2047,2048};
        large.begin();large.observe(512,ids,12);large.observe(512,ids,12);large.finish();
        need(!large.predictive()&&large.hits()==1&&large.heat().back()==2);
        auto order=large.refill_order(12);
        need(order.size()==12&&order.back()==513ull*2049-1);
        Groups restored(513,false,2049,12);
        need(restored.restore_profile(large.profile())&&restored.heat()==large.heat());
        need(restored.refill_order(12)==order);++cases;
    }
    std::cout<<"rax_ready_groups_validated=yes cases="<<cases<<" bounded_groups=yes model_local=yes slot_independent=yes\n";
    return 0;
}catch(const std::exception& ex){std::cerr<<ex.what()<<'\n';return 1;}
