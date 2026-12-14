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
    std::cout<<"rax_ready_groups_validated=yes cases="<<cases<<" bounded_groups=yes model_local=yes slot_independent=yes\n";
    return 0;
}catch(const std::exception& ex){std::cerr<<ex.what()<<'\n';return 1;}
