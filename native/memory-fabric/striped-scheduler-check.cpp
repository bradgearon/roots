#include "striped-read-scheduler.h"
#include <iostream>
#include <set>
int main(){
    using roots::memory::striped_read_scheduler;
    striped_read_scheduler s(3);
    // C/R/U 3:5:3 stripes; R gets the fourth outstanding slot.
    for(size_t i=0;i<3;++i)s.add(0,i,64);
    for(size_t i=3;i<8;++i)s.add(1,i,64);
    for(size_t i=8;i<11;++i)s.add(2,i,64);
    auto lane=[](size_t i){return i<3?0u:i<8?1u:2u;};
    std::set<size_t> seen;
    std::vector<size_t> active;
    for(int j=0;j<4;++j){auto x=s.take(64);if(!seen.insert(x).second)return 1;active.push_back(x);}
    if(s.peak(0)!=1||s.peak(1)!=2||s.peak(2)!=1)return 2;
    // Simulate the faster R completing first. Refill only retired slots.
    while(!active.empty()){
        auto it=std::find_if(active.begin(),active.end(),[&](size_t x){return lane(x)==1;});
        if(it==active.end())it=active.begin();
        s.complete(lane(*it),64);active.erase(it);
        if(s.remaining()){auto x=s.take(64);if(!seen.insert(x).second)return 3;active.push_back(x);}
    }
    if(seen.size()!=11||s.remaining())return 4;
    for(size_t i=0;i<3;++i)if(s.completed(i)!=s.planned(i))return 5;
    struct request {uint64_t rank,offset;size_t id;};
    std::vector<request> items={{0,900,0},{1,800,1},{2,200,2},{3,300,3},{4,100,4},{5,0,5},{UINT64_MAX,0,6}};
    const auto moved=roots::memory::striped_locality_order(items,4,
        [](const request& x){return x.rank;},[](const request& x){return x.offset;});
    const std::vector<size_t> expected={0,4,2,3,1,5,6};
    if(moved!=2)return 6;
    for(size_t i=0;i<items.size();++i)if(items[i].id!=expected[i])return 7;
    if(roots::memory::striped_locality_bucket(UINT64_MAX,4)!=UINT64_MAX||
       roots::memory::striped_locality_bucket(5,4)!=2)return 8;
    std::cout<<"striped scheduler PASS\n";
}
