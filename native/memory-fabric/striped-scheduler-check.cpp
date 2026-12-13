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
    striped_read_scheduler partition(2);
    partition.add(0,0,32);partition.add(0,1,64);partition.add(0,2,32);
    partition.add(1,3,32);partition.add(1,4,64);
    auto gpu=[](size_t x){return x==1||x==4;};
    auto a=partition.take_if(64,gpu);
    auto b=partition.take_if(64,gpu);
    if(a!=1||b!=4||partition.remaining()!=3)return 9;
    if(partition.take_if(64,gpu)!=SIZE_MAX||partition.remaining()!=3)return 10;
    partition.complete(0,64);partition.complete(1,64);
    // Skipping CPU heads must preserve their order and accounting.
    std::vector<size_t> host;
    while(partition.remaining()){
        auto x=partition.take(64);host.push_back(x);
        partition.complete(x==3?1:0,32);
    }
    if(host!=std::vector<size_t>{0,2,3})return 11;
    for(size_t i=0;i<2;++i)if(partition.completed(i)!=partition.planned(i))return 12;
    using roots::memory::striped_rank_within_lookahead;
    if(!striped_rank_within_lookahead(5,9,4)||striped_rank_within_lookahead(5,10,4)||
       !striped_rank_within_lookahead(UINT64_MAX-1,UINT64_MAX,4)||
       striped_rank_within_lookahead(5,UINT64_MAX,4))return 13;
    striped_read_scheduler guarded(1);
    guarded.add(0,0,32);guarded.add(0,1,32);guarded.add(0,2,64);
    const uint64_t ranks[]={2,3,11};
    auto eligible=[&](size_t i){return i==2&&striped_rank_within_lookahead(2,ranks[i],4);};
    if(guarded.take_if(64,eligible)!=SIZE_MAX||guarded.remaining()!=3)return 14;
    if(guarded.take_if(64,[](size_t i){return i==0;})!=0)return 15;
    guarded.complete(0,32);
    if(guarded.take(64)!=1)return 16;
    guarded.complete(0,32);
    if(guarded.take(64)!=2)return 17;
    guarded.complete(0,64);
    if(guarded.completed(0)!=guarded.planned(0))return 18;
    std::cout<<"striped scheduler PASS\n";
}
