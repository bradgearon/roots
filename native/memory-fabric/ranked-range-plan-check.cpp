#include "ranked-range-plan.h"
#include <stdexcept>
#include <iostream>
using namespace roots::memory;
static void require(bool b){if(!b)throw std::runtime_error("ranked partition contract");}
int main(){
    auto p=partition_ranked_extent(4096,32768,4096,{
        {4096,12288,1},{12288,16384,2},{28672,8192,UINT64_MAX}});
    require(p.size()==3);
    require(p[0].offset==4096 && p[0].bytes==12288 && p[0].rank==1);
    require(p[1].offset==16384 && p[1].bytes==12288 && p[1].rank==2);
    require(p[2].offset==28672 && p[2].bytes==8192 && p[2].rank==UINT64_MAX);
    p=partition_ranked_extent(0,16384,4096,{{0,8192,4},{8192,8192,4}});
    require(p.size()==1 && p[0].bytes==16384);
    p=partition_ranked_extent(4096,4096,4096,{{0,12288,2},{4096,4096,1}});
    require(p.size()==1 && p[0].rank==1);
    bool rejected=false;
    try{partition_ranked_extent(0,8192,4096,{{0,4096,0}});}
    catch(const std::logic_error&){rejected=true;}
    require(rejected);
    {
        using namespace roots::memory;
        std::vector<ranked_extent> input={{0,64,3},{32,64,1},{96,32,2}};
        bool hit=false;
        auto reference=partition_ranked_extent(0,128,16,input);
        if(partition_ranked_extent_cached(0,128,16,input,hit)!=reference||hit)return 21;
        if(partition_ranked_extent_cached(0,128,16,input,hit)!=reference||!hit)return 22;
        input[1].rank=5;
        if(partition_ranked_extent_cached(0,128,16,input,hit)!=partition_ranked_extent(0,128,16,input)||hit)return 23;
        try{partition_ranked_extent_cached(0,144,16,input,hit);return 24;}catch(const std::logic_error&){}
    }
    std::cout<<"ranked range partition: coverage, shared sector and rank boundaries passed\n";
}
