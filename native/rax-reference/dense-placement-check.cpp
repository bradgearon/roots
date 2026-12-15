#include "dense-placement.h"
#include <stdexcept>
using roots::rax2::dense_placement::fit;
static void check(bool ok){if(!ok)throw std::runtime_error("dense placement regression");}
int main(){
    const std::vector<std::uint64_t> blocks{100,200,300,400,500};
    auto all=fit(blocks,100,10,2000,100,50,UINT64_MAX,5);
    check(all.blocks==5&&all.weights==1600&&all.kv==50);
    auto capped=fit(blocks,100,10,2000,100,50,1000,5);
    check(capped.blocks==2&&capped.weights==1000);
    auto free=fit(blocks,100,10,1100,100,50,UINT64_MAX,5);
    check(free.blocks==1&&free.weights==600);
    auto hint=fit(blocks,100,10,2000,100,50,UINT64_MAX,2);
    check(hint.blocks==2&&hint.weights==1000);
    check(fit(blocks,100,10,100,100,50,UINT64_MAX,5).blocks==0);
    check(fit(blocks,100,UINT64_MAX,2000,100,50,UINT64_MAX,5).blocks==0);
    check(fit(blocks,100,10,2000,100,50,99,5).blocks==0);
}
