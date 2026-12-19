#include "routed-prefill.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
int main(){
    using namespace roots::rax2::routed_prefill;
    assert(slices(8,32,1024,7*1024+32));
    assert(!slices(8,32,1024,7*1024+31));
    assert(!slices(8,32,16,512));
    assert(slices(1,32,0,32));
    assert(!slices(33,32,32,33*32));
    assert(packet(1,2,78,19)==80*19);
    assert(chunk(60,16,2)==16);
    assert(chunk(12,16,2)==10);
    assert(chunk(3,16,2)==0);
    assert(chunk(60,1,2)==0);
    unsigned remaining=60,batched=0;
    while(auto n=chunk(remaining,16,2)){remaining-=n;batched+=n;}
    assert(batched==58&&remaining==2);
}
