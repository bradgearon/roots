#include "hierarchical-memo.h"
#include <iostream>
#include <stdexcept>
using namespace roots::rax2;
static void need(bool v){if(!v)throw std::runtime_error("hierarchical memo regression");}
int main()try{
    auto l=hierarchical::layout(2048,4096,8);
    need(l&&l.records==2048ull*16*16*8&&l.bytes==l.dots+l.records*4);
    need(!hierarchical::layout(0,4096,8)&&!hierarchical::layout(1,255,1));
    need(!hierarchical::layout(UINT32_MAX,UINT32_MAX-255,UINT32_MAX));
    std::uint64_t cases=0;
    auto dot=[](std::uint32_t w,std::uint32_t a){
        int sum=0;for(unsigned j=0;j<4;++j)sum+=sparse_delta::signed_byte(w,j)*sparse_delta::signed_byte(a,j);return sum;
    };
    for(unsigned q=0;q<32;++q)for(int a=-127;a<=127;++a)for(int b=-127;b<=127;++b){
        auto w=q*0x01010101u;
        auto old=std::uint32_t(a&255)*0x01010101u,now=std::uint32_t(b&255)*0x01010101u;
        auto diff=sparse_delta::difference(old,now);
        auto mode=hierarchical::pair_mode(diff.mode,0);
        int previous=dot(w,old)+dot(w,old),actual=dot(w,now)+dot(w,old);
        int result=mode==0?previous:mode==1?previous+dot(w,diff.packed):actual;
        need(result==actual&&actual>=-32768&&actual<=32767);++cases;
    }
    for(unsigned a=0;a<3;++a)for(unsigned b=0;b<3;++b)
        need(hierarchical::pair_mode(a,b)==(!a&&!b?0:((a==1&&!b)||(!a&&b==1))?1:2));
    std::cout<<"rax_hierarchical_memo_cpu=exact cases="<<cases<<" layout_bytes="<<l.bytes<<"\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
