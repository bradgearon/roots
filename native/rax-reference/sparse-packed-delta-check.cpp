#include "sparse-packed-delta.h"
#include <stdexcept>
#include <iostream>
using namespace roots::rax2::sparse_delta;
static void check(bool ok){if(!ok)throw std::runtime_error("sparse packed delta regression");}
static_assert(difference(0x01020304,0x01020304).mode==0);
static_assert(difference(0x01020304,0x02020303).packed==0x010000ff);
static_assert(difference(0x81818181,0x7f7f7f7f).mode==2);
int main(){
    unsigned checked=0;
    for(int old=-127;old<=127;++old)for(int now=-127;now<=127;++now){
        const auto a=std::uint32_t(old)&255u,b=std::uint32_t(now)&255u;
        const auto d=difference(a*0x01010101u,b*0x01010101u);
        if(now==old)check(d.mode==0);
        else if(now-old< -128||now-old>127)check(d.mode==2);
        else{
            check(d.mode==1);
            for(unsigned i=0;i<4;++i)check(signed_byte(d.packed,i)==now-old);
            for(int w=-32;w<=31;++w)check(w*old+w*signed_byte(d.packed,0)==w*now);
        }
        ++checked;
    }
    std::cout<<"sparse_packed_delta=yes cases="<<checked<<" integer_dot_identity=exact\n";
}
