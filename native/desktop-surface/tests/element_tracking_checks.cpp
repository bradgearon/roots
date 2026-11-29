// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#include "element_tracking.h"
#include <cstdlib>
#include <iostream>
using namespace roots::surface;
static void check(bool value){if(!value){std::cerr<<"tracking check failed\n";std::exit(1);}}
int main(){
    constexpr int w=160,h=120;
    std::vector<uint8_t> a(w*h,240),b(w*h,240);
    PixelRect r{30,30,52,42};
    auto paint=[&](std::vector<uint8_t>& dst,PixelRect q){
        for(int y=0;y<q.bottom-q.top;++y)for(int x=0;x<q.right-q.left;++x)
            if((x*13+y*7)%17<6)dst[size_t(q.top+y)*w+q.left+x]=uint8_t(30+(x+y)%7);
    };
    paint(a,r);auto p=makePattern(a.data(),w,h,w,r);
    auto any=[](PixelRect){return true;};
    check(p.valid&&matches(p,a.data(),w,h,w,r));
    auto still=locate(p,a.data(),w,h,w,r,any);check(still&&still->left==r.left&&still->top==r.top);
    auto moved=shift(r,7,-9);paint(b,moved);
    auto hit=locate(p,b.data(),w,h,w,r,any);check(hit&&hit->left==moved.left&&hit->top==moved.top);
    check(!locate(p,b.data(),w,h,w,r,[](PixelRect){return false;}));
    b[size_t(moved.top)*w+moved.left]^=1;check(!locate(p,b.data(),w,h,w,r,any));
    b.assign(w*h,240);paint(b,shift(r,0,47));hit=locate(p,b.data(),w,h,w,r,any);check(hit&&hit->top==77);
    b.assign(w*h,240);paint(b,shift(r,-15,-15));paint(b,shift(r,15,15));check(!locate(p,b.data(),w,h,w,r,any));
    b.assign(w*h,240);check(!makePattern(b.data(),w,h,w,r).valid);check(!locate(p,b.data(),w,h,w,r,any));
    check(!matches(p,a.data(),w,h,w,shift(r,-100,0)));
    std::cout<<"element tracking checks passed\n";
}
