// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#include "element_tracking.h"
#include <cstdlib>
#include <iostream>
using namespace roots::surface;
static void check(bool value,const char* what){if(!value){std::cerr<<what<<"\n";std::exit(1);}}
int main(){
    constexpr int w=160,h=120;
    std::vector<uint8_t> a(w*h,240),b(w*h,240);
    PixelRect r{30,30,52,42};
    auto paint=[&](std::vector<uint8_t>& dst,PixelRect q,int fg=30,int bg=240){
        for(int y=0;y<q.bottom-q.top;++y)for(int x=0;x<q.right-q.left;++x){
            const bool ink=(x==2&&y>1&&y<10)||(x==3&&y>5)||(y==2&&x>1&&x<8)||
                (x>8&&x<11&&y>2&&y<10)||(y==8&&x>8&&x<16)||(x==18&&y>1&&y<7)||
                (x>=13&&x<=15&&y>=3&&y<=5)||(x==20&&y>=8);
            dst[size_t(q.top+y)*w+q.left+x]=uint8_t(ink?fg+(x+y)%5:bg);
        }
    };
    paint(a,r);auto p=makePattern(a.data(),w,h,w,r);
    auto any=[](PixelRect){return true;};
    check(p.valid&&matches(p,a.data(),w,h,w,r),"original shape");
    auto still=locate(p,a.data(),w,h,w,r,any);check(still&&still->left==r.left&&still->top==r.top,"stationary");
    auto moved=shift(r,7,-9);paint(b,moved);
    auto hit=locate(p,b.data(),w,h,w,r,any);check(hit&&hit->left==moved.left&&hit->top==moved.top,"moved");
    check(!locate(p,b.data(),w,h,w,r,[](PixelRect){return false;}),"blocked");
    b[size_t(moved.top)*w+moved.left]^=1;check(matches(p,b.data(),w,h,w,moved),"one changed pixel is not a rejection");
    b.assign(w*h,170);paint(b,moved,60,170);
    hit=locate(p,b.data(),w,h,w,r,any);check(hit&&hit->left==moved.left&&hit->top==moved.top,"contrast and background change");
    b.assign(w*h,240);paint(b,shift(r,0,47));hit=locate(p,b.data(),w,h,w,r,any);check(hit&&hit->top==77,"axial motion");
    b.assign(w*h,240);paint(b,shift(r,-15,-15));paint(b,shift(r,15,15));check(!locate(p,b.data(),w,h,w,r,any),"ambiguous copies");
    b.assign(w*h,240);check(!makePattern(b.data(),w,h,w,r).valid,"flat region");check(!locate(p,b.data(),w,h,w,r,any),"missing text");
    for(int y=r.top;y<r.bottom;++y)for(int x=r.left;x<r.right;++x)b[size_t(y)*w+x]=x<r.left+10?30:240;
    check(!matches(p,b.data(),w,h,w,r),"different shape");
    check(!matches(p,a.data(),w,h,w,shift(r,-100,0)),"outside source");
    std::cout<<"element shape tracking checks passed\n";
}
