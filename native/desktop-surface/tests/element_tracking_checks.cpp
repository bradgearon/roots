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
    // A menu selection inverts glyph contrast. It is still the same text
    // and must retain its current ID, even with different foreground tones.
    b.assign(w*h,170);paint(b,r,245,170);
    check(matches(p,b.data(),w,h,w,r),"stationary dark-to-light selection");
    check(locate(p,b.data(),w,h,w,r,any).has_value(),"selected glyphs retain identity");
    auto selected=makePattern(b.data(),w,h,w,r);
    check(matches(selected,a.data(),w,h,w,r),"deselection light-to-dark");
    b.assign(w*h,170);paint(b,moved,245,170);
    hit=locate(p,b.data(),w,h,w,r,any);
    check(hit&&hit->left==moved.left&&hit->top==moved.top,"moved inverted glyphs");
    b.assign(w*h,240);paint(b,shift(r,0,47));hit=locate(p,b.data(),w,h,w,r,any);check(hit&&hit->top==77,"axial motion");
    b.assign(w*h,240);paint(b,shift(r,-15,-15));paint(b,shift(r,15,15));check(!locate(p,b.data(),w,h,w,r,any),"ambiguous copies");
    b.assign(w*h,240);check(!makePattern(b.data(),w,h,w,r).valid,"flat region");check(!locate(p,b.data(),w,h,w,r,any),"missing text");
    for(int y=r.top;y<r.bottom;++y)for(int x=r.left;x<r.right;++x)b[size_t(y)*w+x]=x<r.left+10?30:240;
    check(!matches(p,b.data(),w,h,w,r),"different shape");
    check(!matches(p,a.data(),w,h,w,shift(r,-100,0)),"outside source");
    // Bright selected text with a dark outline on a colored bar, rather
    // than an exact photographic negative. Use real glyph-like shapes.
    constexpr int lw=320,lh=64;
    PixelRect label{12,8,308,56};
    std::vector<uint8_t> normal(lw*lh,222),highlighted(lw*lh,196);
    auto glyph=[&](int x,int y){
        if(x<20||x>=300||y<12||y>=52)return false;
        int a=(x-20)%40,b=y-12;
        return (a>=5&&a<10&&b>=4&&b<34)||(a>=8&&a<31&&b>=4&&b<9)||
            (a>=25&&a<31&&b>=6&&b<27)||(a>=12&&a<29&&b>=19&&b<24)||
            (a>=14&&a<19&&b>=24&&b<36);
    };
    for(int y=0;y<lh;++y)for(int x=0;x<lw;++x){
        if(glyph(x,y)){normal[size_t(y)*lw+x]=15;highlighted[size_t(y)*lw+x]=250;}
        else if(glyph(x-1,y)||glyph(x+1,y)||glyph(x,y-1)||glyph(x,y+1))
            highlighted[size_t(y)*lw+x]=118;
    }
    auto ordinary=makePattern(normal.data(),lw,lh,lw,label);
    auto bright=makePattern(highlighted.data(),lw,lh,lw,label);
    check(shapeScore(ordinary,highlighted.data(),lw,lh,lw,label)>=.90,"outlined highlighted text");
    check(shapeScore(bright,normal.data(),lw,lh,lw,label)>=.90,"outlined text deselected");
    std::fill(highlighted.begin(),highlighted.end(),196);
    check(!matches(ordinary,highlighted.data(),lw,lh,lw,label),"highlight without glyphs is not text");
    std::cout<<"element shape tracking checks passed\n";
}
