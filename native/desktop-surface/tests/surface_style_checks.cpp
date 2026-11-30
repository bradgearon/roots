#include "surface_style.h"
#include <cassert>
#include <cstdint>
#include <vector>
int main(){
    constexpr int w=64,h=24;
    std::vector<uint8_t> frame(w*h*4);
    for(int y=0;y<h;++y)for(int x=0;x<w;++x){
        auto* p=&frame[(y*w+x)*4];
        p[0]=32;p[1]=48;p[2]=64;p[3]=255;
        if(x>=8&&x<56&&y>=5&&y<19&&(x%8)<3){p[0]=225;p[1]=240;p[2]=250;}
    }
    auto style=roots::surface::sampleStyle(frame.data(),w,h,w*4,0,0,w,h,L"Title");
    if(!style.valid||style.foreground!=0xfffaf0e1u||style.background!=0xff403020u||
       style.inkLeft!=8||style.inkRight!=51||style.inkTop!=5||style.inkBottom!=19||
       style.font16!=roots::surface::glyphEm16(14,L"Title"))return 1;
    if(roots::surface::glyphEm16(14,L"日本語")>=roots::surface::glyphEm16(14,L"Title"))return 4;
    if(roots::surface::sampleStyle(frame.data(),w,h,w*4,-1,0,w,h).valid)return 2;
    for(int i=0;i<w*h;++i){frame[i*4]=32;frame[i*4+1]=48;frame[i*4+2]=64;}
    if(roots::surface::sampleStyle(frame.data(),w,h,w*4,0,0,w,h).valid)return 3;
    auto fallback=roots::surface::detectedTextStyle(10,20,110,80,L"日本語");
    if(!fallback.valid||fallback.inkLeft!=10||fallback.inkBottom!=80||fallback.background>>24!=0xe0)return 5;
    return 0;
}
