// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#pragma once
#include "ocr_pixels.h"
#include <array>
#include <optional>
#include <utility>

namespace roots::surface {
// Strict integer-translation template. Transient luminance evidence only;
// never serialize or transmit. Fast anchor rejection precedes exact verification.
struct TrackingPattern {
    int width{},height{};
    uint64_t hash{};
    struct Anchor {int x{},y{};uint8_t value{};};
    std::array<Anchor,12> anchors{};
    bool valid=false;
};
inline bool inside(PixelRect r,int w,int h){
    return r.left>=0&&r.top>=0&&r.right<=w&&r.bottom<=h&&r.right>r.left&&r.bottom>r.top;
}
inline PixelRect shift(PixelRect r,int x,int y){return {r.left+x,r.top+y,r.right+x,r.bottom+y};}
inline uint64_t patternHash(const uint8_t* data,int stride,PixelRect r){
    uint64_t hash=14695981039346656037ull;
    for(int y=r.top;y<r.bottom;++y)for(int x=r.left;x<r.right;++x){hash^=data[size_t(y)*stride+x];hash*=1099511628211ull;}
    return hash;
}
inline TrackingPattern makePattern(const uint8_t* data,int w,int h,int stride,PixelRect r){
    TrackingPattern p;
    if(!data||stride<w||!inside(r,w,h)||r.right-r.left<3||r.bottom-r.top<5||
        uint64_t(r.right-r.left)*(r.bottom-r.top)>262144)return p;
    p.width=r.right-r.left;p.height=r.bottom-r.top;
    // Choose extrema independently in six subregions to reject flat/decorative matches cheaply.
    unsigned low=255,high=0;
    for(int iy=0;iy<2;++iy)for(int ix=0;ix<3;++ix){
        int l=p.width*ix/3,t=p.height*iy/2,rr=p.width*(ix+1)/3,b=p.height*(iy+1)/2;
        TrackingPattern::Anchor lo{l,t,255},hi{l,t,0};
        for(int y=t;y<b;++y)for(int x=l;x<rr;++x){
            auto v=data[size_t(r.top+y)*stride+r.left+x];
            if(v<=lo.value)lo={x,y,v};
            if(v>=hi.value)hi={x,y,v};
        }
        auto i=(iy*3+ix)*2;p.anchors[i]=lo;p.anchors[i+1]=hi;
        low=std::min(low,unsigned(lo.value));high=std::max(high,unsigned(hi.value));
    }
    if(high-low<22)return p;
    p.hash=patternHash(data,stride,r);p.valid=true;return p;
}
inline bool matches(const TrackingPattern& p,const uint8_t* data,int w,int h,int stride,PixelRect r){
    if(!p.valid||!data||stride<w||!inside(r,w,h)||r.right-r.left!=p.width||r.bottom-r.top!=p.height)return false;
    for(auto const& a:p.anchors)if(data[size_t(r.top+a.y)*stride+r.left+a.x]!=a.value)return false;
    return patternHash(data,stride,r)==p.hash;
}
// Prefer a verified unchanged position. Otherwise require a unique match in
// a bounded search. No prediction alone can put text on screen.
template<class Eligible>
std::optional<PixelRect> locate(const TrackingPattern& p,const uint8_t* data,int w,int h,int stride,
        PixelRect origin,Eligible&& eligible,int radius=16,int axial=64){
    if(!p.valid)return {};
    if(matches(p,data,w,h,stride,origin)&&eligible(origin))return origin;
    std::optional<PixelRect> result;bool ambiguous=false;
    auto tryAt=[&](int dx,int dy){
        if(ambiguous||(!dx&&!dy))return;
        auto r=shift(origin,dx,dy);
        if(!matches(p,data,w,h,stride,r)||!eligible(r))return;
        if(result){ambiguous=true;return;}result=r;
    };
    radius=std::clamp(radius,0,24);axial=std::clamp(axial,radius,128);
    for(int dy=-radius;dy<=radius&&!ambiguous;++dy)for(int dx=-radius;dx<=radius&&!ambiguous;++dx)tryAt(dx,dy);
    for(int d=radius+1;d<=axial&&!ambiguous;++d){tryAt(d,0);tryAt(-d,0);tryAt(0,d);tryAt(0,-d);}
    return ambiguous?std::nullopt:result;
}
}
