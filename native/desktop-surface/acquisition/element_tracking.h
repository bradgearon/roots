// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#pragma once
#include "ocr_pixels.h"
#include <array>
#include <cmath>
#include <optional>
#include <utility>

namespace roots::surface {
// Track coarse, contrast-normalized glyph geometry, not exact pixels.
// All descriptors are transient; neither source pixels nor descriptors are sent.
struct TrackingPattern {
    static constexpr int columns=24, rows=12;
    int width{},height{};
    struct Anchor {int lx{},ly{},hx{},hy{},contrast{};};
    std::array<Anchor,12> anchors{};
    unsigned anchorCount{};
    std::array<uint8_t,columns*rows> cells{};
    // Complementary glyph-ink descriptors, relative to the local
    // background, for the dark-to-light selection transition only.
    struct Ink {
        std::array<uint8_t,columns*rows> dark{},light{};
        bool valid=false;
    } ink;
    double sum{},variance{};
    bool valid=false;
};
inline bool inside(PixelRect r,int w,int h){
    return r.left>=0&&r.top>=0&&r.right<=w&&r.bottom<=h&&r.right>r.left&&r.bottom>r.top;
}
inline PixelRect shift(PixelRect r,int x,int y){return {r.left+x,r.top+y,r.right+x,r.bottom+y};}
inline int shapeSample(const uint8_t* data,int stride,PixelRect r,int x,int y,uint8_t* samples=nullptr){
    const int l=r.left+(r.right-r.left)*x/TrackingPattern::columns;
    const int t=r.top+(r.bottom-r.top)*y/TrackingPattern::rows;
    const int rr=std::max(l+1,r.left+(r.right-r.left)*(x+1)/TrackingPattern::columns);
    const int b=std::max(t+1,r.top+(r.bottom-r.top)*(y+1)/TrackingPattern::rows);
    // Four corner/inner samples approximate a small cell without walking a full patch.
    const int x0=l+(rr-l-1)/4,x1=rr-1-(rr-l-1)/4;
    const int y0=t+(b-t-1)/4,y1=b-1-(b-t-1)/4;
    const uint8_t a=data[size_t(y0)*stride+x0],b0=data[size_t(y0)*stride+x1],
        c=data[size_t(y1)*stride+x0],d=data[size_t(y1)*stride+x1];
    if(samples){samples[0]=a;samples[1]=b0;samples[2]=c;samples[3]=d;}
    return (int(a)+b0+c+d+2)/4;
}
using GlyphSamples=std::array<uint8_t,TrackingPattern::columns*TrackingPattern::rows*4>;
inline TrackingPattern::Ink describeInk(GlyphSamples const& raw){
    // Estimate a coherent local background from perimeter samples. This
    // distinguishes white glyph interiors from their darker outline on a
    // cyan selection bar. No full-resolution pixel scan is needed.
    std::array<unsigned,32> count{},sum{};
    unsigned edge=0;
    for(int y=0;y<TrackingPattern::rows;++y)for(int x=0;x<TrackingPattern::columns;++x){
        if(y!=0&&y!=TrackingPattern::rows-1&&x!=0&&x!=TrackingPattern::columns-1)continue;
        size_t at=size_t(y*TrackingPattern::columns+x)*4;
        for(unsigned i=0;i<4;++i){unsigned v=raw[at+i];++count[v/8];sum[v/8]+=v;++edge;}
    }
    auto bin=std::max_element(count.begin(),count.end())-count.begin();
    TrackingPattern::Ink ink;
    if(!edge||count[bin]*5<edge)return ink; // require a coherent background
    const int background=int(sum[bin]/count[bin]);
    for(size_t i=0;i<ink.dark.size();++i){
        int dark=0,light=0;
        for(unsigned j=0;j<4;++j){
            int delta=int(raw[i*4+j])-background;
            dark+=std::max(0,-delta-8);light+=std::max(0,delta-8);
        }
        ink.dark[i]=uint8_t((dark+2)/4);ink.light[i]=uint8_t((light+2)/4);
    }
    ink.valid=true;return ink;
}
template<size_t N>
inline double inkCorrelation(std::array<uint8_t,N> const& a,std::array<uint8_t,N> const& b){
    double sa=0,sb=0,aa=0,bb=0,ab=0;
    for(size_t i=0;i<N;++i){double x=a[i],y=b[i];sa+=x;sb+=y;aa+=x*x;bb+=y*y;ab+=x*y;}
    const double va=aa-sa*sa/N,vb=bb-sb*sb/N;
    // Do not match blank or nearly uniform polarity masks.
    if(va<N*16.0||vb<N*16.0)return -1;
    return std::clamp((ab-sa*sb/N)/std::sqrt(va*vb),-1.,1.);
}
inline TrackingPattern makePattern(const uint8_t* data,int w,int h,int stride,PixelRect r){
    TrackingPattern p;
    if(!data||stride<w||!inside(r,w,h)||r.right-r.left<3||r.bottom-r.top<5||
        uint64_t(r.right-r.left)*(r.bottom-r.top)>2097152)return p;
    p.width=r.right-r.left;p.height=r.bottom-r.top;
    // Contrast pairs are a cheap prefilter for moving candidates, not exact
    // pixel checks. Uniform background and foreground brightness shifts pass.
    for(int iy=0;iy<3;++iy)for(int ix=0;ix<4;++ix){
        int l=p.width*ix/4,t=p.height*iy/3,rr=p.width*(ix+1)/4,b=p.height*(iy+1)/3;
        int lo=255,hi=0;TrackingPattern::Anchor a{};
        // Bound anchor extraction even for very large title lettering.
        int sx=std::max(1,(rr-l)/64),sy=std::max(1,(b-t)/64);
        for(int y=t;y<b;y+=sy)for(int x=l;x<rr;x+=sx){
            int v=data[size_t(r.top+y)*stride+r.left+x];
            if(v<=lo){lo=v;a.lx=x;a.ly=y;}
            if(v>=hi){hi=v;a.hx=x;a.hy=y;}
        }
        if(hi-lo>=22){a.contrast=hi-lo;p.anchors[p.anchorCount++]=a;}
    }
    double square=0;GlyphSamples samples{};
    for(int y=0;y<TrackingPattern::rows;++y)for(int x=0;x<TrackingPattern::columns;++x){
        const size_t at=size_t(y)*TrackingPattern::columns+x;
        int v=shapeSample(data,stride,r,x,y,samples.data()+at*4);
        p.cells[at]=uint8_t(v);p.sum+=v;square+=v*v;
    }
    p.ink=describeInk(samples);
    p.variance=square-p.sum*p.sum/p.cells.size();
    p.valid=p.anchorCount>=1&&p.variance>=p.cells.size()*25.0;
    return p;
}
inline double shapeScore(const TrackingPattern& p,const uint8_t* data,int w,int h,int stride,PixelRect r,
                         bool search=false){
    if(!p.valid||!data||stride<w||!inside(r,w,h)||r.right-r.left!=p.width||r.bottom-r.top!=p.height)return -1;
    unsigned same=0,inverted=0;
    const bool useAnchors=search&&p.anchorCount>=4;
    if(useAnchors){
        for(unsigned i=0;i<p.anchorCount;++i){
            auto const& a=p.anchors[i];
            int d=int(data[size_t(r.top+a.hy)*stride+r.left+a.hx])-data[size_t(r.top+a.ly)*stride+r.left+a.lx];
            const int threshold=std::max(7,a.contrast/6);
            if(d>=threshold)++same;else if(d<=-threshold)++inverted;
        }
        if(same*2<p.anchorCount&&inverted*2<p.anchorCount)return -1;
    }
    double sum=0,square=0,cross=0;
    for(int y=0;y<TrackingPattern::rows;++y)for(int x=0;x<TrackingPattern::columns;++x){
        int v=shapeSample(data,stride,r,x,y);
        sum+=v;square+=v*v;cross+=v*p.cells[size_t(y)*TrackingPattern::columns+x];
    }
    const double n=double(p.cells.size()),variance=square-sum*sum/n;
    if(variance<n*16.0)return -1;
    const double signedScore=std::clamp((cross-p.sum*sum/n)/std::sqrt(p.variance*variance),-1.,1.);
    if(signedScore>=0)return !useAnchors||same*2>=p.anchorCount?signedScore:-1;
    // Existing positive matching and all caller thresholds remain unchanged.
    // Only a strongly inverted pattern can enter the opposite-ink comparison.
    if(signedScore>-.60||(useAnchors&&inverted*2<p.anchorCount))return -1;
    double score=-signedScore;
    if(score<.95&&p.ink.valid){
        GlyphSamples samples{};
        for(int y=0;y<TrackingPattern::rows;++y)for(int x=0;x<TrackingPattern::columns;++x)
            shapeSample(data,stride,r,x,y,samples.data()+size_t(y*TrackingPattern::columns+x)*4);
        const auto ink=describeInk(samples);
        if(ink.valid){
            score=std::max(score,inkCorrelation(p.ink.dark,ink.light));
            score=std::max(score,inkCorrelation(p.ink.light,ink.dark));
        }
    }
    return score;
}
inline bool matches(const TrackingPattern& p,const uint8_t* data,int w,int h,int stride,PixelRect r){
    return shapeScore(p,data,w,h,stride,r)>=0.84;
}
// Prefer a strong stationary shape, otherwise find the strongest spatial
// candidate. Neighboring pixels of the same match are not separate objects.
template<class Eligible>
std::optional<PixelRect> locate(const TrackingPattern& p,const uint8_t* data,int w,int h,int stride,
        PixelRect origin,Eligible&& eligible,int radius=16,int axial=64){
    if(!p.valid)return {};
    const double stationary=shapeScore(p,data,w,h,stride,origin);
    if(stationary>=0.90&&eligible(origin))return origin;
    struct Hit {PixelRect bounds;double score;};
    std::vector<Hit> hits;hits.reserve(32);
    auto tryAt=[&](int dx,int dy){
        auto r=shift(origin,dx,dy);
        double score=(dx||dy)?shapeScore(p,data,w,h,stride,r,true):stationary;
        if(score>=0.84&&eligible(r))hits.push_back({r,score});
    };
    radius=std::clamp(radius,0,24);axial=std::clamp(axial,radius,128);
    for(int dy=-radius;dy<=radius;++dy)for(int dx=-radius;dx<=radius;++dx)tryAt(dx,dy);
    for(int d=radius+1;d<=axial;++d){tryAt(d,0);tryAt(-d,0);tryAt(0,d);tryAt(0,-d);}
    if(hits.empty())return {};
    const auto best=std::max_element(hits.begin(),hits.end(),[](auto const& a,auto const& b){return a.score<b.score;});
    for(auto const& h: hits)
        if((std::abs(h.bounds.left-best->bounds.left)>2||std::abs(h.bounds.top-best->bounds.top)>2)&&
            h.score>=best->score-0.035)return {};
    return best->bounds;
}
}
