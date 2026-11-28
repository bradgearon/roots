// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>

namespace roots::surface {
struct TextStyle {
    uint32_t foreground{},background{};
    uint16_t font16{};
    bool valid=false;
};
// Read only bounded pixels within a verified visible, unmasked rectangle.
// A dominant perimeter/background and a contrasting inner cluster are required.
// Estimates colors, not original font identity or the hidden background.
inline TextStyle sampleStyle(const uint8_t* bgra,int width,int height,int stride,
    int left,int top,int right,int bottom) {
    if(!bgra||width<=0||height<=0||stride<width*4||left<0||top<0||right>width||bottom>height||
       right-left<3||bottom-top<4||bottom-top>256)return {};
    struct Bin{unsigned n{},r{},g{},b{};};
    std::array<Bin,4096> edge{},inside{};
    auto add=[](auto& bins,const uint8_t* pixel){
        const unsigned b=pixel[0],g=pixel[1],r=pixel[2];
        auto& v=bins[((r>>4)<<8)|((g>>4)<<4)|(b>>4)];
        ++v.n;v.r+=r;v.g+=g;v.b+=b;
    };
    unsigned edgeCount=0;
    for(int i=0;i<32;++i){
        const int x=left+(right-left-1)*i/31;
        add(edge,bgra+size_t(top)*stride+x*4);
        add(edge,bgra+size_t(bottom-1)*stride+x*4);edgeCount+=2;
    }
    for(int i=0;i<16;++i){
        const int y=top+(bottom-top-1)*i/15;
        add(edge,bgra+size_t(y)*stride+left*4);
        add(edge,bgra+size_t(y)*stride+(right-1)*4);edgeCount+=2;
    }
    auto dominant=std::max_element(edge.begin(),edge.end(),[](auto const& a,auto const& b){return a.n<b.n;});
    if(dominant->n*100<edgeCount*40)return {};
    const int br=int(dominant->r/dominant->n),bg=int(dominant->g/dominant->n),bb=int(dominant->b/dominant->n);
    const int dx=std::max(1,(right-left)/64),dy=std::max(1,(bottom-top)/32);
    for(int y=top;y<bottom;y+=dy)for(int x=left;x<right;x+=dx)
        add(inside,bgra+size_t(y)*stride+x*4);
    unsigned score=0;uint32_t foreground=0;
    for(auto const& v:inside){
        if(v.n<2)continue;
        int r=int(v.r/v.n),g=int(v.g/v.n),b=int(v.b/v.n);
        unsigned contrast=unsigned(std::abs(r-br)+std::abs(g-bg)+std::abs(b-bb));
        if(contrast<100)continue;
        unsigned merit=v.n*contrast;
        if(merit>score){score=merit;foreground=0xff000000u|(unsigned(r)<<16)|(unsigned(g)<<8)|unsigned(b);}
    }
    if(!score)return {};
    const unsigned font=std::clamp<unsigned>(unsigned((bottom-top)*16),64,4096);
    return {foreground,0xff000000u|(unsigned(br)<<16)|(unsigned(bg)<<8)|unsigned(bb),
        static_cast<uint16_t>(font),true};
}
}
