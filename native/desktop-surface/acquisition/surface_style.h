// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstddef>
#include <string_view>

namespace roots::surface {
struct TextStyle {
    uint32_t foreground{},background{};
    uint16_t font16{};
    bool valid=false;
    // Pixel coordinates of the measured glyph ink, not the entire UI control.
    int inkLeft{},inkTop{},inkRight{},inkBottom{};
    int fitRight{}; // verified spare space, separate from the original glyph mask
};
inline unsigned glyphEm16(int inkHeight,std::wstring_view text) {
    // A CJK glyph occupies more of its em than Latin capitals or x-height.
    bool cjk=false,capital=false,descender=false;
    for(wchar_t c:text){
        cjk|=(c>=0x3000&&c<=0x9fff)||(c>=0xac00&&c<=0xd7af);
        capital|=(c>=L'A'&&c<=L'Z')||(c>=L'0'&&c<=L'9')||
            c==L'b'||c==L'd'||c==L'f'||c==L'h'||c==L'k'||c==L'l'||c==L't';
        descender|=c==L'g'||c==L'j'||c==L'p'||c==L'q'||c==L'y';
    }
    const unsigned coverage=cjk?88u:capital&&descender?88u:capital?73u:descender?71u:57u;
    return std::clamp<unsigned>((unsigned(inkHeight)*1600u+coverage/2)/coverage,64u,4096u);
}
// Use a readable translucent backing for a recognized neural text region
// when scenery makes the normal solid-background sampling unreliable.
inline TextStyle detectedTextStyle(int l,int t,int r,int b,std::wstring_view text){
    if(l<0||t<0||r-l<3||b-t<5||b-t>1024||text.empty())return {};
    return {0xfff9f5e9u,0xe0202530u,static_cast<uint16_t>(glyphEm16(b-t,text)),true,l,t,r,b,r};
}
// Read bounded pixels within a verified visible, unmasked rectangle.
// Foreground candidates use contrast and support; the perimeter color must
// be coherent enough to safely replace the glyph region with a solid mask.
inline TextStyle sampleStyle(const uint8_t* bgra,int width,int height,int stride,
    int left,int top,int right,int bottom,std::wstring_view text=L"",int margin=0) {
    if(!bgra||width<=0||height<=0||stride<width*4||left<0||top<0||right>width||bottom>height||
       right-left<3||bottom-top<4||bottom-top>256)return {};
    struct Bin{unsigned n{},r{},g{},b{};};
    std::array<Bin,4096> edge{},inside{};
    auto add=[](auto& bins,const uint8_t* pixel){
        const unsigned b=pixel[0],g=pixel[1],r=pixel[2];
        auto& v=bins[((r>>4)<<8)|((g>>4)<<4)|(b>>4)];
        ++v.n;v.r+=r;v.g+=g;v.b+=b;
    };
    auto pixel=[&](int x,int y){return bgra+std::size_t(y)*stride+x*4;};
    // OCR boxes often hug the glyph ink. Sample a tiny surrounding ring
    // when the caller verified that it lies on-screen and outside all masks.
    margin=std::clamp(margin,0,4);
    int el=std::max(0,left-margin),et=std::max(0,top-margin),
        er=std::min(width,right+margin),eb=std::min(height,bottom+margin);
    unsigned edgeCount=0;
    for(int i=0;i<32;++i){
        const int x=el+(er-el-1)*i/31;
        add(edge,pixel(x,et));add(edge,pixel(x,eb-1));edgeCount+=2;
    }
    for(int i=0;i<16;++i){
        const int y=et+(eb-et-1)*i/15;
        add(edge,pixel(el,y));add(edge,pixel(er-1,y));edgeCount+=2;
    }
    auto dominant=std::max_element(edge.begin(),edge.end(),[](auto const& a,auto const& b){return a.n<b.n;});
    if(!dominant->n)return {};
    const int br=int(dominant->r/dominant->n),bg=int(dominant->g/dominant->n),bb=int(dominant->b/dominant->n);
    auto distance=[](int r,int g,int b,int r2,int g2,int b2){
        return std::abs(r-r2)+std::abs(g-g2)+std::abs(b-b2);
    };
    unsigned coherent=0;
    for(auto const& v:edge)if(v.n&&distance(int(v.r/v.n),int(v.g/v.n),int(v.b/v.n),br,bg,bb)<=54)coherent+=v.n;
    if(coherent*100<edgeCount*38)return {};
    const int dx=std::max(1,(right-left)/128),dy=std::max(1,(bottom-top)/64);
    for(int y=top;y<bottom;y+=dy)for(int x=left;x<right;x+=dx)add(inside,pixel(x,y));
    unsigned score=0;uint32_t foreground=0;int fr=0,fg=0,fb=0;
    for(auto const& v:inside){
        if(v.n<2)continue;
        int r=int(v.r/v.n),g=int(v.g/v.n),b=int(v.b/v.n);
        unsigned contrast=unsigned(distance(r,g,b,br,bg,bb));
        if(contrast<60)continue;
        unsigned merit=v.n*contrast*std::max(1u,contrast/64u);
        if(merit>score){score=merit;fr=r;fg=g;fb=b;foreground=0xff000000u|(unsigned(r)<<16)|(unsigned(g)<<8)|unsigned(b);}
    }
    if(!score)return {};
    const int separation=distance(fr,fg,fb,br,bg,bb);
    const int threshold=std::max(24,separation/4);
    int il=right,it=bottom,ir=left,ib=top;unsigned hits=0;
    // Dense measurement for ordinary text regions. Bound work on large labels.
    const int sx=std::max(1,(right-left)/512),sy=std::max(1,(bottom-top)/128);
    for(int y=top;y<bottom;y+=sy)for(int x=left;x<right;x+=sx){
        auto p=pixel(x,y);
        if(distance(p[2],p[1],p[0],br,bg,bb)<threshold||
           distance(p[2],p[1],p[0],fr,fg,fb)>separation*3/4)continue;
        il=std::min(il,x);it=std::min(it,y);ir=std::max(ir,std::min(right,x+sx));
        ib=std::max(ib,std::min(bottom,y+sy));++hits;
    }
    if(hits<3||ir-il<2||ib-it<3)return {};
    // A nearly full solid block is not text ink. Keep originals on uncertain
    // pictures/controls rather than paint an arbitrary rectangle.
    const auto samples=((right-left+sx-1)/sx)*((bottom-top+sy-1)/sy);
    if(hits*100u>unsigned(samples)*75u)return {};
    return {foreground,0xff000000u|(unsigned(br)<<16)|(unsigned(bg)<<8)|unsigned(bb),
        static_cast<uint16_t>(glyphEm16(ib-it,text)),true,il,it,ir,ib,ir};
}
}
