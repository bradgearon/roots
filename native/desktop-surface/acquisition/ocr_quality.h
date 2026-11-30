// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>
#include <cstddef>

namespace roots::surface {
struct TextEvidence {
    unsigned letters{},digits{},cjk{},punctuation{},symbols{},longestRepeat{};
};
inline bool cjkLetter(wchar_t c){
    return (c>=0x3041&&c<=0x3096)||(c>=0x30a1&&c<=0x30fa)||
        (c>=0x3400&&c<=0x9fff)||(c>=0xac00&&c<=0xd7af)||
        (c>=0xff66&&c<=0xff9d)||c==0x3005||c==0x3006;
}
// Tesseract may insert spaces between adjacent CJK glyphs on one pass
// and omit them on the next. Keep an identical content key for that text;
// preserve word separators in Latin and other alphabetic text.
inline std::wstring canonicalOcrText(std::wstring_view text){
    std::wstring out;bool space=false;
    for(wchar_t c:text){
        if(c==L' '||c==L'\t'||c==L'\r'||c==L'\n'||c==0x3000){space=!out.empty();continue;}
        if(space&&!(cjkLetter(out.back())&&cjkLetter(c)))out+=L' ';
        space=false;out+=c;
    }
    return out;
}
inline bool otherLetter(wchar_t c){
    return (c>=L'A'&&c<=L'Z')||(c>=L'a'&&c<=L'z')||
        (c>=0xc0&&c<=0x2af&&c!=0xd7&&c!=0xf7)||
        (c>=0x370&&c<=0x52f)||(c>=0x590&&c<=0x8ff)||
        (c>=0x900&&c<=0x1cff)||(c>=0x1e00&&c<=0x1fff)||
        (c>=0xff21&&c<=0xff3a)||(c>=0xff41&&c<=0xff5a);
}
inline TextEvidence textEvidence(std::wstring_view text){
    TextEvidence e;wchar_t prior=0;unsigned repeats=0;
    for(wchar_t c:text){
        if(c==L' '||c==L'\t'||c==L'\r'||c==L'\n'||c==0x3000)continue;
        if(c==prior)++repeats;else{prior=c;repeats=1;}
        e.longestRepeat=std::max(e.longestRepeat,repeats);
        if(cjkLetter(c)){++e.cjk;++e.letters;}
        else if(otherLetter(c))++e.letters;
        else if((c>=L'0'&&c<=L'9')||(c>=0xff10&&c<=0xff19))++e.digits;
        else if(std::wstring_view(L".,!?;:'\"-+/():[]%&").find(c)!=std::wstring_view::npos||
            (c>=0x3001&&c<=0x303f)||(c>=0xff01&&c<=0xff0f)||c==0x30fb||c==0x30fc||c==0x2026)
            ++e.punctuation;
        else ++e.symbols;
    }
    return e;
}
// Recognition confidence is evidence, not a language detector. Keep numbers
// and legitimate one-character CJK labels in Experience. Never send numbers,
// punctuation-only or likely decorative OCR fragments to translation.
inline bool plausibleOcr(std::wstring_view text,float confidence,int w,int h,float detectorScore=0.f){
    auto e=textEvidence(text);
    if(w<3||h<5||w>8192||h>(detectorScore>=.65f?1024:256)||e.letters+e.digits==0)return false;
    if(e.symbols>e.letters+e.digits||e.longestRepeat>=7)return false;
    if(confidence>=0){
        const float minimum=e.cjk?(e.letters==1?55.f:42.f):
            e.letters?(e.letters<=2?75.f:60.f):45.f;
        if(confidence<(detectorScore>=.70f&&e.cjk>=2?std::max(28.f,minimum-12.f):minimum))return false;
    }
    // Very long thin rules are often recognized as rows of letters.
    if(w>h*60&&e.letters+e.digits<5)return false;
    return true;
}
inline bool translationCandidate(std::wstring_view text,float confidence,bool optical,float detectorScore=0.f){
    auto e=textEvidence(text);
    if(!e.letters||e.symbols>e.letters||e.longestRepeat>=7)return false;
    if(!optical)return true;
    // Environmental texture can produce short, plausible-looking CJK strings.
    // Require corroborating recognition when neural region evidence is weak;
    // keep high-confidence short nameplates and strong longer title regions.
    const bool weakRegion=detectorScore>0.f&&detectorScore<.65f;
    if(confidence<0&&weakRegion)return false;
    if(e.cjk){
        if(confidence<0)return true;
        if(e.letters==1)return confidence>=(weakRegion?85.f:65.f);
        if(e.cjk*2<e.letters)return confidence>=65.f;
        if(weakRegion)return confidence>=(e.letters<=3?78.f:65.f);
        if(detectorScore>0.f&&e.letters==2)return confidence>=(detectorScore>=.80f?55.f:65.f);
        return confidence>=(detectorScore>=.80f?45.f:52.f);
    }
    if(e.letters<=1)return false; // isolated Latin glyph/button icon
    if(e.symbols+e.punctuation>e.letters&&e.letters<5)return false;
    return confidence<0||confidence>=(weakRegion?80.f:e.letters<=3?78.f:65.f);
}
// Small, transient, contrast-normalized region signature. Not a screenshot;
// no bytes from the frame are persisted or sent over the network. Use both
// the normalized intensity pattern and absolute brightness to distinguish a
// changed label from a quiet backdrop. Only compare identical source bounds.
struct RegionSignature {
    std::array<uint8_t,128> cells{};
    unsigned contrast{},mean{};
    bool valid=false;
};
inline RegionSignature signature(const uint8_t* pixels,int w,int h,int stride,
    int l,int t,int r,int b){
    if(!pixels||w<=0||h<=0||stride<w||l<0||t<0||r>w||b>h||r-l<4||b-t<5)return {};
    RegionSignature out;
    std::array<unsigned,128> raw{};
    unsigned low=255,high=0,sum=0;
    for(int y=0;y<8;++y)for(int x=0;x<16;++x){
        const int x0=l+(r-l)*x/16,x1=std::max(x0+1,l+(r-l)*(x+1)/16);
        const int y0=t+(b-t)*y/8,y1=std::max(y0+1,t+(b-t)*(y+1)/8);
        unsigned value=0,count=0;
        for(int yy=y0;yy<std::min(b,y1);yy+=std::max(1,(y1-y0)/4))
            for(int xx=x0;xx<std::min(r,x1);xx+=std::max(1,(x1-x0)/4)){
                value+=pixels[std::size_t(yy)*stride+xx];++count;
            }
        if(!count)return {};
        value/=count;raw[y*16+x]=value;
        low=std::min(low,value);high=std::max(high,value);sum+=value;
    }
    out.mean=sum/128;out.contrast=high-low;
    if(out.contrast<22)return {};
    for(size_t i=0;i<raw.size();++i)
        out.cells[i]=static_cast<uint8_t>((raw[i]-low)*255/out.contrast);
    out.valid=true;return out;
}
inline bool sameSignature(const RegionSignature& a,const RegionSignature& b){
    if(!a.valid||!b.valid||std::abs(int(a.mean)-int(b.mean))>24||
       std::abs(int(a.contrast)-int(b.contrast))>35)return false;
    unsigned distance=0,changed=0;
    for(size_t i=0;i<a.cells.size();++i){
        const auto delta=unsigned(std::abs(int(a.cells[i])-int(b.cells[i])));
        distance+=delta;changed+=delta>48;
    }
    return distance<=128*11&&changed<=9;
}
}
