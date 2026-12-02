// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#pragma once
#include <cstdint>
#include <istream>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>
#include <utility>
#include <stdexcept>
namespace roots::surface::pipe {
inline constexpr uint16_t observation=0x0502,sceneBegin=0x0503,sceneItem=0x0504,sceneEnd=0x0505,epoch=0x0506,contentBatch=0x0507;
inline constexpr size_t maxFrame=262144;
inline void put(std::string& b,uint64_t v,unsigned n){for(unsigned i=0;i<n;++i)b.push_back(char((v>>(i*8))&255));}
inline uint64_t get(std::string_view b,size_t at,unsigned n){
    if(n>8||at>b.size()||n>b.size()-at)throw std::runtime_error("Native pipe bounds");
    uint64_t v=0;for(unsigned i=0;i<n;++i)v|=uint64_t(static_cast<unsigned char>(b[at+i]))<<(8*i);return v;
}
inline std::string frame(uint16_t type,std::string_view core){
    if(core.size()>maxFrame-20)throw std::runtime_error("Native pipe frame size");
    std::string out;out.reserve(20+core.size());out="RBIN";put(out,1,2);put(out,type,2);put(out,1,2);put(out,0,2);
    put(out,core.size(),4);put(out,core.size(),4);out.append(core);return out;
}
inline bool read(std::istream& in,uint16_t& type,std::string& core){
    char head[20];in.read(head,20);
    if(in.gcount()==0&&in.eof())return false;
    if(in.gcount()!=20)throw std::runtime_error("Truncated native pipe header");
    std::string_view h(head,20);const auto size=get(h,12,4);
    if(h.substr(0,4)!="RBIN"||get(h,4,2)!=1||get(h,8,2)!=1||get(h,10,2)!=0||
        size!=get(h,16,4)||size>maxFrame-20)throw std::runtime_error("Unsupported native pipe record");
    type=static_cast<uint16_t>(get(h,6,2));core.resize(static_cast<size_t>(size));
    if(size&&!in.read(core.data(),static_cast<std::streamsize>(size)))throw std::runtime_error("Truncated native pipe record");
    return true;
}
inline std::string begin(uint32_t pid,uint64_t created,uint64_t window){
    std::string c;put(c,pid,4);put(c,created,8);put(c,window,8);return frame(sceneBegin,c);
}
inline std::string item(uint64_t id,int32_t x,int32_t y,int32_t width,int32_t height,uint16_t font,
        uint32_t fg,uint32_t bg,std::string_view text){
    if(text.empty()||text.size()>8192)throw std::runtime_error("Native scene text size");
    std::string c;put(c,id,8);put(c,uint32_t(x),4);put(c,uint32_t(y),4);put(c,uint32_t(width),4);put(c,uint32_t(height),4);
    put(c,text.size(),2);put(c,font,2);put(c,fg,4);put(c,bg,4);c.append(text);return frame(sceneItem,c);
}
inline std::string observed(uint8_t kind,uint64_t session,uint32_t pid,uint64_t created,uint64_t window,
        int64_t startUtc,int64_t endUtc,int64_t startMono,int64_t endMono,int32_t l,int32_t t,int32_t r,int32_t b,
        std::string_view process,std::string_view text){
    if(kind<1||kind>4||process.empty()||process.size()>512||text.empty()||text.size()>8192)
        throw std::runtime_error("Native observation bounds");
    std::string c;put(c,kind,1);put(c,0,3);put(c,session,8);put(c,pid,4);put(c,created,8);put(c,window,8);
    put(c,uint64_t(startUtc),8);put(c,uint64_t(endUtc),8);put(c,uint64_t(startMono),8);put(c,uint64_t(endMono),8);
    put(c,uint32_t(l),4);put(c,uint32_t(t),4);put(c,uint32_t(r),4);put(c,uint32_t(b),4);
    put(c,process.size(),2);put(c,text.size(),2);c.append(process);c.append(text);return frame(observation,c);
}
inline std::string epochCore(std::string_view value){
    if(value=="-")return std::string(1,'\0');
    if(value.size()!=32)throw std::runtime_error("Invalid epoch");
    auto nib=[](char c)->uint8_t{if(c>='0'&&c<='9')return uint8_t(c-'0');if(c>='a'&&c<='f')return uint8_t(c-'a'+10);throw std::runtime_error("Invalid epoch");};
    std::string c(1,'\1');for(size_t i=0;i<32;i+=2)c.push_back(char(nib(value[i])*16+nib(value[i+1])));return c;
}
inline std::string epochValue(std::string_view c){
    if(c.size()==1&&c[0]==0)return "-";
    if(c.size()!=17||c[0]!=1)throw std::runtime_error("Invalid epoch");
    std::string s;constexpr char digits[]="0123456789abcdef";
    for(size_t i=1;i<c.size();++i){auto b=static_cast<unsigned char>(c[i]);s+=digits[b>>4];s+=digits[b&15];}return s;
}
// Returns views into the exact received buffer. Caller converts to native
// UTF-16 only at the overlay boundary, after validating the entire batch.
inline std::vector<std::pair<std::string_view,std::string_view>> pairs(std::string_view c){
    if(c.size()<4||get(c,2,2)!=0||get(c,0,2)<1||get(c,0,2)>256)throw std::runtime_error("Content batch header");
    std::vector<std::pair<std::string_view,std::string_view>> out;
    const auto count=get(c,0,2);size_t at=4;
    for(size_t i=0;i<count;++i){
        const auto a=get(c,at,2),b=get(c,at+2,2);at+=4;
        if(a<1||a>8192||b>8192||at>c.size()||a+b>c.size()-at)throw std::runtime_error("Content batch bounds");
        auto source=c.substr(at,a),replacement=c.substr(at+a,b);at+=static_cast<size_t>(a+b);
        if(source.find('\0')!=std::string_view::npos||replacement.find('\0')!=std::string_view::npos)throw std::runtime_error("Content batch NUL");
        out.emplace_back(source,replacement);
    }
    if(at!=c.size())throw std::runtime_error("Trailing content bytes");return out;
}
}
