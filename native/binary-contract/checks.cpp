// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
// Independent C++17 fixture reader, not a production Mesh implementation.
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using Bytes = std::vector<std::uint8_t>;
static void check(bool ok,const char* why) { if(!ok) throw std::runtime_error(why); }
static std::uint64_t le(const Bytes& b,std::size_t off,unsigned count) {
    check(count<=8 && off<=b.size() && count<=b.size()-off,"bounds");
    std::uint64_t n=0; for(unsigned i=0;i<count;++i) n|=std::uint64_t(b[off+i])<<(8*i);
    return n;
}
static Bytes fixture(const std::filesystem::path& path) {
    std::ifstream f(path); std::string text; check(bool(f>>text),"fixture unavailable");
    check(text.size()%2==0,"hex length");
    auto nibble=[](char c)->unsigned { if(c>='0'&&c<='9') return c-'0';
        if(c>='a'&&c<='f')return c-'a'+10;throw std::runtime_error("hex digit"); };
    Bytes b; for(std::size_t i=0;i<text.size();i+=2)b.push_back(std::uint8_t(nibble(text[i])*16+nibble(text[i+1])));
    return b;
}
static void frame(const Bytes& b,std::uint16_t type) {
    check(b.size()>=20&&b[0]=='R'&&b[1]=='B'&&b[2]=='I'&&b[3]=='N',"frame magic");
    check(le(b,4,2)==1&&le(b,6,2)==type&&le(b,8,2)==1&&le(b,10,2)==0,"frame profile");
    check(le(b,12,4)==b.size()-20&&le(b,16,4)==b.size()-20,"frame lengths");
}
static void dictionary(const Bytes& b) {
    frame(b,0x0101); check(b.size()==105,"dictionary size");
    for(unsigned i=0;i<16;++i)check(b[20+i]==i+1,"UUID order");
    check(le(b,36,8)==7&&le(b,44,4)==2,"revision/count");
    check(le(b,48,2)==1&&le(b,50,2)==32,"TLS ref");
    for(unsigned i=52;i<84;++i)check(b[i]==0x11,"identity bytes");
    check(le(b,84,2)==4&&le(b,86,2)==17,"DID ref");
    check(std::string(b.begin()+88,b.end())=="did:example:alice","DID bytes");
}
static void peer_set(const Bytes& b,const Bytes& d) {
    frame(b,0x0102);check(b.size()==56,"set size");
    check(std::equal(b.begin()+20,b.begin()+44,d.begin()+20),"scope/revision match");
    check(le(b,44,4)==2&&le(b,48,4)==1&&le(b,52,4)==2,"reference indexes");
}
static void inventory(const Bytes& b) {
    frame(b,0x0301);check(b.size()==127,"inventory size");
    check(le(b,20,4)==3&&le(b,24,2)==2&&le(b,26,2)==1,"inventory prefix");
    auto row=[&](unsigned r,unsigned hash,unsigned demand,unsigned n,unsigned offset) {
        check(std::all_of(b.begin()+r,b.begin()+r+32,[&](auto x){return x==hash;}),"raw ID");
        check(le(b,r+32,2)==demand&&b[r+37]==0,"demand/reserved");
        check(le(b,r+38,2)==n&&le(b,r+40,4)==offset,"arena reference");
    };
    row(28,0x22,5,5,96);row(72,0x33,1000,6,101);
    check(b[62]=='e'&&b[63]=='n'&&b[64]==0&&b[106]=='j'&&b[107]=='p'&&b[108]=='n',"language bytes");
    check(std::string(b.begin()+116,b.begin()+121)=="hello","topic 1");
    const Bytes jp={0xe6,0x97,0xa5,0xe6,0x9c,0xac};
    check(std::equal(b.begin()+121,b.end(),jp.begin(),jp.end()),"topic 2");
}
int main(int argc,char** argv) {
    try {
        check(argc==2,"fixture path");
        const std::filesystem::path root=argv[1];
        auto d=fixture(root/"mesh-dictionary.hex");
        dictionary(d);peer_set(fixture(root/"mesh-peer-set.hex"),d);
        auto i=fixture(root/"knowledge-inventory.hex");inventory(i);
        i.pop_back();bool rejected=false;try{inventory(i);}catch(const std::exception&){rejected=true;}
        check(rejected,"truncated fixture");
        std::cout<<"Independent C++ Roots binary fixtures passed.\n";
        return 0;
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
}
