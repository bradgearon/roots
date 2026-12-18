#pragma once
// Portable SHA-256 (FIPS 180-4). Streaming bounded scratch, no Android
// private libcrypto dependency. Digests authenticate content against the
// trusted manifest; they are not signatures or a trust establishment.
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <algorithm>
namespace roots::mobile {
class Sha256 {
    std::array<uint32_t,8> h_{0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    std::array<uint8_t,64> block_{};
    uint64_t bytes_=0;size_t used_=0;bool finished_=false;
    static constexpr uint32_t k_[64]={
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    void compress(const uint8_t* p){
        uint32_t w[64];
        for(unsigned i=0;i<16;++i)w[i]=(uint32_t(p[4*i])<<24)|(uint32_t(p[4*i+1])<<16)|(uint32_t(p[4*i+2])<<8)|p[4*i+3];
        for(unsigned i=16;i<64;++i){
            auto a=w[i-15],b=w[i-2];
            w[i]=w[i-16]+(std::rotr(a,7)^std::rotr(a,18)^(a>>3))+w[i-7]+(std::rotr(b,17)^std::rotr(b,19)^(b>>10));
        }
        auto [a,b,c,d,e,f,g,h]=h_;
        for(unsigned i=0;i<64;++i){
            uint32_t t1=h+(std::rotr(e,6)^std::rotr(e,11)^std::rotr(e,25))+((e&f)^(~e&g))+k_[i]+w[i];
            uint32_t t2=(std::rotr(a,2)^std::rotr(a,13)^std::rotr(a,22))+((a&b)^(a&c)^(b&c));
            h=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;
        }
        const uint32_t state[8]{a,b,c,d,e,f,g,h};for(unsigned i=0;i<8;++i)h_[i]+=state[i];
    }
public:
    void add(const void* data,size_t n){
        if(finished_||(n&&!data)||uint64_t(n)>UINT64_MAX/8-bytes_)throw std::invalid_argument("SHA256 extent");
        bytes_+=n;auto* p=static_cast<const uint8_t*>(data);
        if(used_&&n){const auto m=std::min(n,64-used_);std::memcpy(block_.data()+used_,p,m);
            used_+=m;p+=m;n-=m;if(used_==64){compress(block_.data());used_=0;}}
        while(n>=64){compress(p);p+=64;n-=64;}
        if(n){std::memcpy(block_.data(),p,n);used_=n;}
    }
    std::array<uint32_t,8> finish_words(){
        if(finished_)throw std::logic_error("SHA256 already finished");finished_=true;
        block_[used_++]=128;
        if(used_>56){std::fill(block_.begin()+used_,block_.end(),0);compress(block_.data());used_=0;}
        std::fill(block_.begin()+used_,block_.begin()+56,0);
        for(unsigned i=0;i<8;++i)block_[63-i]=uint8_t((bytes_*8)>>(8*i));
        compress(block_.data());return h_;
    }
    std::string finish(){
        const auto words=finish_words();
        constexpr char hex[]="0123456789abcdef";std::string result;result.reserve(64);
        for(auto word:words)for(int shift=28;shift>=0;shift-=4)result.push_back(hex[(word>>shift)&15]);
        return result;
    }
};
inline std::string sha256_file(const std::filesystem::path& p,uint64_t expected){
    if(std::filesystem::file_size(p)!=expected)throw std::runtime_error("SHA256 file extent");
    std::ifstream f(p,std::ios::binary);if(!f)throw std::runtime_error("SHA256 file open");
    Sha256 h;std::array<char,64*1024> block{};uint64_t read=0;
    while(read<expected){
        const auto n=size_t(std::min<uint64_t>(block.size(),expected-read));
        f.read(block.data(),std::streamsize(n));if(!f)throw std::runtime_error("SHA256 file read");
        h.add(block.data(),n);read+=n;
    }
    if(f.peek()!=std::char_traits<char>::eof()||std::filesystem::file_size(p)!=expected)throw std::runtime_error("SHA256 file changed");
    return h.finish();
}
}
