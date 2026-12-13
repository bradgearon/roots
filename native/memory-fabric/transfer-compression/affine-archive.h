#pragma once
#include "affine-program.h"
#include <array>
#include <ostream>
namespace roots::memory::affine::archive {
namespace p=program;
// RAX1 is little-endian, sequential, and bounded by the RAG1 stage
// geometry. FNV-1a detects accidental corruption; not authentication.
inline constexpr u64 seed=14695981039346656037ull,prime=1099511628211ull;
inline void hash_bytes(u64& h,const unsigned char* b,size_t n){for(size_t i=0;i<n;++i){h^=b[i];h*=prime;}}
inline void write_bytes(std::ostream& out,const unsigned char* b,size_t n){
    if(!out.write(reinterpret_cast<const char*>(b),std::streamsize(n)))throw std::runtime_error("RAX1 write");
}
inline void read_bytes(std::istream& in,unsigned char* b,size_t n){
    if(!in.read(reinterpret_cast<char*>(b),std::streamsize(n)))throw std::invalid_argument("RAX1 truncated");
}
inline void encode32(unsigned char* b,word v){for(word j=0;j<4;++j)b[j]=static_cast<unsigned char>(v>>(8*j));}
inline word decode32(const unsigned char* b){return word(b[0])|(word(b[1])<<8)|(word(b[2])<<16)|(word(b[3])<<24);}
inline void write32(std::ostream& out,word v,u64* h=nullptr){
    unsigned char b[4];encode32(b,v);if(h)hash_bytes(*h,b,4);write_bytes(out,b,4);
}
inline word read32(std::istream& in,u64* h=nullptr){
    unsigned char b[4];read_bytes(in,b,4);if(h)hash_bytes(*h,b,4);return decode32(b);
}
inline void write64(std::ostream& out,u64 v,u64* h=nullptr){write32(out,word(v),h);write32(out,word(v>>32),h);}
inline u64 read64(std::istream& in,u64* h=nullptr){const u64 lo=read32(in,h),hi=read32(in,h);return lo|(hi<<32);}
template<class F> inline void write_words(std::ostream& out,size_t count,F get,u64& hash){
    std::array<unsigned char,16384> b{};
    for(size_t i=0;i<count;){
        const size_t n=std::min(count-i,b.size()/4);
        for(size_t j=0;j<n;++j)encode32(b.data()+j*4,get(i+j));
        hash_bytes(hash,b.data(),n*4);write_bytes(out,b.data(),n*4);i+=n;
    }
}
template<class F> inline void read_words(std::istream& in,size_t count,F put,u64& hash){
    std::array<unsigned char,16384> b{};
    for(size_t i=0;i<count;){
        const size_t n=std::min(count-i,b.size()/4);
        read_bytes(in,b.data(),n*4);hash_bytes(hash,b.data(),n*4);
        for(size_t j=0;j<n;++j)put(i+j,decode32(b.data()+j*4));i+=n;
    }
}
inline u64 output_upper(word n){return u64(blocks(n))*16+4*((u64(n)+3)/4);}
class writer {
    std::ostream& out_;p::plan plan_;size_t next_=0;
public:
    writer(std::ostream& out,p::plan plan):out_(out),plan_(std::move(plan)){
        const unsigned char magic[]={'R','A','X','1'};write_bytes(out_,magic,4);write32(out_,1);
        auto b=p::serialize(plan_);write32(out_,word(b.size()));
        u64 h=seed;hash_bytes(h,b.data(),b.size());write_bytes(out_,b.data(),b.size());write64(out_,h);
    }
    void append(const image& w){
        if(next_>=plan_.stages().size())throw std::invalid_argument("RAX1 too many weights");
        const auto s=plan_.stages()[next_];const auto m=w.transform().get();
        if(w.count()!=u64(s.rows)*s.k||m.gain!=1||m.bias!=0)
            throw std::invalid_argument("RAX1 weight shape or transformed metadata");
        u64 h=seed,eb=0;const double error=w.transform().error_bound();std::memcpy(&eb,&error,8);
        write32(out_,w.count(),&h);write32(out_,word(m.exponent),&h);write64(out_,eb,&h);
        write32(out_,word(w.descriptors().size()),&h);write32(out_,word(w.payload().size()),&h);
        write_words(out_,w.descriptors().size()*4,[&](size_t i){
            const auto d=w.descriptors()[i/4];
            switch(i%4){case 0:return word(d.base);case 1:return d.stride;case 2:return d.offset;default:return d.bits;}
        },h);
        write_words(out_,w.payload().size(),[&](size_t i){return w.payload()[i];},h);
        write64(out_,h);++next_;
    }
    void finish(){
        if(next_!=plan_.stages().size())throw std::invalid_argument("RAX1 missing weights");
        out_.flush();if(!out_)throw std::runtime_error("RAX1 flush");
    }
};
class reader {
    std::istream& in_;p::plan plan_;size_t next_=0;
    static p::plan header(std::istream& in){
        unsigned char magic[4];read_bytes(in,magic,4);
        if(std::memcmp(magic,"RAX1",4)||read32(in)!=1)throw std::invalid_argument("RAX1 version");
        const word n=read32(in);
        if(n<16||n>16+32*36)throw std::invalid_argument("RAX1 schedule size");
        std::vector<unsigned char> b(n);read_bytes(in,b.data(),b.size());
        u64 h=seed;hash_bytes(h,b.data(),b.size());
        if(read64(in)!=h)throw std::invalid_argument("RAX1 schedule checksum");
        return p::deserialize(b);
    }
public:
    explicit reader(std::istream& in):in_(in),plan_(header(in)){}
    const p::plan& schedule()const{return plan_;}
    image next(u64 max_packed_bytes){
        if(next_>=plan_.stages().size())throw std::invalid_argument("RAX1 weight index");
        const auto s=plan_.stages()[next_];u64 h=seed;
        const word count=read32(in_,&h);const int exponent=p::signed32(read32(in_,&h));
        const u64 eb=read64(in_,&h);double error=0;std::memcpy(&error,&eb,8);
        const word nd=read32(in_,&h),np=read32(in_,&h);
        if(count!=u64(s.rows)*s.k||nd!=blocks(count)||np>(u64(count)+3)/4||
           !std::isfinite(error)||error<0)throw std::invalid_argument("RAX1 weight header");
        exponent_check(exponent);
        const u64 bytes=u64(nd)*16+u64(np)*4;
        if(bytes>max_packed_bytes)throw std::invalid_argument("RAX1 packed budget exceeded");
        std::vector<descriptor> desc(nd);std::vector<word> payload(np);
        read_words(in_,size_t(nd)*4,[&](size_t i,word v){
            auto& d=desc[i/4];
            switch(i%4){case 0:d.base=p::signed32(v);break;case 1:d.stride=v;break;case 2:d.offset=v;break;default:d.bits=v;}
        },h);
        read_words(in_,np,[&](size_t i,word v){payload[i]=v;},h);
        if(read64(in_)!=h)throw std::invalid_argument("RAX1 weight checksum");
        auto result=image::from_packed(count,exponent,error,std::move(desc),std::move(payload));
        ++next_;return result;
    }
    void finish(){
        if(next_!=plan_.stages().size()||in_.peek()!=std::char_traits<char>::eof()||in_.bad())
            throw std::invalid_argument("RAX1 missing/trailing data");
    }
};
}
