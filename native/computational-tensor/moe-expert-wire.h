#pragma once
// REX1: bounded expert request/result, no pointers or remote DMA keys.
// The transport must authenticate the peer and bind the model/session
// identity. The checksum detects corruption, not hostile modification.
#include "../memory-fabric/transfer-compression/affine-archive.h"
#include <sstream>
namespace roots::expert_wire {
namespace ar=roots::memory::affine::archive;
using u64=std::uint64_t;using u32=std::uint32_t;
struct binding {
    u64 session,generation;
    u32 layer,expert,projection,cols,rows;
};
inline bool equal(const binding& a,const binding& b){
    return a.session==b.session&&a.generation==b.generation&&a.layer==b.layer&&
        a.expert==b.expert&&a.projection==b.projection&&a.cols==b.cols&&a.rows==b.rows;
}
inline void check(const binding& b){
    if(!b.session||!b.generation||b.layer>4096||b.expert>=4096||b.projection>2||
       !b.cols||b.cols>8192||!b.rows||b.rows>8192)throw std::invalid_argument("REX1 binding");
}
inline std::string pack(const binding& b,u64 sequence,bool response,const std::vector<float>& values){
    static_assert(sizeof(float)==4&&std::numeric_limits<float>::is_iec559);
    check(b);
    if(!sequence||values.size()!=(response?b.rows:b.cols))throw std::invalid_argument("REX1 frame shape");
    std::ostringstream out(std::ios::binary|std::ios::out);
    ar::write_bytes(out,reinterpret_cast<const unsigned char*>("REX1"),4);
    u64 hash=ar::seed;
    ar::write32(out,1,&hash);ar::write32(out,response?1:0,&hash);
    ar::write64(out,b.session,&hash);ar::write64(out,b.generation,&hash);ar::write64(out,sequence,&hash);
    for(u32 n:{b.layer,b.expert,b.projection,b.cols,b.rows})ar::write32(out,n,&hash);
    ar::write32(out,u32(values.size()),&hash);
    ar::write_words(out,values.size(),[&](size_t i){
        if(!std::isfinite(values[i]))throw std::invalid_argument("REX1 nonfinite value");
        u32 v=0;std::memcpy(&v,&values[i],4);return v;
    },hash);
    ar::write64(out,hash);return out.str();
}
inline std::vector<float> parse(const std::string& bytes,const binding& expected,u64 sequence,bool response){
    check(expected);
    if(!sequence||bytes.size()!=68+4*size_t(response?expected.rows:expected.cols))
        throw std::invalid_argument("REX1 frame extent");
    std::istringstream in(bytes,std::ios::binary|std::ios::in);
    unsigned char magic[4];ar::read_bytes(in,magic,4);u64 hash=ar::seed;
    if(std::memcmp(magic,"REX1",4)||ar::read32(in,&hash)!=1||ar::read32(in,&hash)!=(response?1u:0u))
        throw std::invalid_argument("REX1 version or kind");
    binding b{};b.session=ar::read64(in,&hash);b.generation=ar::read64(in,&hash);
    const u64 seq=ar::read64(in,&hash);
    b.layer=ar::read32(in,&hash);b.expert=ar::read32(in,&hash);b.projection=ar::read32(in,&hash);
    b.cols=ar::read32(in,&hash);b.rows=ar::read32(in,&hash);
    const u32 n=ar::read32(in,&hash);
    if(!equal(b,expected)||seq!=sequence||n!=(response?b.rows:b.cols))
        throw std::invalid_argument("REX1 identity or sequence");
    std::vector<float> values(n);
    ar::read_words(in,n,[&](size_t i,u32 v){
        std::memcpy(&values[i],&v,4);
        if(!std::isfinite(values[i]))throw std::invalid_argument("REX1 nonfinite payload");
    },hash);
    if(ar::read64(in)!=hash||in.peek()!=std::char_traits<char>::eof())
        throw std::invalid_argument("REX1 checksum");
    return values;
}
// Single-owner synchronous service. Caller supplies an authorized binding
// and strictly increasing sequence. A failed callback publishes nothing.
class service {
    binding bound_;
    u64 last_=0;
public:
    explicit service(binding b):bound_(b){check(b);}
    template<class Execute> std::string call(const std::string& request,u64 sequence,Execute execute){
        if(sequence<=last_)throw std::invalid_argument("REX1 stale/replayed sequence");
        auto input=parse(request,bound_,sequence,false);
        auto result=execute(input);
        auto response=pack(bound_,sequence,true,result);
        last_=sequence;return response;
    }
};
inline void self_test(){
    binding b{1,1,0,7,1,3,2};
    service s(b);
    const auto req=pack(b,1,false,{1,2,3});
    auto fn=[](const std::vector<float>& a){return std::vector<float>{a[0]+a[1],a[2]};};
    if(parse(s.call(req,1,fn),b,1,true)!=std::vector<float>{3,3})throw std::runtime_error("REX1 loopback parity");
    auto reject=[](auto f){
        bool ok=false;try{f();}catch(const std::invalid_argument&){ok=true;}
        if(!ok)throw std::runtime_error("REX1 expected rejection");
    };
    reject([&]{(void)s.call(req,1,fn);});
    auto damaged=pack(b,2,false,{1,2,3});damaged.back()^=1;
    reject([&]{(void)s.call(damaged,2,fn);});
    auto other=b;other.generation=2;
    reject([&]{(void)s.call(pack(other,2,false,{1,2,3}),2,fn);});
    reject([&]{(void)s.call(pack(b,2,false,{1,2,3})+"x",2,fn);});
    reject([&]{(void)s.call(pack(b,2,false,{1,2,3}),3,fn);});
    const auto next=pack(b,2,false,{4,5,6});
    if(parse(s.call(next,2,fn),b,2,true)!=std::vector<float>{9,6})
        throw std::runtime_error("REX1 valid request after rejection");
}
}
