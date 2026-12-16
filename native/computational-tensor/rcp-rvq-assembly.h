#pragma once
#include "refine-format.h"
#include "../memory-fabric/transfer-compression/compression-assembly.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <utility>
#include <limits>

namespace roots::rct::assembly {
namespace rcp = roots::memory::compression;
using word=rcp::word;
using rvq::Shape;
using rvq::U8;
using rvq::I8;
using rvq::U16;
#ifdef __CUDACC__
#define RCT_HD __host__ __device__
#else
#define RCT_HD
#endif

// Only trusted host-generated directories are published to these views.
// The owning object must keep all arrays resident until execution completes.
struct PageView {
    const word* data=nullptr;
    const rcp::page_desc* desc=nullptr;
    const word* offsets=nullptr;
    RCT_HD word get(unsigned i)const {
        if(!desc)return data[i];
        unsigned p=i/256,j=i%256;
        auto d=desc[p];
        if(!d.width)return d.base;
        if(d.width==4)return d.base+data[offsets[p]+j];
        const unsigned mask=d.width==1?255u:65535u;
        return d.base+((data[offsets[p]+j*d.width/4]>>((j*d.width%4)*8))&mask);
    }
    RCT_HD unsigned byte(unsigned i)const{return (get(i/4)>>((i%4)*8))&255u;}
    RCT_HD unsigned bits(unsigned at,unsigned index,unsigned width)const{
        const unsigned i=at+index*width/8,s=index*width%8;
        unsigned v=byte(i);
        if(s+width>8)v|=byte(i+1)<<8;
        if(s+width>16)v|=byte(i+2)<<16;
        return (v>>s)&((1u<<width)-1);
    }
};
struct Stream {
    std::vector<word> raw;
    rcp::image packed;
    unsigned logical_words=0;
    bool compressed=false;
    std::size_t bytes()const{return compressed?std::size_t(packed.bytes()):raw.size()*sizeof(word);}
    PageView view()const{
        return compressed?PageView{packed.payload.data(),packed.desc.data(),packed.offset.data()}:
                          PageView{raw.data(),nullptr,nullptr};
    }
};
inline Stream make_stream(std::vector<word> words) {
    if(words.size()>rcp::max_words)throw std::length_error("RCP-RVQ stream extent");
    Stream s;s.logical_words=unsigned(words.size());
    if(words.empty())return s;
    auto image=rcp::execute(rcp::pack_u32{s.logical_words},words);
    if(image.bytes()<words.size()*sizeof(word)){
        s.compressed=true;s.packed=std::move(image);
        // Validate the directory and direct-reader parity before publication.
        if(rcp::execute(rcp::unpack_u32{0,rcp::page_count(s.logical_words)},s.packed)!=words)
            throw std::runtime_error("RCP1 oracle mismatch");
    }else s.raw=words;
    auto v=s.view();
    for(unsigned i=0;i<s.logical_words;++i)
        if(v.get(i)!=words[i])throw std::runtime_error("direct page parity mismatch");
    return s;
}
inline Stream byte_stream(const std::vector<U8>& data){
    std::vector<word> w((data.size()+3)/4);
    for(std::size_t i=0;i<data.size();++i)w[i/4]|=word(data[i])<<((i%4)*8);
    return make_stream(std::move(w));
}
struct ScaleStream{
    Stream stream;bool wide=false;
};
inline ScaleStream scale_stream(const std::vector<U16>& scale){
    std::vector<word> compact((scale.size()+1)/2),wide(scale.size());
    for(std::size_t i=0;i<scale.size();++i){
        compact[i/2]|=word(scale[i])<<((i%2)*16);wide[i]=scale[i];
    }
    auto a=make_stream(std::move(compact)),b=make_stream(std::move(wide));
    if(b.bytes()<a.bytes())return {std::move(b),true};
    return {std::move(a),false};
}
RCT_HD inline unsigned scale_at(PageView p,unsigned index,bool wide){
    return wide?p.get(index):(p.get(index/2)>>((index%2)*16))&65535u;
}
enum class Op : std::uint8_t { matvec_rvq=1,relu=2 };
struct Program{Shape shape;std::vector<Op> code;};
struct Plan{Shape shape;bool relu;};
inline Plan compile(const Program& p){
    auto s=p.shape;
    if(!s.rows||s.rows>2048||s.cols<256||s.cols>4096||s.cols%256||
       (s.bits!=4&&s.bits!=5&&s.bits!=6&&s.bits!=8)||s.corrections>64||
       p.code.empty()||p.code.size()>2||p.code[0]!=Op::matvec_rvq||
       (p.code.size()==2&&p.code[1]!=Op::relu))
        throw std::invalid_argument("invalid RCP-RVQ typed assembly plan");
    return {s,p.code.size()==2};
}
struct Object {
    Shape shape;
    std::vector<I8> dict,residual;
    Stream codes,extra;
    ScaleStream scales;
    std::size_t bytes()const{
        return codes.bytes()+extra.bytes()+scales.stream.bytes()+dict.size()+residual.size();
    }
};
inline Object bind(Shape s,const std::vector<I8>& d,const std::vector<I8>& rd,
                   const std::vector<U16>& scales,const std::vector<U8>& codes,
                   const std::vector<U8>& extra){
    (void)compile({s,{Op::matvec_rvq}});
    const std::size_t n=std::size_t(s.rows)*s.tiles();
    if(d.size()!=s.entries()*4||rd.size()!=64||scales.size()!=n||
       codes.size()!=n*s.base_bytes()||extra.size()!=n*s.extra_bytes())
        throw std::invalid_argument("RCP-RVQ object size");
    for(unsigned i=0;i<4;++i)if(d[i]||rd[i])throw std::invalid_argument("zero code");
    for(auto v:scales)if((v&127)>=64||int(v>>7)-256< -126||int(v>>7)-256>100)
        throw std::invalid_argument("RCP-RVQ scale");
    // Validate sparse residual positions before publishing to the GPU.
    if(s.corrections&&s.corrections<64){
        for(std::size_t b=0;b<n;++b){
            auto p=extra.data()+b*s.extra_bytes();unsigned prev=0;
            for(unsigned j=0;j<s.corrections;++j){
                unsigned i=j*10/8,shift=j*10%8;
                unsigned v=(unsigned(p[i])|(unsigned(p[i+1])<<8))>>shift;
                if(shift+10>16)v|=unsigned(p[i+2])<<(16-shift);
                unsigned pos=(v&1023)>>4;
                if(j&&pos<=prev)throw std::invalid_argument("noncanonical RCP-RVQ residual");
                prev=pos;
            }
        }
    }
    Object o{s,d,rd,byte_stream(codes),byte_stream(extra),scale_stream(scales)};
    const auto sv=o.scales.stream.view();
    for(unsigned i=0;i<scales.size();++i)
        if(scale_at(sv,i,o.scales.wide)!=scales[i])throw std::runtime_error("scale parity");
    return o;
}
inline void check_bind(const Plan& p,const Object& o,std::size_t cols){
    const auto a=p.shape,b=o.shape;
    if(a.rows!=b.rows||a.cols!=b.cols||a.bits!=b.bits||a.corrections!=b.corrections||cols!=b.cols)
        throw std::invalid_argument("RCP-RVQ binding shape");
}
inline std::vector<double> execute(const Plan& plan,const Object& o,const std::vector<I8>& x){
    check_bind(plan,o,x.size());auto s=o.shape;
    auto c=o.codes.view(),e=o.extra.view(),sc=o.scales.stream.view();
    std::vector<int> lut(s.groups()*s.entries()),r(s.groups()*16);
    for(unsigned g=0;g<s.groups();++g){
        for(unsigned j=0;j<s.entries();++j)for(unsigned z=0;z<4;++z)
            lut[g*s.entries()+j]+=int(o.dict[j*4+z])*x[g*4+z];
        if(s.corrections)for(unsigned j=0;j<16;++j)for(unsigned z=0;z<4;++z)
            r[g*16+j]+=int(o.residual[j*4+z])*x[g*4+z];
    }
    std::vector<double> y(s.rows);
    for(unsigned row=0;row<s.rows;++row){
        for(unsigned t=0;t<s.tiles();++t){
            unsigned b=row*s.tiles()+t;int v=0;
            for(unsigned g=0;g<64;++g)
                v+=lut[(t*64+g)*s.entries()+c.bits(b*s.base_bytes(),g,s.bits)];
            for(unsigned j=0;j<s.corrections;++j){
                auto id=e.bits(b*s.extra_bytes(),j,s.corrections==64?4:10);
                unsigned g=s.corrections==64?j:id>>4;
                v+=r[(t*64+g)*16+(id&15)];
            }
            const unsigned scale=scale_at(sc,b,o.scales.wide);
            y[row]+=std::ldexp(double(v)*double(64+(scale&127)),int(scale>>7)-262);
        }
        if(plan.relu&&y[row]<0)y[row]=0;
    }
    return y;
}
struct GPUResult {
    double upload_ms,compute_ms;
    std::size_t weight_upload_bytes;
    std::vector<float> y;
};
GPUResult execute_gpu(const Plan& p,const Object& o,const std::vector<I8>& x);
#undef RCT_HD
} // namespace roots::rct::assembly
