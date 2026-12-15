#pragma once
#include "resident-graph.h"
#include <filesystem>
#include <fstream>
#include <cstring>
#include <array>
#include <string>
namespace roots::rct::assembly {
// RFF1: little-endian, length-bounded, immutable typed FFN program.
// RCP directories and payloads are serialized without expanding weights.
// FNV detects accidental corruption, not malicious modification.
enum class Gate : word {silu=1,gelu=2,gelu_erf=3,relu=4};
enum class Projection : word {gate=0,up=1,down=2};
struct FfnTile {Projection role;unsigned row,col;Object object;};
struct FfnProgram {
    unsigned hidden=0,inner=0;
    Gate activation=Gate::silu;
    std::vector<FfnTile> tiles;
};
inline void ffn_require(bool ok,const char* s){if(!ok)throw std::invalid_argument(s);}
inline const char* gate_name(Gate g){
    switch(g){case Gate::silu:return "swiglu";case Gate::gelu:return "geglu";case Gate::gelu_erf:return "geglu_erf";case Gate::relu:return "reglu";}
    throw std::invalid_argument("RFF1 activation");
}
inline Gate gate_from_name(const std::string& s){
    for(auto g:{Gate::silu,Gate::gelu,Gate::gelu_erf,Gate::relu})if(s==gate_name(g))return g;
    throw std::invalid_argument("unsupported RFF1 activation");
}
inline void validate_stream(const Stream& s,unsigned expected){
    ffn_require(s.logical_words==expected&&expected<=rcp::max_words,"RFF1 stream logical extent");
    if(!s.compressed){ffn_require(s.raw.size()==expected,"RFF1 raw extent");return;}
    ffn_require(expected&&s.raw.empty()&&s.packed.words==expected,"RFF1 compressed extent");
    const unsigned pages=rcp::page_count(expected);
    const auto& p=s.packed;
    ffn_require(p.desc.size()==pages&&p.offset.size()==pages+1&&p.offset.front()==0&&p.offset.back()==p.payload.size(),"RFF1 directory extent");
    for(unsigned i=0;i<pages;++i){
        auto d=p.desc[i];auto begin=p.offset[i],end=p.offset[i+1],n=rcp::page_length(expected,i);
        ffn_require(begin<=end&&end<=p.payload.size()&&end-begin==rcp::payload_words(n,d.width),"RFF1 page extent");
        // Validate delta overflow without unpacking the stream.
        for(unsigned j=0;j<n&&d.width;++j){
            const word mask=d.width==1?255u:d.width==2?65535u:0xffffffffu;
            const word delta=(p.payload[begin+j*d.width/4]>>((j*d.width%4)*8))&mask;
            ffn_require(delta<=0xffffffffu-d.base,"RFF1 page overflow");
        }
    }
}
inline void validate_ffn_object(const Object& o){
    auto s=o.shape;(void)compile({s,{Op::matvec_rvq}});
    const unsigned blocks=s.rows*s.tiles();
    ffn_require(o.dict.size()==s.entries()*4&&o.residual.size()==64,"RFF1 dictionary extent");
    for(unsigned i=0;i<4;++i)ffn_require(!o.dict[i]&&!o.residual[i],"RFF1 zero code");
    validate_stream(o.codes,(blocks*s.base_bytes()+3)/4);
    validate_stream(o.extra,(blocks*s.extra_bytes()+3)/4);
    validate_stream(o.scales.stream,o.scales.wide?blocks:(blocks+1)/2);
    auto sc=o.scales.stream.view(),ex=o.extra.view();
    for(unsigned b=0;b<blocks;++b){
        unsigned q=scale_at(sc,b,o.scales.wide);
        ffn_require(q<=65535&&(q&127)<64&&int(q>>7)-256>=-126&&int(q>>7)-256<=100,"RFF1 invalid scale");
        unsigned prev=0;
        if(s.corrections<64)for(unsigned j=0;j<s.corrections;++j){
            unsigned pos=ex.bits(b*s.extra_bytes(),j,10)>>4;
            ffn_require(!j||pos>prev,"RFF1 residual order");prev=pos;
        }
    }
}
inline std::size_t validate_ffn(const FfnProgram& p,std::size_t budget){
    (void)gate_name(p.activation);
    ffn_require(p.hidden>=256&&p.hidden<=65536&&p.hidden%256==0&&p.inner>=256&&p.inner<=65536&&p.inner%256==0,"RFF1 FFN dimensions");
    ffn_require(p.tiles.size()&&p.tiles.size()<=128,"RFF1 tile count");
    std::size_t i=0,bytes=0;
    for(auto role:{Projection::gate,Projection::up,Projection::down}){
        unsigned rows=role==Projection::down?p.hidden:p.inner,cols=role==Projection::down?p.inner:p.hidden;
        for(unsigned r=0;r<rows;r+=2048)for(unsigned c=0;c<cols;c+=4096){
            ffn_require(i<p.tiles.size(),"RFF1 missing tile");
            const auto& t=p.tiles[i++];const auto s=t.object.shape;
            ffn_require(t.role==role&&t.row==r&&t.col==c&&s.rows==std::min(2048u,rows-r)&&s.cols==std::min(4096u,cols-c),"RFF1 canonical coverage");
            ffn_require(s.bits==4||s.bits==5,"RFF1 legacy dictionary rate");
            validate_ffn_object(t.object);
            ffn_require(t.object.bytes()<=budget-bytes,"RFF1 weight budget");bytes+=t.object.bytes();
        }
    }
    ffn_require(i==p.tiles.size(),"RFF1 extra tile");return bytes;
}
namespace ffn_wire {
inline constexpr std::size_t max_file=256*1024*1024;
// Non-owning byte view: the RWM decoder can read a mapped container
// extent without first copying the whole serialized matrix.
struct ByteView{
    const U8* ptr=nullptr;std::size_t count=0;
    ByteView(const std::vector<U8>& v):ptr(v.data()),count(v.size()){}
    ByteView(const U8* p,std::size_t n):ptr(p),count(n){}
    std::size_t size()const{return count;}
    U8 operator[](std::size_t i)const{return ptr[i];}
};
inline std::uint64_t hash(ByteView b,std::size_t start=0){
    std::uint64_t h=14695981039346656037ull;
    for(std::size_t i=start;i<b.size();++i){h^=b[i];h*=1099511628211ull;}return h;
}
struct Writer{
    std::vector<U8> b;
    void u32(word x){for(unsigned i=0;i<4;++i)b.push_back(U8(x>>(8*i)));}
    void u64(std::uint64_t x){u32(word(x));u32(word(x>>32));}
    void dict(const std::vector<I8>& v){for(I8 x:v)b.push_back(U8(x));}
    void stream(const Stream& s){
        u32(s.logical_words);u32(s.compressed?1:0);
        if(s.compressed){
            u32(word(s.packed.payload.size()));
            for(auto d:s.packed.desc){u32(d.base);u32(d.width);}
            for(auto x:s.packed.offset)u32(x);
            for(auto x:s.packed.payload)u32(x);
        }else for(auto x:s.raw)u32(x);
    }
};
struct Reader{
    ByteView b;std::size_t pos=0;
    void room(std::size_t n){ffn_require(pos<=b.size()&&n<=b.size()-pos,"RFF1 truncated payload");}
    word u32(){room(4);word v=0;for(unsigned i=0;i<4;++i)v|=word(b[pos++])<<(8*i);return v;}
    std::uint64_t u64(){auto a=u32();return std::uint64_t(a)|(std::uint64_t(u32())<<32);}
    std::vector<I8> dict(unsigned n){room(n);std::vector<I8> v(n);for(auto& x:v){unsigned q=b[pos++];x=I8(q<128?int(q):int(q)-256);}return v;}
    Stream stream(unsigned expected){
        Stream s;s.logical_words=u32();unsigned packed=u32();
        ffn_require(s.logical_words==expected&&packed<=1,"RFF1 stream header");
        s.compressed=packed!=0;
        if(!packed){room(std::size_t(expected)*4);s.raw.resize(expected);for(auto& v:s.raw)v=u32();}
        else{
            ffn_require(expected>0,"RFF1 empty compressed stream");
            auto pages=rcp::page_count(expected),n=u32();
            ffn_require(n<=expected,"RFF1 excessive payload");room(std::size_t(pages)*12+4+std::size_t(n)*4);
            s.packed.words=expected;s.packed.desc.resize(pages);s.packed.offset.resize(pages+1);s.packed.payload.resize(n);
            for(auto& d:s.packed.desc){d.base=u32();d.width=u32();}
            for(auto& x:s.packed.offset)x=u32();for(auto& x:s.packed.payload)x=u32();
        }
        validate_stream(s,expected);return s;
    }
};
}
inline std::size_t save_ffn(const FfnProgram& p,const std::filesystem::path& path){
    validate_ffn(p,ffn_wire::max_file);
    ffn_wire::Writer body;
    body.u32(p.hidden);body.u32(p.inner);body.u32(word(p.activation));body.u32(word(p.tiles.size()));
    for(const auto& t:p.tiles){
        const auto& o=t.object;auto s=o.shape;
        body.u32(word(t.role));body.u32(t.row);body.u32(t.col);
        body.u32(s.rows);body.u32(s.cols);body.u32(s.bits);body.u32(s.corrections);body.u32(o.scales.wide?1:0);
        body.dict(o.dict);body.dict(o.residual);body.stream(o.codes);body.stream(o.extra);body.stream(o.scales.stream);
    }
    ffn_wire::Writer h;h.u32(0x31464652);h.u32(1);h.u64(body.b.size());h.u64(ffn_wire::hash(body.b));
    ffn_require(h.b.size()+body.b.size()<=ffn_wire::max_file,"RFF1 file budget");
    std::ofstream f(path,std::ios::binary|std::ios::trunc);
    f.write(reinterpret_cast<const char*>(h.b.data()),std::streamsize(h.b.size()));
    f.write(reinterpret_cast<const char*>(body.b.data()),std::streamsize(body.b.size()));
    f.close();ffn_require(bool(f),"RFF1 write");return h.b.size()+body.b.size();
}
inline FfnProgram load_ffn(const std::filesystem::path& path){
    const auto n=std::filesystem::file_size(path);
    ffn_require(n>=40&&n<=ffn_wire::max_file,"RFF1 file extent");
    std::vector<U8> b(static_cast<std::size_t>(n));std::ifstream f(path,std::ios::binary);
    f.read(reinterpret_cast<char*>(b.data()),std::streamsize(b.size()));
    ffn_require(bool(f)&&f.peek()==std::char_traits<char>::eof(),"RFF1 read");
    ffn_wire::Reader r{b};ffn_require(r.u32()==0x31464652&&r.u32()==1,"RFF1 header");
    auto length=r.u64(),digest=r.u64();
    ffn_require(length==b.size()-r.pos&&digest==ffn_wire::hash(b,r.pos),"RFF1 checksum");
    FfnProgram p;p.hidden=r.u32();p.inner=r.u32();p.activation=Gate(r.u32());auto count=r.u32();
    ffn_require(count&&count<=128,"RFF1 tile count");
    for(unsigned i=0;i<count;++i){
        FfnTile t;t.role=Projection(r.u32());t.row=r.u32();t.col=r.u32();auto& o=t.object;
        auto& s=o.shape;s={r.u32(),r.u32(),r.u32(),r.u32()};(void)compile({s,{Op::matvec_rvq}});
        auto wide=r.u32();ffn_require(wide<=1,"RFF1 scale flag");o.scales.wide=wide!=0;
        o.dict=r.dict(s.entries()*4);o.residual=r.dict(64);
        unsigned blocks=s.rows*s.tiles();
        o.codes=r.stream((blocks*s.base_bytes()+3)/4);
        o.extra=r.stream((blocks*s.extra_bytes()+3)/4);
        o.scales.stream=r.stream(wide?blocks:(blocks+1)/2);
        p.tiles.push_back(std::move(t));
    }
    ffn_require(r.pos==b.size(),"RFF1 trailing data");validate_ffn(p,ffn_wire::max_file);return p;
}
inline double activate(Gate kind,double v){
    switch(kind){
        case Gate::silu:return v/(1+std::exp(-v));
        case Gate::gelu:return .5*v*(1+std::tanh(.7978845608028654*v*(1+.044715*v*v)));
        case Gate::gelu_erf:return .5*v*(1+std::erf(v*.7071067811865475));
        case Gate::relu:return std::max(0.,v);
    }throw std::invalid_argument("RFF1 activation");
}
inline std::vector<double> ffn_project(const FfnProgram& p,Projection role,const std::vector<double>& x){
    std::vector<double> y(role==Projection::down?p.hidden:p.inner);
    ffn_require(x.size()==(role==Projection::down?p.inner:p.hidden),"RFF1 projection input");
    for(const auto& t:p.tiles)if(t.role==role){
        std::vector<double> slice(x.begin()+t.col,x.begin()+t.col+t.object.shape.cols);
        auto z=project_float(t.object,slice,false);
        for(unsigned r=0;r<z.size();++r)y[t.row+r]+=z[r];
    }
    return y;
}
// Caller validates the immutable program once before use.
inline std::vector<double> execute_ffn(const FfnProgram& p,const std::vector<float>& input){
    ffn_require(input.size()==p.hidden,"RFF1 input extent");
    for(float x:input)ffn_require(std::isfinite(x),"RFF1 nonfinite input");
    std::vector<double> x(input.begin(),input.end());
    auto g=ffn_project(p,Projection::gate,x),u=ffn_project(p,Projection::up,x);
    for(unsigned i=0;i<p.inner;++i)g[i]=activate(p.activation,g[i])*u[i];
    auto out=ffn_project(p,Projection::down,g);
    for(double v:out)ffn_require(std::isfinite(v),"RFF1 nonfinite output");return out;
}
class ResidentFfn {
    struct Impl;std::unique_ptr<Impl> p_;
public:
    ResidentFfn(const FfnProgram& program,std::size_t budget);
    ~ResidentFfn();
    ResidentFfn(const ResidentFfn&)=delete;ResidentFfn& operator=(const ResidentFfn&)=delete;
    GraphRun run(const std::vector<float>& input,unsigned repeat,bool replay);
    // Opt-in three stable projection graphs for the live GGML scheduler.
    // Caller must retire producers before entry. Method retires consumers
    // before returning, and verifies pointers belong to the owning GPU.
    void prepare_device_projections();
    void project_device(Projection role,const float* input,float* output,unsigned tokens);
    struct ProjectionMetrics {std::uint64_t calls=0,token_projections=0,device_copy_bytes=0;double wall_ms=0;};
    ProjectionMetrics projection_metrics()const;
    GraphMetrics metrics()const;
};
}
