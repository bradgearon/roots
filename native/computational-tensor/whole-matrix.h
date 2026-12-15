#pragma once
#include "ffn-executable.h"
#include <map>
#include <tuple>
#include "../rax-reference/generic-operation-memo.h"
namespace roots::rct::assembly {
struct MatrixTile{unsigned row=0,col=0;Object object;};
struct MatrixProgram{
    unsigned rows=0,cols=0,ops=0;
    std::vector<MatrixTile> tiles;
};
inline std::size_t validate_matrix(const MatrixProgram& p){
    ffn_require(p.rows&&p.rows<=1048576&&p.cols>=256&&p.cols<=65536&&p.cols%256==0&&p.ops>=1&&p.ops<=3,
        "RWM1 matrix geometry");
    ffn_require(p.tiles.size()<=4096,"RWM1 tile limit");
    std::size_t i=0,bytes=0;
    for(unsigned r=0;r<p.rows;r+=2048)for(unsigned c=0;c<p.cols;c+=4096){
        ffn_require(i<p.tiles.size(),"RWM1 missing tile");
        const auto& t=p.tiles[i++];auto s=t.object.shape;
        ffn_require(t.row==r&&t.col==c&&s.rows==std::min(2048u,p.rows-r)&&s.cols==std::min(4096u,p.cols-c),"RWM1 tile coverage");
        validate_ffn_object(t.object);
        ffn_require((s.bits==5||s.bits==6||s.bits==8)&&(s.corrections==2||s.corrections==8||s.corrections==16||s.corrections==64),"RWM1 preferred rate");
        ffn_require(t.object.bytes()<=ffn_wire::max_file-bytes,"RWM1 byte budget");bytes+=t.object.bytes();
    }
    ffn_require(i==p.tiles.size(),"RWM1 excess tile");return bytes;
}
inline std::size_t save_matrix(const MatrixProgram& p,const std::filesystem::path& path){
    validate_matrix(p);ffn_wire::Writer b;
    b.u32(p.rows);b.u32(p.cols);b.u32(p.ops);b.u32(word(p.tiles.size()));
    for(const auto& t:p.tiles){
        auto& o=t.object;auto s=o.shape;
        b.u32(t.row);b.u32(t.col);b.u32(s.rows);b.u32(s.cols);b.u32(s.bits);b.u32(s.corrections);b.u32(o.scales.wide?1:0);
        b.dict(o.dict);b.dict(o.residual);b.stream(o.codes);b.stream(o.extra);b.stream(o.scales.stream);
    }
    ffn_wire::Writer h;h.u32(0x314d5752);h.u32(1);h.u64(b.b.size());h.u64(ffn_wire::hash(b.b));
    ffn_require(h.b.size()+b.b.size()<=ffn_wire::max_file,"RWM1 file budget");
    std::ofstream f(path,std::ios::binary|std::ios::trunc);
    f.write(reinterpret_cast<const char*>(h.b.data()),std::streamsize(h.b.size()));
    f.write(reinterpret_cast<const char*>(b.b.data()),std::streamsize(b.b.size()));
    f.close();ffn_require(bool(f),"RWM1 write");return h.b.size()+b.b.size();
}
// A mapped bundle caller may omit the redundant wire checksum only
// after verifying the entire immutable extent against its SHA-256 manifest.
// Lengths, stream bounds, scales, residuals and geometry remain validated.
inline MatrixProgram load_matrix_view(const U8* data,std::size_t n,bool manifest_sha_verified=false){
    ffn_require(data&&n>=40&&n<=ffn_wire::max_file,"RWM1 file extent");
    const ffn_wire::ByteView b{data,n};
    ffn_wire::Reader r{b};ffn_require(r.u32()==0x314d5752&&r.u32()==1,"RWM1 header");
    auto len=r.u64(),hash=r.u64();ffn_require(len==b.size()-r.pos&&(manifest_sha_verified||hash==ffn_wire::hash(b,r.pos)),"RWM1 checksum");
    MatrixProgram p;p.rows=r.u32();p.cols=r.u32();p.ops=r.u32();auto count=r.u32();
    ffn_require(count&&count<=4096,"RWM1 count");
    for(unsigned i=0;i<count;++i){
        MatrixTile t;t.row=r.u32();t.col=r.u32();auto& o=t.object;auto& s=o.shape;
        s={r.u32(),r.u32(),r.u32(),r.u32()};(void)compile({s,{Op::matvec_rvq}});
        auto wide=r.u32();ffn_require(wide<=1,"RWM1 scale flag");o.scales.wide=wide!=0;
        o.dict=r.dict(s.entries()*4);o.residual=r.dict(64);
        unsigned blocks=s.rows*s.tiles();
        o.codes=r.stream((blocks*s.base_bytes()+3)/4);o.extra=r.stream((blocks*s.extra_bytes()+3)/4);
        o.scales.stream=r.stream(wide?blocks:(blocks+1)/2);
        p.tiles.push_back(std::move(t));
    }
    ffn_require(r.pos==b.size(),"RWM1 trailing bytes");validate_matrix(p);return p;
}
inline MatrixProgram load_matrix(const std::filesystem::path& path){
    auto n=std::filesystem::file_size(path);
    ffn_require(n>=40&&n<=ffn_wire::max_file,"RWM1 file extent");
    std::vector<U8> b(static_cast<std::size_t>(n));std::ifstream f(path,std::ios::binary);
    f.read(reinterpret_cast<char*>(b.data()),std::streamsize(b.size()));
    ffn_require(bool(f)&&f.peek()==std::char_traits<char>::eof(),"RWM1 read");
    return load_matrix_view(b.data(),b.size());
}
inline std::vector<double> matrix_project(const MatrixProgram& p,const std::vector<float>& x){
    ffn_require(x.size()==p.cols,"RWM1 reference input");
    std::vector<double> y(p.rows);
    for(const auto& t:p.tiles){
        std::vector<double> v(x.begin()+t.col,x.begin()+t.col+t.object.shape.cols);
        auto z=project_float(t.object,v,false);for(unsigned r=0;r<z.size();++r)y[t.row+r]+=z[r];
    }
    return y;
}
inline std::vector<double> matrix_row(const MatrixProgram& p,unsigned row){
    ffn_require(row<p.rows,"RWM1 row index");std::vector<double> y(p.cols);
    for(const auto& t:p.tiles)if(row>=t.row&&row-t.row<t.object.shape.rows){
        const auto& o=t.object;auto s=o.shape;auto cv=o.codes.view(),ev=o.extra.view(),sv=o.scales.stream.view();
        unsigned r=row-t.row;
        for(unsigned c=0;c<s.cols;++c){
            unsigned block=r*s.tiles()+c/256,group=(c%256)/4,z=c%4;
            int v=o.dict[4*cv.bits(block*s.base_bytes(),group,s.bits)+z];
            for(unsigned j=0;j<s.corrections;++j){
                unsigned id=ev.bits(block*s.extra_bytes(),j,s.corrections==64?4:10);
                if(group==(s.corrections==64?j:id>>4))v+=o.residual[4*(id&15)+z];
            }
            unsigned q=scale_at(sv,block,o.scales.wide);
            y[t.col+c]=std::ldexp(double(v)*double(64+(q&127)),int(q>>7)-262);
        }
    }
    return y;
}
// Compile exact activation-preparation reuse. This is an execution plan,
// not a new numerical approximation. Only the same input slice, base
// dictionary and residual dictionary may share a LUT.
struct MatrixLutLayout {
    std::vector<unsigned> offsets;
    std::vector<unsigned char> prepare;
    std::size_t words=0,unique_tables=0,unshared_words=0;
};
inline MatrixLutLayout compile_projection_lut(const std::vector<const MatrixProgram*>& programs){
    using Key=std::tuple<unsigned,unsigned,std::vector<I8>,std::vector<I8>>;
    std::map<Key,unsigned> seen;
    MatrixLutLayout result;
    ffn_require(!programs.empty()&&programs.size()<=3&&programs.front(),"RWM1 projection group extent");
    const auto cols=programs.front()->cols;
    for(const auto* p:programs){
        ffn_require(p&&p->cols==cols&&(p->ops&1),"RWM1 shared activation geometry");
        for(const auto& tile:p->tiles){
        const auto& o=tile.object;
        ffn_require((o.shape.bits==5||o.shape.bits==6||o.shape.bits==8)&&o.shape.groups()&&o.dict.size()==o.shape.entries()*4&&o.residual.size()==64,"RWM1 LUT dictionary geometry");
        const auto words=std::size_t(o.shape.groups())*(o.shape.entries()+16);
        ffn_require(result.words<=UINT32_MAX&&words<=UINT32_MAX-result.words,"RWM1 LUT address extent");
        Key key{tile.col,o.shape.groups(),o.dict,o.residual};
        const auto [it,inserted]=seen.emplace(std::move(key),unsigned(result.words));
        result.offsets.push_back(it->second);result.prepare.push_back(inserted?1:0);
        result.unshared_words+=words;
        if(inserted){result.words+=words;++result.unique_tables;}
        }
    }
    return result;
}
inline MatrixLutLayout compile_matrix_lut(const MatrixProgram& p){return compile_projection_lut({&p});}
class ResidentProjectionGroup;
class ResidentMatrix {
    friend class ResidentProjectionGroup;
    struct Impl;std::unique_ptr<Impl> p_;
public:
    struct Metrics{std::uint64_t weight_bytes=0,scratch_bytes=0,matmul_calls=0,lookup_calls=0,graph_replays=0,d2d_bytes=0,lut_tables=0,lut_shared_tables=0,lut_saved_bytes=0,packed_dma_bytes=0,packed_dma_calls=0;};
    explicit ResidentMatrix(const MatrixProgram& p,std::size_t budget);
    ~ResidentMatrix();
    ResidentMatrix(const ResidentMatrix&)=delete;ResidentMatrix& operator=(const ResidentMatrix&)=delete;
    // All submissions use the caller's GGML stream and remain ordered on it.
    // Owner must synchronize the backend before destroying this object.
    void matmul(const float* input,float* output,unsigned tokens,void* stream);
    bool matmul_memo(const float* input,float* output,void* stream,roots::rax2::generic_memo::View view,unsigned tensor);
    void lookup(const int32_t* ids,float* output,unsigned tokens,void* stream);
    Metrics metrics()const;
};
// A bounded, immutable plan for two or three independent projections
// sharing exactly one activation. No output pointers are retained.
class ResidentProjectionGroup {
    struct Impl;std::unique_ptr<Impl> p_;
public:
    ResidentProjectionGroup(const std::vector<ResidentMatrix*>& matrices,
                            const std::vector<const MatrixProgram*>& programs);
    ~ResidentProjectionGroup();
    ResidentProjectionGroup(const ResidentProjectionGroup&)=delete;
    ResidentProjectionGroup& operator=(const ResidentProjectionGroup&)=delete;
    bool matmul(const float* input,float* const* outputs,unsigned tokens,void* stream);
    std::size_t shared_tables()const noexcept;
    std::uint64_t launch_pairs_saved()const noexcept;
};
}
