// Bounded source-format adapter. All block sizes and decoding functions
// come from the linked, pinned GGML engine, never from a filename or
// an approximate bits-per-weight table.
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
namespace fs=std::filesystem;
using u64=std::uint64_t;
using u32=std::uint32_t;
static void require(bool v,const char* why){if(!v)throw std::invalid_argument(why);}
static u64 number(const char* s){
    std::string v(s);require(!v.empty()&&std::all_of(v.begin(),v.end(),[](char c){return c>='0'&&c<='9';}),"unsigned argument");
    size_t end=0;auto n=std::stoull(v,&end);require(end==v.size(),"numeric argument");return n;
}
static u64 mul(u64 a,u64 b){require(!a||b<=UINT64_MAX/a,"GGUF extent overflow");return a*b;}
static u64 add(u64 a,u64 b){require(b<=UINT64_MAX-a,"GGUF offset overflow");return a+b;}
static const ggml_type_traits* traits(unsigned i){
    if(i>=GGML_TYPE_COUNT)return nullptr;
    auto* t=ggml_get_type_traits(static_cast<ggml_type>(i));
    if(!t||!t->type_name||t->blck_size<=0||!t->type_size||t->blck_size_interleave>1)return nullptr;
    // F32 is already the decoded representation.
    return i==GGML_TYPE_F32||t->to_float?t:nullptr;
}
static u64 row_bytes(const ggml_type_traits* t,u64 cols){
    require(cols&&cols%u64(t->blck_size)==0,"GGUF row alignment");
    return mul(cols/u64(t->blck_size),t->type_size);
}
static void decode(unsigned type,const ggml_type_traits* t,const void* raw,float* out,u64 cols){
    if(type==GGML_TYPE_F32)std::memcpy(out,raw,size_t(cols)*sizeof(float));
    else t->to_float(raw,out,static_cast<int64_t>(cols));
    for(u64 i=0;i<cols;++i)require(std::isfinite(out[i]),"nonfinite decoded source");
}
int main(int argc,char** argv)try{
    if(argc==2&&std::string(argv[1])=="--types"){
        for(unsigned i=0;i<GGML_TYPE_COUNT;++i)if(auto* t=traits(i))
            std::cout<<"type "<<i<<' '<<t->type_name<<' '<<t->blck_size<<' '<<t->type_size<<'\n';
        return 0;
    }
    require(argc==11,"usage: roots-quant-tile source output type absolute_offset full_cols full_rows experts expert rows cols");
    const auto type=number(argv[3]),offset=number(argv[4]),full_cols=number(argv[5]),full_rows=number(argv[6]);
    const auto experts=number(argv[7]),expert=number(argv[8]),rows=number(argv[9]),cols=number(argv[10]);
    require(type<GGML_TYPE_COUNT&&experts&&expert<experts&&rows&&rows<=256&&cols&&cols<=4096&&
            rows<=full_rows&&cols<=full_cols&&cols%256==0,"tile geometry");
    const auto* t=traits(unsigned(type));require(t!=nullptr,"unsupported GGML decoder");
    const u64 stride=row_bytes(t,full_cols),prefix=row_bytes(t,cols);
    require(prefix<=64*1024&&stride>=prefix,"bounded row prefix");
    const auto extent=add(offset,mul(mul(stride,full_rows),experts));
    const fs::path source=fs::u8path(argv[1]),dest=fs::u8path(argv[2]);
    require(source.lexically_normal()!=dest.lexically_normal()&&!fs::exists(dest),"output must be a new file");
    const auto size=fs::file_size(source);const auto stamp=fs::last_write_time(source);
    require(extent<=size&&extent<=u64((std::numeric_limits<std::streamoff>::max)()),"truncated or oversized tensor");
    std::ifstream in(source,std::ios::binary);require(bool(in),"source open");
    std::vector<float> data(size_t(rows*cols));
    // Aligned enough for ordinary GGML dequantizers; full type blocks,
    // including partial-row prefixes, are decoded with the native ABI.
    std::vector<std::uint64_t> raw(size_t((prefix+7)/8));
    const auto start=add(offset,mul(mul(expert,full_rows),stride));
    for(u64 r=0;r<rows;++r){
        in.seekg(static_cast<std::streamoff>(add(start,mul(r,stride))));
        require(bool(in.read(reinterpret_cast<char*>(raw.data()),static_cast<std::streamsize>(prefix))),"short quant row");
        decode(unsigned(type),t,raw.data(),data.data()+size_t(r*cols),cols);
    }
    require(fs::file_size(source)==size&&fs::last_write_time(source)==stamp,"source changed during read");
    std::ofstream out(dest,std::ios::binary|std::ios::trunc);require(bool(out),"output open");
    const u32 dims[]={u32(rows),u32(cols)};
    require(bool(out.write(reinterpret_cast<const char*>(dims),sizeof(dims)).write(reinterpret_cast<const char*>(data.data()),std::streamsize(data.size()*sizeof(float)))),"tile write");
    out.close();require(bool(out),"tile flush");
    std::cout<<"ggml_quant_tile=yes type="<<t->type_name<<" type_id="<<type<<" rows="<<rows<<" cols="<<cols
             <<" expert="<<expert<<" source_bytes="<<rows*prefix<<" dense_tile_bytes="<<data.size()*sizeof(float)<<" validated=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<"quant_tile_rejected: "<<e.what()<<'\n';return 1;}
