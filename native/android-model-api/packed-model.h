// Android entry points to the current portable RCT and RAX implementations.
// Not a replacement for the CUDA live-graph decoder.
#pragma once
#include "../computational-tensor/whole-matrix.h"
#include "../rax-reference/fixture-source.h"
#include "../rax-reference/rax-reference.hpp"
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>
#include <cmath>
#include <memory>
namespace roots::mobile {
namespace fs=std::filesystem;
namespace rct=roots::rct::assembly;
namespace rax=roots::rax2;
inline void require(bool ok,const char* reason){if(!ok)throw std::runtime_error(reason);}
inline bool sha_field(const std::string& s){return s.size()==64&&s.find_first_not_of("0123456789abcdef")==std::string::npos;}
// Structural preflight only. Package digests are deliberately NOT reported
// as verified. Only app-owned, immutable, previously imported packages.
struct PackageIndex {
    struct Entry {unsigned id,rows,cols,type,ops;uint64_t offset,bytes,archive_bytes;std::string name,hash;};
    fs::path dir;
    std::string version,mode,base_hash,selection_hash;
    uint64_t base_bytes=0,selection_bytes=0,block_bytes=0,block_count=0;
    std::vector<Entry> entries;
    explicit PackageIndex(fs::path p):dir(fs::absolute(p)){
        require(fs::is_directory(dir),"RCT package directory required");
        const auto manifest=dir/"package.rct";
        require(fs::file_size(manifest)<=8ull*1024*1024,"RCT manifest extent");
        std::ifstream f(manifest);unsigned count=0;
        require(bool(f>>version>>mode>>base_bytes>>base_hash>>selection_bytes>>selection_hash>>count)&&
            (version=="RPK1"||version=="RPK2")&&(mode=="legacy"||mode=="fused-graph"||mode=="fused-direct")&&
            count&&count<=217&&base_bytes&&base_bytes<=64ull*1024*1024*1024&&
            selection_bytes&&selection_bytes<=1024*1024&&sha_field(base_hash)&&sha_field(selection_hash),"RCT package manifest");
        require(fs::file_size(dir/"base.gguf")==base_bytes&&fs::file_size(dir/"selection.txt")==selection_bytes,"RCT package extent");
        std::ifstream sel(dir/"selection.txt");std::string tag;unsigned n=0;
        require(bool(sel>>tag>>n)&&tag=="RWC1"&&n==count,"RCT selection manifest");
        std::set<unsigned> ids;std::set<std::string> names;
        for(unsigned i=0;i<count;++i){
            Entry e{};unsigned id=0;
            require(bool(sel>>e.id>>e.rows>>e.cols>>e.type>>e.offset>>e.bytes>>e.ops>>e.name)&&
                e.id<2048&&e.rows&&e.rows<=1048576&&e.cols>=256&&e.cols<=65536&&e.cols%256==0&&
                e.ops==1&&e.bytes&&e.offset<=base_bytes&&e.bytes<=base_bytes-e.offset&&
                ids.insert(e.id).second&&names.insert(e.name).second,"RCT selection extent");
            require(bool(f>>id>>e.archive_bytes>>e.hash)&&id==e.id&&e.archive_bytes&&
                e.archive_bytes<=256ull*1024*1024&&sha_field(e.hash),"RCT archive manifest");
            require(fs::file_size(archive(e.id))==e.archive_bytes,"RCT archive extent");
            entries.push_back(std::move(e));
        }
        require(!(sel>>tag),"RCT selection trailing bytes");
        if(version=="RPK2"){
            uint64_t block=0,blocks=0;
            require(bool(f>>block>>blocks)&&block>=1024*1024&&block<=32ull*1024*1024&&
                !(block&(block-1))&&blocks==(base_bytes+block-1)/block&&blocks<=65536,"RCT block table");
            block_bytes=block;block_count=blocks;
            for(uint64_t i=0;i<blocks;++i)require(bool(f>>tag)&&sha_field(tag),"RCT block digest field");
        }
        require(!(f>>tag),"RCT manifest trailing data");
    }
    fs::path archive(unsigned id)const{return dir/"weights"/(std::to_string(id)+".rwm");}
    rct::MatrixProgram open(unsigned id)const{
        for(const auto& e:entries)if(e.id==id){
            auto p=rct::load_matrix(archive(id)); // Existing RWM1 checked decoder.
            require(p.rows==e.rows&&p.cols==e.cols&&p.ops==e.ops,"RCT archive/selection geometry");
            return p;
        }
        throw std::runtime_error("RCT projection not selected");
    }
};
class PackedMatrix {
    rct::MatrixProgram p_;
public:
    explicit PackedMatrix(const fs::path& path):p_(rct::load_matrix(path)){
        require((p_.ops&1)!=0,"RWM1 projection not admitted");
    }
    PackedMatrix(const fs::path& package,unsigned id):p_(PackageIndex(package).open(id)){}
    const rct::MatrixProgram& program()const{return p_;}
    unsigned rows()const{return p_.rows;}
    unsigned cols()const{return p_.cols;}
    std::vector<double> project(const std::vector<float>& x)const{
        require(x.size()==cols(),"RCT input shape");
        for(auto v:x)require(std::isfinite(v),"RCT finite input");
        return rct::matrix_project(p_,x);
    }
};
// RNR2 is the current exact word-bank archive, not a full language model.
// The existing native fixture loader retains the file and checks read extents.
inline rax::Words open_rax_words(const fs::path& path){
    const auto n=fs::file_size(path);
    require(n>=36&&n<=128ull*1024*1024,"RAX word archive extent");
    rax::fixture::Source source(path,n);
    std::vector<uint8_t> b(static_cast<size_t>(n));
    source.read(0,b.data(),n);
    return rax::parse(b);
}
// Explicit reference primitive. Signed int8 inputs; no implicit FP32
// activation quantization. The RAX reference performs packed nibble lookup.
class Q4K {
    unsigned rows_,blocks_;
    std::vector<uint8_t> raw_;
public:
    Q4K(const fs::path& path,uint64_t offset,unsigned rows,unsigned cols):rows_(rows),blocks_(cols/256){
        require(rows&&rows<=65536&&cols>=256&&cols<=65536&&cols%256==0,"RAX Q4_K geometry");
        const uint64_t n=uint64_t(rows)*blocks_*144;
        require(n<=256ull*1024*1024,"RAX mobile resident matrix budget");
        rax::fixture::Source source(path,fs::file_size(path));
        raw_.resize(size_t(n));source.read(offset,raw_.data(),n);
    }
    unsigned rows()const{return rows_;}
    unsigned cols()const{return blocks_*256;}
    std::vector<double> project(const std::vector<int8_t>& x)const{return rax::q4_execute(raw_,rows_,blocks_,x,true);}
};
}
