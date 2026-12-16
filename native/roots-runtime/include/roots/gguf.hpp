#pragma once
// Tiny GGML-base metadata adapter. No llama model, graph, context or sampler.
// Reuse the native tensor dtype/geometry lowering and RAX checked range source.
#include "roots/dma.hpp"
#include "tensor-ggml-lowering.h"
#include "../../../rax-reference/fixture-source.h"
#include <gguf.h>
namespace roots::runtime {
class GgufDirectory {
    std::filesystem::path path_;
    uint64_t bytes_;
    roots::rax2::fixture::Source source_;
    std::unique_ptr<gguf_context,decltype(&gguf_free)> meta_;
public:
    struct Tensor{std::string name;isa::dtype type;uint64_t rows,cols,offset,bytes;};
    explicit GgufDirectory(const std::filesystem::path& path):
        path_(path),bytes_(std::filesystem::file_size(path)),source_(path,bytes_),
        meta_(gguf_init_from_file(path.string().c_str(),{true,nullptr}),gguf_free){
        source_.check();
        if(!meta_||gguf_get_data_offset(meta_.get())>bytes_)throw std::runtime_error("GGUF metadata");
        auto split=gguf_find_key(meta_.get(),"split.count");
        if(split>=0&&(gguf_get_kv_type(meta_.get(),split)!=GGUF_TYPE_UINT16||
                      gguf_get_val_u16(meta_.get(),split)!=1))throw std::invalid_argument("split GGUF requires native split reader");
    }
    const gguf_context* metadata()const noexcept{return meta_.get();}
    void check_source()const{source_.check();}
    bool contains(const std::string& name)const{return gguf_find_tensor(meta_.get(),name.c_str())>=0;}
    void read(const Tensor& t,uint64_t at,void* out,uint64_t n)const{
        roots::memory::check_range(t.bytes,at,n);source_.read(t.offset+at,out,n);
    }
    std::string architecture()const{
        const auto i=gguf_find_key(meta_.get(),"general.architecture");
        if(i<0||gguf_get_kv_type(meta_.get(),i)!=GGUF_TYPE_STRING)throw std::runtime_error("GGUF architecture");
        return gguf_get_val_str(meta_.get(),i);
    }
    Tensor matrix(const std::string& name)const{
        const auto i=gguf_find_tensor(meta_.get(),name.c_str());
        if(i<0)throw std::invalid_argument("GGUF tensor missing: "+name);
        const auto* dims=gguf_get_tensor_ne(meta_.get(),i);
        const auto type=isa::ggml_dtype(int(gguf_get_tensor_type(meta_.get(),i)));
        if(!dims||dims[0]<=0||dims[1]<=0||dims[2]!=1||dims[3]!=1||
            uint64_t(dims[0])>isa::max_work||uint64_t(dims[1])>isa::max_work/uint64_t(dims[0]))
            throw std::invalid_argument("GGUF matrix geometry");
        uint64_t rows=dims[1],cols=dims[0],n=isa::storage_bytes(type,rows*cols);
        const auto base=gguf_get_data_offset(meta_.get()),off=gguf_get_tensor_offset(meta_.get(),i);
        if(n!=gguf_get_tensor_size(meta_.get(),i)||off>bytes_-base||n>bytes_-base-off||
           (isa::is_quantized(type)&&cols%isa::format_of(type).values))throw std::invalid_argument("GGUF matrix extent");
        return {name,type,rows,cols,base+off,n};
    }
    void load(roots::memory::fabric& owner,const roots::memory::address& destination,const std::string& name)const{
        const auto t=matrix(name);
        dma::read_range(owner,destination,t.bytes,[&](uint64_t at,void* out,uint64_t n){source_.read(t.offset+at,out,n);});
    }
};
}
