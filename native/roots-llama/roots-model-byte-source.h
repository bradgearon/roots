#pragma once
// Ordinary ROOTS_STRIPE_1 manifests expose the original logical GGUF.
#include "../memory-fabric/rootsmap-reader.h"
#include "gguf.h"
#include <cctype>
#include <cstring>
#include <exception>
#include <memory>
namespace roots::model_bytes {
inline bool is_map(const std::filesystem::path& path){
    auto ext=path.extension().string();
    for(auto& c:ext)c=static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ext==".rootsmap";
}
inline bool is_map(const char* path){return path&&is_map(std::filesystem::u8path(path));}
inline std::unique_ptr<memory::rootsmap_reader> open_map(const std::filesystem::path& path){
#ifdef _WIN32
    return std::make_unique<memory::rootsmap_reader>(path,true,true,4);
#else
    return std::make_unique<memory::rootsmap_reader>(path,true,true);
#endif
}
inline std::uint64_t logical_size(const char* path){
    const auto p=std::filesystem::u8path(path);
    return is_map(p)?memory::striped::read_map(p).size:std::filesystem::file_size(p);
}
struct MetadataReader {
    static constexpr std::size_t page_size=1024*1024;
    std::unique_ptr<memory::rootsmap_reader> reader;
    std::vector<unsigned char> page=std::vector<unsigned char>(page_size);
    std::uint64_t offset=0;
    std::size_t length=0;
    std::exception_ptr failure;
    static std::size_t read(void* u,void* dest,std::uint64_t at,std::size_t count)noexcept{
        auto& s=*static_cast<MetadataReader*>(u);
        if(s.failure)return 0;
        try{
            if(at>=s.reader->size())return 0;
            const auto n=static_cast<std::size_t>(std::min<std::uint64_t>(count,s.reader->size()-at));
            auto* out=static_cast<unsigned char*>(dest);
            for(std::size_t done=0;done<n;){
                const auto pos=at+done;
                if(!s.length||pos<s.offset||pos-s.offset>=s.length){
                    s.offset=pos/page_size*page_size;
                    s.length=static_cast<std::size_t>(std::min<std::uint64_t>(page_size,s.reader->size()-s.offset));
                    s.reader->read_at(s.offset,s.page.data(),s.length);
                }
                const auto rel=static_cast<std::size_t>(pos-s.offset);
                const auto take=std::min(n-done,s.length-rel);
                std::memcpy(out+done,s.page.data()+rel,take);done+=take;
            }
            return n;
        }catch(...){s.failure=std::current_exception();return 0;}
    }
};
inline gguf_context* metadata(const char* path,gguf_init_params params){
    if(!is_map(path))return gguf_init_from_file(path,params);
    MetadataReader source{open_map(std::filesystem::u8path(path))};
    auto* meta=gguf_init_from_callback(MetadataReader::read,&source,MetadataReader::page_size,source.reader->size(),params);
    if(source.failure){
        if(meta)gguf_free(meta);
        // The GGUF parser owns cleanup on failure.
        if(meta&&params.ctx&&*params.ctx){ggml_free(*params.ctx);*params.ctx=nullptr;}
        std::rethrow_exception(source.failure);
    }
    return meta;
}
}
