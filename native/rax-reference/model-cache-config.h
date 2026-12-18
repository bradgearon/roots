#pragma once
// Storage-location policy only. Exact numerical identity and archive
// qualification remain in the existing Source/OperationOwner/Store code.
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <stdexcept>
#include <cstdlib>
#include <optional>
#include <system_error>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace roots::rax2::model_cache_config {
namespace fs=std::filesystem;
inline std::string utf8(const fs::path& p){
    const auto s=p.u8string();return std::string(s.begin(),s.end());
}
inline fs::path sidecar(const fs::path& model){
    auto p=fs::absolute(model);p+=L".conf";return p;
}
inline std::string trim(std::string s){
    const auto first=s.find_first_not_of(" \t\r\n");
    if(first==std::string::npos)return {};
    return s.substr(first,s.find_last_not_of(" \t\r\n")-first+1);
}
inline std::string kind(const fs::path& model){
    auto e=model.extension().string();
    for(char& c:e)if(c>='A'&&c<='Z')c=char(c-'A'+'a');
    if(e==".rootsmap")return "rootsmap";
    if(e==".gguf")return "gguf";
    throw std::runtime_error("unsupported model cache source extension");
}
inline std::optional<std::string> read(const fs::path& model){
    const auto p=sidecar(model);
    std::error_code ec;
    const auto status=fs::symlink_status(p,ec);
    if(status.type()==fs::file_type::not_found)return std::nullopt;
    if(ec)throw std::system_error(ec,"inspect model cache config");
    if(!fs::is_regular_file(status)||fs::file_size(p)>16384)
        throw std::runtime_error("model cache config must be a small regular file: "+utf8(p));
    std::ifstream f(p,std::ios::binary);
    if(!f)throw std::runtime_error("cannot read model cache config: "+utf8(p));
    std::string line,root,source,version;bool have_root=false,have_source=false,have_version=false;
    while(std::getline(f,line)){
        if(line.find('\0')!=std::string::npos)throw std::runtime_error("NUL in model cache config");
        if(line.size()>=3&&line.compare(0,3,"\xef\xbb\xbf")==0)line.erase(0,3);
        line=trim(line);
        if(line.empty()||line.front()=='#')continue;
        const auto eq=line.find('=');
        if(eq==std::string::npos)throw std::runtime_error("invalid model cache config line");
        const auto key=trim(line.substr(0,eq)),value=trim(line.substr(eq+1));
        if(key=="cache_dir"&&!have_root){root=value;have_root=true;}
        else if(key=="source_kind"&&!have_source){source=value;have_source=true;}
        else if(key=="version"&&!have_version){version=value;have_version=true;}
        else throw std::runtime_error("unknown or duplicate model cache config field: "+key);
    }
    if(f.bad()||!have_root||root.empty()||(have_version&&version!="1")||(have_source&&source!=kind(model)))
        throw std::runtime_error("invalid model cache config or source kind mismatch: "+utf8(p));
    if(root=="0")return root;
    auto directory=fs::u8path(root);
    if(!directory.is_absolute())directory=p.parent_path()/directory;
    return utf8(fs::absolute(directory).lexically_normal());
}
#ifdef _WIN32
// Create only, never rewrite user configuration or a concurrent owner's
// file. A read-only model directory still uses the old native default.
inline bool write_default(const fs::path& model,const fs::path& root){
    const auto p=sidecar(model);
    const std::string text="# Roots native RAX cache location; identity is verified by the native archive owner.\n"
        "version=1\nsource_kind="+kind(model)+"\ncache_dir="+utf8(root)+"\n";
    HANDLE h=CreateFileW(p.c_str(),GENERIC_WRITE,0,nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr);
    if(h==INVALID_HANDLE_VALUE){
        const auto error=GetLastError();
        if(error==ERROR_FILE_EXISTS||error==ERROR_ALREADY_EXISTS)return false;
        std::cerr<<"rax_model_cache_config_write=no path="<<p<<" win32="<<error<<std::endl;
        return false;
    }
    DWORD written=0;
    const bool ok=WriteFile(h,text.data(),DWORD(text.size()),&written,nullptr)&&written==text.size();
    CloseHandle(h);
    if(!ok){DeleteFileW(p.c_str());std::cerr<<"rax_model_cache_config_write=no path="<<p<<std::endl;}
    return ok;
}
inline void apply(const fs::path& model){
    const auto config=sidecar(model);
    const auto* archive=std::getenv("ROOTS_RAX_PERSIST_ARCHIVE");
    if(archive&&*archive){
        std::cout<<"rax_model_cache_config=explicit_archive model="<<model<<" path="<<config<<std::endl;return;
    }
    if(const auto* root=std::getenv("ROOTS_RAX_PERSIST_DIR");root&&*root){
        std::cout<<"rax_model_cache_config=environment model="<<model<<" cache_dir="<<root<<std::endl;return;
    }
    auto chosen=read(model);
    const char* source="sidecar";
    if(!chosen){
        const auto* local=std::getenv("LOCALAPPDATA");
        if(!local||!*local)return;
        const auto root=fs::absolute(fs::path(local)/"Roots"/"RaxModelCache"/"v1");
        if(write_default(model,root))source="created";
        else source="legacy_default";
        // In a create race, honor the winner rather than overwriting it.
        chosen=read(model);
        if(!chosen)chosen=utf8(root);
    }
    // The existing native Windows persistence code consumes narrow
    // filesystem paths from this process-local environment. Keep the
    // conversion identical to the other native launch paths.
    const std::string native=*chosen=="0"?*chosen:fs::u8path(*chosen).string();
    if(_putenv_s("ROOTS_RAX_PERSIST_DIR",native.c_str())!=0)
        throw std::runtime_error("cannot apply model cache directory");
    std::cout<<"rax_model_cache_config="<<source<<" source_kind="<<kind(model)
        <<" model="<<model<<" path="<<config<<" cache_dir="<<native<<std::endl;
}
#else
inline void apply(const fs::path&){}
#endif
} // namespace roots::rax2::model_cache_config
