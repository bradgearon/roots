#pragma once
// Native executable archive format. No GPU initialization is required
// to verify the disk contract; actual module loading remains in CUDA.
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>
namespace roots::rax2::runtime::native_cache {
namespace fs=std::filesystem;
using Image=std::vector<char>;
inline constexpr std::size_t image_limit=4*1024*1024;
inline std::uint64_t checksum(const Image& v){
    std::uint64_t h=14695981039346656037ull;
    for(unsigned char c:v){h^=c;h*=1099511628211ull;}
    return h;
}
inline bool elf(const Image& b){return b.size()>=64&&b[0]==0x7f&&b[1]=='E'&&b[2]=='L'&&b[3]=='F';}
inline std::uint64_t key_checksum(std::string_view name){
    std::uint64_t h=14695981039346656037ull;
    for(unsigned char c:name){h^=c;h*=1099511628211ull;}return h;
}
inline Image load(const fs::path& path,std::string_view name){
    if(path.empty())return {};
    std::ifstream f(path,std::ios::binary);if(!f)return {};
    char magic[8]{};std::uint64_t n=0,h=0,k=0;
    f.read(magic,8);f.read(reinterpret_cast<char*>(&n),8);f.read(reinterpret_cast<char*>(&h),8);
    f.read(reinterpret_cast<char*>(&k),8);
    if(!f||std::string(magic,8)!="RAXCUB02"||k!=key_checksum(name)||n>image_limit||n<64)return {};
    Image b(static_cast<std::size_t>(n));
    f.read(b.data(),static_cast<std::streamsize>(b.size()));
    if(!f||f.peek()!=std::char_traits<char>::eof()||checksum(b)!=h||!elf(b))return {};
    return b;
}
inline bool save(const fs::path& path,std::string_view name,const Image& b){
    if(path.empty()||!elf(b)||b.size()>image_limit)return false;
    std::error_code ec;fs::create_directories(path.parent_path(),ec);if(ec)return false;
    // Process-independent temporary name; never publish a partial image.
    auto tmp=path;
    tmp+=std::string(".tmp-")+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+
        "-"+std::to_string(reinterpret_cast<std::uintptr_t>(&b));
    {
        std::ofstream f(tmp,std::ios::binary|std::ios::trunc);
        std::uint64_t n=b.size(),h=checksum(b),k=key_checksum(name);
        f.write("RAXCUB02",8);f.write(reinterpret_cast<const char*>(&n),8);
        f.write(reinterpret_cast<const char*>(&h),8);f.write(reinterpret_cast<const char*>(&k),8);
        f.write(b.data(),static_cast<std::streamsize>(b.size()));
        f.flush();if(!f){f.close();fs::remove(tmp,ec);return false;}
    }
    fs::rename(tmp,path,ec);
    if(ec){fs::remove(tmp,ec);return false;}
    return true;
}
} // namespace roots::rax2::runtime::native_cache
