#pragma once
#include <string>
#include <string_view>
#include <cstdint>
namespace roots::memory::compute::tensor {
// Filename index only, NOT an authenticity check. Runtime compares the
// complete source and only accepts images from an explicitly trusted directory.
inline std::string tensor_source_id(std::string_view text){
    uint64_t hash=14695981039346656037ull;
    for(unsigned char c:text){hash^=c;hash*=1099511628211ull;}
    const char* hex="0123456789abcdef";std::string out(16,'0');
    for(int i=15;i>=0;--i){out[i]=hex[hash&15];hash>>=4;}
    return out;
}
}
