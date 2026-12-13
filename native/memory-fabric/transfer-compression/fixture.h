#pragma once
#include "compression-assembly.h"
#include <random>
namespace roots::memory::compression {
inline std::vector<word> fixture(word n,bool random_only=false) {
    std::mt19937 rng(42);
    std::vector<word> v(n);
    for(word i=0;i<n;++i) {
        const word r=rng(), p=i/page_words;
        if(random_only){v[i]=r;continue;}
        switch(p%4) {
        case 0:v[i]=0xff800000u;break; // repeated opaque FP32 bits
        case 1:v[i]=0x12340000u+(r&255u);break;
        case 2:v[i]=0x87650000u+(r&65535u);break;
        default:v[i]=r;break;
        }
    }
    return v;
}
inline void require(bool ok,const char* label) {if(!ok)throw std::runtime_error(label);}
}
