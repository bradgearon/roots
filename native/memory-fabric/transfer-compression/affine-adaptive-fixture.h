#pragma once
#include "affine-adaptive.h"
namespace roots::memory::affine::adaptive_fixture {
inline std::vector<float> values(){
    std::vector<float> v(3*block_words);
    for(word j=0;j<block_words;++j){
        v[j]=0.05f+0.0004f*float(std::sin(double(j)*0.37));
        v[block_words+j]=-0.015f+0.03f*float(j)/255;
        v[2*block_words+j]=-0.2f+0.4f*float(j)/255;
    }
    return v;
}
inline constexpr adaptive_options options{0.002,8,1u<<20};
}
