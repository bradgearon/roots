#pragma once
#include "affine-graph.h"
namespace roots::memory::affine::output_fixture {
// Regridding a dyadic dot product with input sum exactly one preserves
// the signed integer row base. Vary the code range in each output block.
inline constexpr word rows=8*block_words+33,k=256;
inline constexpr repack_op op{-5,2,false,true};
inline std::int32_t value(word i,word bits){
    const word q=i%3==0?0:i%3==1?1:(1u<<bits)-1;
    return int(q)*3-7;
}
inline word width(word i){const word b=i/block_words;return b<8?b+1:7;}
inline std::vector<std::int32_t> expected(){
    std::vector<std::int32_t> out(rows);
    for(word i=0;i<rows;++i)out[i]=value(i,width(i))+2;
    return out;
}
inline image matrix(){
    std::vector<std::int32_t> out(size_t(rows)*k);
    for(word i=0;i<rows;++i)
        for(word j=0;j<k;++j)out[size_t(i)*k+j]=value(i,width(i))+2*int(j%4)-3;
    return image::pack(out,-5,0,true);
}
inline image activation(){return image::pack(std::vector<std::int32_t>(k,1),-8);}
inline image oracle(){return image::pack(expected(),-5,0,true);}
inline std::vector<result> accumulator(word bits,word n){
    std::vector<result> out(n);
    for(word i=0;i<n;++i)out[i]={integer(value(i,bits))*256,-13};
    return out;
}
}
