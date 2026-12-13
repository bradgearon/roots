#pragma once
#include "affine-graph.h"
namespace roots::memory::affine::graph_fixture {
inline constexpr word input=256,hidden=768,output=64;
inline std::int32_t first_lane(word row){
    const word j=row%256,b=row/256;
    return b==0?-3:b==1?int(j%16)-8:int(j%64)-32;
}
inline std::int32_t activated_lane(word row){return std::max(0,int(first_lane(row))+1);}
inline std::int32_t second_lane(word r,word j){return int((j+3*r)%7)-3;}
inline image first_matrix(){
    std::vector<std::int32_t> v(size_t(hidden)*input);
    for(word r=0;r<hidden;++r)std::fill_n(v.begin()+size_t(r)*input,input,first_lane(r));
    return image::pack(v,-4);
}
inline image activation(){return image::pack(std::vector<std::int32_t>(input,1),-8);}
inline image second_matrix(){
    std::vector<std::int32_t> v(size_t(output)*hidden);
    for(word r=0;r<output;++r)for(word j=0;j<hidden;++j)v[size_t(r)*hidden+j]=second_lane(r,j);
    return image::pack(v,-5);
}
inline integer expected(word r){
    integer v=0;for(word j=0;j<hidden;++j)v+=integer(second_lane(r,j))*activated_lane(j);return v;
}
inline constexpr repack_op activation_op{-4,1,true};
}
