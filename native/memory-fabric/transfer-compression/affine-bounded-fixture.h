#pragma once
#include "affine-graph.h"
namespace roots::memory::affine::bounded_fixture {
inline constexpr word rows=256,k=256;
inline constexpr repack_op first_op{-6,1,true,true};
inline constexpr repack_op second_op{-5,0,false,true};
inline constexpr double first_budget=0.025,second_budget=0.05;
inline float original_weight(word row){return float(int(row%17)-8)*0.0131f+0.0021f;}
inline constexpr float original_x=0.00391f;
inline image matrix(){
    std::vector<float> v(size_t(rows)*k);
    for(word r=0;r<rows;++r)std::fill_n(v.begin()+size_t(r)*k,k,original_weight(r));
    return image::floats(v,-8,false);
}
inline image activation(){return image::floats(std::vector<float>(k,original_x),-12,false);}
inline image second(){return image::pack(std::vector<std::int32_t>(rows,1),-8);}
inline double first_reference(word row){
    return std::max(0.0,double(original_weight(row))*double(original_x)*k+std::ldexp(1.0,-6));
}
inline double reference(){
    double sum=0;for(word r=0;r<rows;++r)sum+=first_reference(r)/256.0;
    return sum;
}
}
