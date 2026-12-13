#pragma once
#include "affine-assembly.h"
namespace roots::memory::affine {
// Target grid and a bias expressed on that grid. ReLU follows bias.
// Exact conversion is deliberately conservative: every input must fit the
// target signed grid before adding bias, even if ReLU would clip it.
struct repack_op {int exponent;integer bias=0;bool relu=false;bool all_widths=false;};
inline void validate_repack(int source,repack_op op){
    exponent_check(op.exponent);scalar_check(op.bias);
    if(source<2*min_exp||source>2*max_exp)throw std::invalid_argument("RAC1 result exponent");
}
#if defined(__CUDACC__)
#define ROOTS_RAC_HD __host__ __device__
#else
#define ROOTS_RAC_HD
#endif
ROOTS_RAC_HD inline bool regrid(integer v,int delta,integer bias,bool relu,std::int32_t& out){
    const u64 m=v<0?u64(-(v+1))+1:u64(v);
    u64 scaled=m;
    if(m&&delta>0){
        if(delta>=31||m>(u64(grid_limit)>>delta))return false;
        scaled=m<<delta;
    }else if(m&&delta<0){
        if(delta<=-64)return false;
        const unsigned shift=unsigned(-delta);
        if(m&((u64(1)<<shift)-1))return false;
        scaled=m>>shift;
    }
    if(scaled>u64(grid_limit))return false;
    const integer signed_grid=v<0?-integer(scaled):integer(scaled);
    integer y=signed_grid+bias;
    if(relu&&y<0)y=0;
    if(y < -grid_limit||y>grid_limit)return false;
    out=std::int32_t(y);return true;
}
ROOTS_RAC_HD inline word gcd_word(word a,word b){while(b){const word t=a%b;a=b;b=t;}return a;}
// The original 0/4/8 output encoding is the default. The opt-in mode
// uses the smallest exact bit width for the GCD-normalized range.
ROOTS_RAC_HD inline word output_width(word high,bool all_widths){
    if(!all_widths)return high==0?0:high<=15?4:8;
    word bits=0;while(high){++bits;high>>=1;}return bits;
}
// Each output word has one writer. A code crossing a word boundary
// contributes to both words independently, without an atomic OR.
// Caller selects only codes whose bit interval overlaps the word.
ROOTS_RAC_HD inline word word_contribution(word code,word lane,word bits,word index){
    const word start=lane*bits,origin=index*32;
    return start>=origin?code<<(start-origin):code>>(origin-start);
}
#undef ROOTS_RAC_HD
inline image repack_exact(const std::vector<result>& input,repack_op op){
    if(input.empty()||input.size()>max_words)throw std::invalid_argument("RAC1 repack extent");
    const int source=input.front().exponent;validate_repack(source,op);
    std::vector<std::int32_t> values;values.reserve(input.size());
    for(const auto& r:input){
        std::int32_t v=0;
        if(r.exponent!=source||!regrid(r.grid,source-op.exponent,op.bias,op.relu,v))
            throw std::invalid_argument("RAC1 result not exactly representable on target grid");
        values.push_back(v);
    }
    return image::pack(values,op.exponent,0,op.all_widths);
}
}
