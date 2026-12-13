#pragma once
#include "affine-assembly.h"
namespace roots::memory::affine {
// Target grid and a bias expressed on that grid. ReLU follows bias.
// Exact conversion is deliberately conservative: every input must fit the
// target signed grid before adding bias, even if ReLU would clip it.
struct repack_op {int exponent;integer bias=0;bool relu=false;bool all_widths=false;bool round_grid=false;};
inline void validate_repack(int source,repack_op op){
    exponent_check(op.exponent);scalar_check(op.bias);
    if(source<2*min_exp||source>2*max_exp)throw std::invalid_argument("RAC1 result exponent");
}
#if defined(__CUDACC__)
#define ROOTS_RAC_HD __host__ __device__
#else
#define ROOTS_RAC_HD
#endif
ROOTS_RAC_HD inline bool regrid(integer v,int delta,integer bias,bool relu,std::int32_t& out,bool round_grid=false){
    const u64 m=v<0?u64(-(v+1))+1:u64(v);
    u64 scaled=m;
    if(m&&delta>0){
        if(delta>=31||m>(u64(grid_limit)>>delta))return false;
        scaled=m<<delta;
    }else if(m&&delta<0){
        if(delta<=-64){
            if(!round_grid)return false;
            // A signed int64 magnitude is at most 2^63. At a shift of
            // 64 only INT64_MIN is a half-way tie; larger shifts round 0.
            scaled=delta==-64&&m==(u64(1)<<63)?1:0;
        }else{
            const unsigned shift=unsigned(-delta);
            const u64 rem=m&((u64(1)<<shift)-1);
            if(rem&&!round_grid)return false;
            scaled=(m>>shift)+(round_grid&&rem>=(u64(1)<<(shift-1))?1:0);
        }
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
// ReLU is 1-Lipschitz; adding an exact bias does not amplify error.
// Rounding to the nearest dyadic grid introduces at most half a grid step.
// Wide lane ranges still reject rather than clipping values.
inline double bounded_output_error(int source,repack_op op,double inherited,double budget){
    validate_repack(source,op);
    if(!std::isfinite(inherited)||inherited<0||!std::isfinite(budget)||budget<0)
        throw std::invalid_argument("RAC1 bounded graph error metadata");
    const double local=op.round_grid&&source<op.exponent?std::ldexp(0.5,op.exponent):0;
    const double total=error_add_up(inherited,local);
    if(!std::isfinite(total)||total>budget)throw std::invalid_argument("RAC1 graph error budget exceeded");
    return total;
}
inline image repack_with_error(const std::vector<result>& input,repack_op op,double inherited,double budget){
    if(input.empty()||input.size()>max_words)throw std::invalid_argument("RAC1 repack extent");
    const int source=input.front().exponent;
    const double total=bounded_output_error(source,op,inherited,budget);
    std::vector<std::int32_t> values;values.reserve(input.size());
    for(const auto& r:input){
        std::int32_t v=0;
        if(r.exponent!=source||!regrid(r.grid,source-op.exponent,op.bias,op.relu,v,op.round_grid))
            throw std::invalid_argument("RAC1 result not exactly representable on target grid");
        values.push_back(v);
    }
    return image::pack(values,op.exponent,total,op.all_widths);
}
inline image repack_exact(const std::vector<result>& input,repack_op op){
    if(op.round_grid)throw std::invalid_argument("RAC1 exact repack rounding");
    return repack_with_error(input,op,0,0);
}
// CPU accumulator values and inherited error are trusted reference inputs.
inline image repack_bounded(const std::vector<result>& input,repack_op op,double inherited,double budget){
    op.round_grid=true;
    return repack_with_error(input,op,inherited,budget);
}
}
