#pragma once
#include "affine-assembly.h"
#include <array>
namespace roots::memory::affine {
// A shared binary exponent keeps existing DP4A kernels unchanged. Each
// block independently selects the smallest permitted lane width that
// satisfies a caller-supplied absolute error bound.
struct adaptive_options {
    double max_abs_error=0;
    word max_bits=8;
    u64 max_grid_bound=1u<<20; // conservative default for int64 dot headroom
};
struct adaptive_image {
    image tensor;
    double certified_max_error;
    word constant_blocks,nibble_blocks,byte_blocks;
};
namespace adaptive_detail {
inline double upper_error(double original,double represented){
    const double d=std::fabs(original-represented);
    // Both inputs are finite exactly representable binary64 values.
    // One upward ulp conservatively covers subtraction rounding.
    return d==0?0:std::nextafter(d,(std::numeric_limits<double>::infinity)());
}
struct candidate {
    std::array<std::int32_t,block_words> values{};
    double error=(std::numeric_limits<double>::infinity)();
    bool valid=false;
};
inline candidate evaluate(const float* original,const std::array<integer,block_words>& rounded,
                          word n,int exponent,integer base,integer stride,word limit,
                          const adaptive_options& opt){
    candidate c;integer lo=grid_limit,hi=-grid_limit;
    c.error=0;
    for(word i=0;i<n;++i){
        integer q=0;
        if(stride){
            const integer delta=rounded[i]-base;
            // Clamp only candidate codes, never silently accept clipping:
            // the error is checked against each original float below.
            q=delta<=0?0:std::min<integer>(limit,(delta+stride/2)/stride);
        }
        const integer v=base+stride*q;
        if(v < -grid_limit||v>grid_limit)return candidate{};
        lo=std::min(lo,v);hi=std::max(hi,v);
        const double error=upper_error(double(original[i]),std::ldexp(double(v),exponent));
        if(error>opt.max_abs_error)return candidate{};
        c.error=std::max(c.error,error);
        c.values[i]=std::int32_t(v);
    }
    if(magnitude(lo)+u64(hi-lo)>opt.max_grid_bound)return candidate{};
    c.valid=true;return c;
}
inline candidate best(candidate a,candidate b){
    return b.valid&&(!a.valid||b.error<a.error)?b:a;
}
inline candidate block(const float* original,word n,int exponent,const adaptive_options& opt){
    std::array<integer,block_words> rounded{};
    integer lo=grid_limit,hi=-grid_limit;
    for(word i=0;i<n;++i){
        const double v=std::round(std::ldexp(double(original[i]),-exponent));
        if(!std::isfinite(v)||v < -double(grid_limit)||v>double(grid_limit))return {};
        rounded[i]=integer(v);lo=std::min(lo,rounded[i]);hi=std::max(hi,rounded[i]);
    }
    const integer span=hi-lo;
    // Constant code: try both nearest integer midpoints.
    auto c=best(evaluate(original,rounded,n,exponent,lo+span/2,0,0,opt),
                evaluate(original,rounded,n,exponent,lo+(span+1)/2,0,0,opt));
    if(c.valid||!opt.max_bits)return c;
    integer gcd=0;
    for(word i=0;i<n;++i)gcd=std::gcd(gcd,rounded[i]-lo);
    for(word bits:{4u,8u}){
        if(bits>opt.max_bits)break;
        const word limit=(1u<<bits)-1;
        candidate chosen;
        if(gcd&&span/gcd<=limit)
            chosen=evaluate(original,rounded,n,exponent,lo,gcd,limit,opt);
        if(chosen.valid)return chosen; // no additional lane quantization needed
        const integer stride=std::max<integer>(1,(span+limit-1)/limit);
        // Try minimum integer stride, an upper-end anchored grid, and a
        // binary stride. They are bounded searches, not a global optimum.
        chosen=best(chosen,evaluate(original,rounded,n,exponent,lo,stride,limit,opt));
        chosen=best(chosen,evaluate(original,rounded,n,exponent,hi-stride*limit,stride,limit,opt));
        integer binary=1;while(binary<stride)binary*=2;
        chosen=best(chosen,evaluate(original,rounded,n,exponent,lo,binary,limit,opt));
        if(chosen.valid)return chosen;
    }
    return {};
}
}
// Approximate mode first chooses a common exponent with grid rounding
// headroom, then coarsens only if needed for integer headroom. If the
// block search rejects, try up to four finer grids. Exact mode uses the
// common exact exponent. All accepted encodings are independently checked.
inline adaptive_image pack_adaptive(const std::vector<float>& values,adaptive_options opt){
    if(values.empty()||values.size()>max_words||!std::isfinite(opt.max_abs_error)||opt.max_abs_error<0||
       (opt.max_bits!=0&&opt.max_bits!=4&&opt.max_bits!=8)||!opt.max_grid_bound||opt.max_grid_bound>u64(grid_limit))
        throw std::invalid_argument("RAC1 adaptive options or extent");
    double peak=0;
    for(float v:values){
        if(!std::isfinite(v))throw std::invalid_argument("RAC1 adaptive finite values only");
        peak=std::max(peak,std::fabs(double(v)));
    }
    int start=0;
    if(opt.max_abs_error==0)start=exact_exponent(values);
    else{
        int k=0;(void)std::frexp(opt.max_abs_error,&k);
        start=std::max(min_exp,std::min(max_exp,k-2));
        // For general signed blocks abs(base)+span <= 3*peak, plus
        // rounding. This deliberately favors accumulator headroom.
        while(start<max_exp&&std::ldexp(peak,-start)>double(opt.max_grid_bound)/3)++start;
    }
    const int attempts=opt.max_abs_error==0?1:5;
    for(int a=0;a<attempts&&start-a>=min_exp;++a){
        const int exponent=start-a;
        std::vector<std::int32_t> grid;grid.reserve(values.size());
        double error=0;bool valid=true;
        for(word b=0;b<blocks(word(values.size()));++b){
            const word n=block_length(word(values.size()),b);
            const auto c=adaptive_detail::block(values.data()+size_t(b)*block_words,n,exponent,opt);
            if(!c.valid){valid=false;break;}
            grid.insert(grid.end(),c.values.begin(),c.values.begin()+n);
            error=std::max(error,c.error);
        }
        if(!valid)continue;
        auto out=image::pack(grid,exponent,error);
        if(out.transform().get().bound>opt.max_grid_bound)continue;
        word z=0,four=0,eight=0;
        for(const auto d:out.descriptors()){
            if(d.bits>opt.max_bits)throw std::logic_error("RAC1 adaptive width invariant");
            if(!d.bits)++z;else if(d.bits==4)++four;else ++eight;
        }
        // Full post-encoding check: compare actual represented values,
        // not only the pre-pack quantizer's intended values.
        double checked=0;
        for(word i=0;i<out.count();++i)
            checked=std::max(checked,adaptive_detail::upper_error(double(values[i]),out.at(i).real()));
        if(checked>error||error>opt.max_abs_error)throw std::logic_error("RAC1 adaptive error invariant");
        return {std::move(out),error,z,four,eight};
    }
    throw std::invalid_argument("RAC1 adaptive error/width/grid constraints cannot be met by search");
}
}
