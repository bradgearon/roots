#pragma once
#include "kv-page.h"
#include "attention-evaluation.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace roots::rax2::kv::index {
inline constexpr double infinity=std::numeric_limits<double>::infinity();
// IGFBP2-inspired index: metadata only, never owns or copies payloads.
// Keys are in the actual post-position numerical representation. Bounds
// must be rebuilt for any changed generation, not for physical relocation.
struct Bounds {
    PageId id{};
    std::uint32_t tokens=0;
    std::vector<double> low,high;
    double value_norm=0;
    explicit Bounds(PageId key,std::size_t dims):id(key),low(dims,infinity),high(dims,-infinity){
        if(!id.valid()||!dims)throw std::invalid_argument("KV index identity/width");
    }
    void add(const double* key,const double* value,std::size_t value_dims){
        if(!key||!value||!value_dims||tokens==UINT32_MAX)throw std::invalid_argument("KV index row");
        double norm=0;
        for(std::size_t i=0;i<low.size();++i)if(!std::isfinite(key[i]))throw std::invalid_argument("KV index key");
        for(std::size_t i=0;i<value_dims;++i){
            if(!std::isfinite(value[i]))throw std::invalid_argument("KV index value");
            norm=std::hypot(norm,value[i]);
        }
        for(std::size_t i=0;i<low.size();++i){low[i]=(std::min)(low[i],key[i]);high[i]=(std::max)(high[i],key[i]);}
        value_norm=(std::max)(value_norm,std::nextafter(norm,infinity));++tokens;
    }
    // A mask bound belongs to this query/head, NOT to the sealed page.
    // Unknown/invalid metadata yields +infinity (must evaluate/refine).
    // This is a real-arithmetic bound evaluated with a widened reference;
    // device admission additionally needs a qualified numerical margin.
    double log_mass_upper(const PageId& expected,const double* query,std::size_t dims,
                          double scale,double softcap,std::uint32_t eligible,
                          double max_bias,double score_margin=0)const noexcept {
        if(id!=expected||!id.valid()||eligible>tokens||!query||dims!=low.size()||
           !std::isfinite(scale)||!std::isfinite(softcap)||softcap<0||
           !std::isfinite(score_margin)||score_margin<0)return infinity;
        if(!eligible)return -infinity; // caller proved exact mask exclusion
        if(!std::isfinite(max_bias))return infinity;
        long double dot=0;
        for(std::size_t i=0;i<dims;++i){
            if(!std::isfinite(query[i])||!std::isfinite(low[i])||!std::isfinite(high[i])||low[i]>high[i])return infinity;
            const long double coefficient=static_cast<long double>(scale)*query[i];
            dot+=coefficient*(coefficient>=0?high[i]:low[i]);
        }
        if(!std::isfinite(dot))return infinity;
        if(softcap>0)dot=softcap*std::tanh(dot/softcap);
        const auto result=dot+max_bias+score_margin+std::log(static_cast<long double>(eligible));
        if(!std::isfinite(result))return infinity;
        const double converted=static_cast<double>(result);
        return std::isfinite(converted)?std::nextafter(converted,infinity):infinity;
    }
};
// Stable upper-mass accumulation across omitted pages. No exp of raw logits.
inline double log_add(double a,double b)noexcept{
    if(std::isnan(a)||std::isnan(b)||a==infinity||b==infinity)return infinity;
    if(a==-infinity)return b;
    if(b==-infinity)return a;
    const double m=(std::max)(a,b);
    return std::nextafter(m+std::log1p(std::exp((std::min)(a,b)-m)),infinity);
}
inline double omitted_mass(const attention::State& evaluated,double log_upper)noexcept{
    if(!(evaluated.denominator>0)||!std::isfinite(evaluated.denominator)||!std::isfinite(evaluated.maximum))return 1;
    if(log_upper==-infinity)return 0;
    if(!std::isfinite(log_upper))return 1;
    const double log_d=evaluated.maximum+std::log(evaluated.denominator);
    const double delta=log_d-log_upper;
    const double fraction=delta>=0?std::exp(-delta)/(1+std::exp(-delta)):1/(1+std::exp(delta));
    return (std::min)(1.0,std::nextafter(fraction,infinity));
}
inline bool may_omit(const attention::State& evaluated,double log_upper,double vmax,
                     double output_tolerance,double numerical_margin)noexcept{
    if(!(evaluated.denominator>0)||!std::isfinite(evaluated.denominator)||!std::isfinite(evaluated.maximum)||
       !std::isfinite(vmax)||vmax<0||!std::isfinite(output_tolerance)||output_tolerance<0||
       !std::isfinite(numerical_margin)||numerical_margin<0||numerical_margin>output_tolerance)return false;
    if(log_upper==-infinity)return true;
    // Unknown bound and exact policy are never permitted to omit live rows.
    if(!std::isfinite(log_upper)||output_tolerance==0)return false;
    return 2*vmax*omitted_mass(evaluated,log_upper)+numerical_margin<=output_tolerance;
}
} // namespace roots::rax2::kv::index
