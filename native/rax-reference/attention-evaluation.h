#pragma once
// Portable reference contract for RAX Attention Evaluation. A state is
// scoped to one query/head/mask/numerical policy, never a generic weight memo.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace roots::rax2::attention {
inline constexpr unsigned page_tokens=128;
inline constexpr unsigned policy_version=1;
enum class Policy { stock, recursive };
struct State {
    double maximum=-std::numeric_limits<double>::infinity();
    double denominator=0;
    std::vector<double> numerator;
    explicit State(std::size_t value_dims):numerator(value_dims,0.0){}
    // Values must be finite when the position participates in attention.
    void add(double score,const double* value) {
        if(score==-std::numeric_limits<double>::infinity())return;
        if(!std::isfinite(score)||!value)throw std::invalid_argument("attention score");
        const double m=std::max(maximum,score);
        const double a=denominator==0?0:std::exp(maximum-m),b=std::exp(score-m);
        for(std::size_t i=0;i<numerator.size();++i){
            if(!std::isfinite(value[i]))throw std::invalid_argument("attention value");
            numerator[i]=a*numerator[i]+b*value[i];
        }
        denominator=a*denominator+b;maximum=m;
    }
    void merge(const State& other) {
        if(numerator.size()!=other.numerator.size())throw std::invalid_argument("attention dimensions");
        if(other.denominator==0)return;
        if(denominator==0){*this=other;return;}
        const double m=std::max(maximum,other.maximum);
        const double a=std::exp(maximum-m),b=std::exp(other.maximum-m);
        for(std::size_t i=0;i<numerator.size();++i)
            numerator[i]=a*numerator[i]+b*other.numerator[i];
        denominator=a*denominator+b*other.denominator;maximum=m;
    }
    // Empty states are valid intermediate identities, not normalized outputs.
    std::vector<double> finish() const {
        if(!(denominator>0))throw std::domain_error("empty attention");
        auto out=numerator;for(auto& x:out)x/=denominator;return out;
    }
};
} // namespace roots::rax2::attention
