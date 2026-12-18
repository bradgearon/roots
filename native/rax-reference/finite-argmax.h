#pragma once
#include <bit>
#include <cmath>
#include <cstdint>
#if defined(_M_X64) || defined(__SSE2__)
#include <emmintrin.h>
#endif
namespace roots::rax2 {
// All logits must be finite. Lowest index wins exact ties, including
// signed zero. SIMD is only a different traversal of a maximum, not an
// approximation or a change to the sampler's token distribution.
inline bool finite_argmax(const float* logits,unsigned n,unsigned& best) noexcept {
    if(!logits||!n)return false;
    unsigned i=0;float maximum=logits[0];
#if defined(_M_X64) || defined(__SSE2__)
    const auto exponent=_mm_set1_epi32(0x7f800000);
    __m128 a=_mm_set1_ps(-INFINITY),b=a,c=a,d=a;
    __m128i invalid=_mm_setzero_si128();
    for(;n-i>=16;i+=16){
        const auto x=_mm_loadu_ps(logits+i),y=_mm_loadu_ps(logits+i+4);
        const auto z=_mm_loadu_ps(logits+i+8),w=_mm_loadu_ps(logits+i+12);
        const auto bad=[&](__m128 v){return _mm_cmpeq_epi32(_mm_and_si128(_mm_castps_si128(v),exponent),exponent);};
        invalid=_mm_or_si128(invalid,_mm_or_si128(_mm_or_si128(bad(x),bad(y)),_mm_or_si128(bad(z),bad(w))));
        a=_mm_max_ps(a,x);b=_mm_max_ps(b,y);c=_mm_max_ps(c,z);d=_mm_max_ps(d,w);
    }
    if(_mm_movemask_epi8(invalid))return false;
    if(i){
        alignas(16) float lanes[4];
        _mm_store_ps(lanes,_mm_max_ps(_mm_max_ps(a,b),_mm_max_ps(c,d)));
        maximum=lanes[0];for(unsigned j=1;j<4;++j)if(lanes[j]>maximum)maximum=lanes[j];
    }
#endif
    for(;i<n;++i){if(!std::isfinite(logits[i]))return false;if(logits[i]>maximum)maximum=logits[i];}
    i=0;
#if defined(_M_X64) || defined(__SSE2__)
    const auto target=_mm_set1_ps(maximum);
    for(;n-i>=4;i+=4){
        const unsigned mask=unsigned(_mm_movemask_ps(_mm_cmpeq_ps(_mm_loadu_ps(logits+i),target)));
        if(mask){best=i+std::countr_zero(mask);return true;}
    }
#endif
    for(;i<n;++i)if(logits[i]==maximum){best=i;return true;}
    return false;
}
}
