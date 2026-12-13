// Compile only this translation unit with AVX2. Baseline dispatch must
// never contain AVX instructions before CPUID and XCR0 validation.
#include "affine-cpu.h"
#include <immintrin.h>
#include <cstring>
namespace roots::memory::affine::cpu::detail {
static __m256i load_codes(const image& a,descriptor d,word start,word n){
    if(!d.bits)return _mm256_setzero_si256();
    const auto* p=a.payload().data()+d.offset;
    if(start+32<=n&&d.bits==8)
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+start/4));
    if(start+32<=n&&d.bits==4){
        const __m128i raw=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+start/8));
        const __m128i mask=_mm_set1_epi8(15);
        const __m128i lo=_mm_and_si128(raw,mask);
        const __m128i hi=_mm_and_si128(_mm_srli_epi16(raw,4),mask);
        const __m128i low=_mm_unpacklo_epi8(lo,hi),high=_mm_unpackhi_epi8(lo,hi);
        return _mm256_inserti128_si256(_mm256_castsi128_si256(low),high,1);
    }
    // Generic width and tail: at most one 32-byte register tile, never
    // an expanded block/tensor. Use the shared tail-safe RAC decoder.
    alignas(32) word codes[8]{};
    for(word j=0;j<8&&start+4*j<n;++j)codes[j]=lanes(a.payload().data(),d,start/4+j,n);
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(codes));
}
integer block_avx2(const image& a,word ai,const image& b,word bi,word n){
    const auto da=a.descriptors()[ai],db=b.descriptors()[bi];
    const auto ma=a.transform().get(),mb=b.transform().get();
    if(!da.bits&&!db.bits)return correct_dot(da,db,ma,mb,n,0,0,0);
    const auto zero=_mm256_setzero_si256();
    __m256i sum_a=zero,sum_b=zero,cross=zero;
    for(word start=0;start<n;start+=32){
        const auto x=load_codes(a,da,start,n),y=load_codes(b,db,start,n);
        sum_a=_mm256_add_epi64(sum_a,_mm256_sad_epu8(x,zero));
        sum_b=_mm256_add_epi64(sum_b,_mm256_sad_epu8(y,zero));
        if(da.bits&&db.bits){
            // Widen both unsigned byte vectors to positive int16 lanes.
            // madd_epi16 produces exact int32 sums of two products.
            // No saturating U8*S8 dot and no signed-byte bias.
            auto xl=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(x));
            auto xh=_mm256_cvtepu8_epi16(_mm256_extracti128_si256(x,1));
            auto yl=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(y));
            auto yh=_mm256_cvtepu8_epi16(_mm256_extracti128_si256(y,1));
            cross=_mm256_add_epi32(cross,_mm256_madd_epi16(xl,yl));
            cross=_mm256_add_epi32(cross,_mm256_madd_epi16(xh,yh));
        }
    }
    alignas(32) u64 sa[4],sb[4];alignas(32) word products[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(sa),sum_a);
    _mm256_store_si256(reinterpret_cast<__m256i*>(sb),sum_b);
    _mm256_store_si256(reinterpret_cast<__m256i*>(products),cross);
    word suma=0,sumb=0,dot=0;
    for(unsigned i=0;i<4;++i){suma+=word(sa[i]);sumb+=word(sb[i]);}
    for(auto p:products)dot+=p;
    // <= 256 * 255 * 255, then use the existing signed int64 correction.
    return correct_dot(da,db,ma,mb,n,suma,sumb,dot);
}
// Exact unsigned code conversion; FP64 products and sums. A 32-lane
// code tile lives in registers, and no dense weight array is allocated.
double float_block_avx2(const image& w,word b,const float* x,word n,double sum_x){
    const auto d=w.descriptors()[b];const auto m=w.transform().get();
    __m256d sum=_mm256_setzero_pd();
    double tail=0;
    if(d.bits){
        word j=0;
        for(;j+32<=n;j+=32){
            const auto codes=load_codes(w,d,j,n);
            const __m128i low=_mm256_castsi256_si128(codes),high=_mm256_extracti128_si256(codes,1);
            auto chunk=[&](__m128i bytes,const float* in){
                const __m128i i0=_mm_cvtepu8_epi32(bytes);
                const __m128i i1=_mm_cvtepu8_epi32(_mm_srli_si128(bytes,4));
                const __m128i i2=_mm_cvtepu8_epi32(_mm_srli_si128(bytes,8));
                const __m128i i3=_mm_cvtepu8_epi32(_mm_srli_si128(bytes,12));
                sum=_mm256_add_pd(sum,_mm256_mul_pd(_mm256_cvtepi32_pd(i0),_mm256_cvtps_pd(_mm_loadu_ps(in))));
                sum=_mm256_add_pd(sum,_mm256_mul_pd(_mm256_cvtepi32_pd(i1),_mm256_cvtps_pd(_mm_loadu_ps(in+4))));
                sum=_mm256_add_pd(sum,_mm256_mul_pd(_mm256_cvtepi32_pd(i2),_mm256_cvtps_pd(_mm_loadu_ps(in+8))));
                sum=_mm256_add_pd(sum,_mm256_mul_pd(_mm256_cvtepi32_pd(i3),_mm256_cvtps_pd(_mm_loadu_ps(in+12))));
            };
            chunk(low,x+j);chunk(high,x+j+16);
        }
        for(;j<n;j+=4){
            word q=lanes(w.payload().data(),d,j/4,n);
            for(word l=0;l<4&&j+l<n;++l){tail+=double(q&255u)*double(x[j+l]);q>>=8;}
        }
    }
    alignas(32) double parts[4];_mm256_store_pd(parts,sum);
    double qx=tail;for(double p:parts)qx+=p;
    return std::ldexp(double(m.gain*d.base+m.bias)*sum_x+double(m.gain*d.stride)*qx,m.exponent);
}
}
