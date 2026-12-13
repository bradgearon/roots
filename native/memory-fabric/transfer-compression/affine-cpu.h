#pragma once
#include "affine-assembly.h"
namespace roots::memory::affine::cpu {
enum class backend { automatic, scalar, avx2 };
bool avx2_available() noexcept;
backend resolve(backend requested);
const char* name(backend selected) noexcept;
result dot(const image& a,const image& b,backend requested=backend::automatic);
std::vector<result> matvec(const image& a,word rows,word k,const image& x,
                           backend requested=backend::automatic,unsigned workers=1);
// Floating activations are never requantized. Return FP64 accumulated
// projections of the existing packed weights (not original weights).
std::vector<double> matvec_float(const image& weights,word rows,word k,
                                const std::vector<float>& input,
                                backend requested=backend::automatic);
namespace detail {
double float_block_avx2(const image&,word,const float*,word,double);
using block_fn=integer(*)(const image&,word,const image&,word,word);
#if defined(ROOTS_RAC_HAVE_AVX2)
integer block_avx2(const image&,word,const image&,word,word);
#endif
}
}
