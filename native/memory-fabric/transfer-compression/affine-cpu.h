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
namespace detail {
using block_fn=integer(*)(const image&,word,const image&,word,word);
#if defined(ROOTS_RAC_HAVE_AVX2)
integer block_avx2(const image&,word,const image&,word,word);
#endif
}
}
