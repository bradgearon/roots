#pragma once
#include <cstdint>
#if defined(__CUDACC__)
#define ROOTS_DELTA_HD __host__ __device__
#else
#define ROOTS_DELTA_HD
#endif
namespace roots::rax2::sparse_delta {
struct Word {std::uint32_t packed=0;unsigned mode=0;};
// mode 0: unchanged, 1: exact signed-byte difference, 2: recompute.
// Four signed activation codes are stored in each packed word. The
// difference can exceed int8; never silently wrap or saturate it.
ROOTS_DELTA_HD constexpr int signed_byte(std::uint32_t x,unsigned i) noexcept {
    const int b=int((x>>(8*i))&255u);return b>=128?b-256:b;
}
ROOTS_DELTA_HD constexpr Word difference(std::uint32_t old,std::uint32_t now) noexcept {
    if(old==now)return {};
    Word result{0,1};
    for(unsigned i=0;i<4;++i){
        const int d=signed_byte(now,i)-signed_byte(old,i);
        if(d< -128||d>127)return {0,2};
        result.packed|=(std::uint32_t(d)&255u)<<(8*i);
    }
    return result;
}
struct alignas(8) Q6Partial {
    std::int16_t dots[2];
    std::int8_t scales[2];
    std::uint16_t scale;
};
static_assert(sizeof(Q6Partial)==8,"Q6 temporal cache record geometry");
static_assert(8*32*127<=32767,"Q6 partial dot fits int16 for canonical Q8_1 input");
}
#undef ROOTS_DELTA_HD
