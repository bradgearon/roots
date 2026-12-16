#pragma once
// Tier-2/3: exact packed activation-word identity and integer partial dots.
// Cache geometry is independent of model names, weight addresses and token text.
#include "sparse-packed-delta.h"
#include <cstddef>
#include <cstdint>
#include <limits>
#include <initializer_list>
#if defined(__CUDACC__)
#define ROOTS_HIER_HD __host__ __device__
#else
#define ROOTS_HIER_HD
#endif
namespace roots::rax2::hierarchical {
struct alignas(4) Dots { std::int16_t value[2]; };
static_assert(sizeof(Dots)==4&&8*31*127<=32767);
struct Counters {
    std::uint64_t unchanged_pairs=0,delta_pairs=0,eligible_pairs=0,
        reused_experts=0,selected_experts=0;
};
static_assert(sizeof(Counters)==5*sizeof(std::uint64_t));
struct Layout {
    std::size_t tags{},mapping{},reused{},used{},previous{},delta{},mode{},dots{},bytes{};
    std::size_t records{};
    explicit operator bool()const noexcept{return bytes!=0;}
};
inline Layout layout(std::uint32_t rows,std::uint32_t cols,std::uint32_t slots)noexcept{
    Layout out;
    if(!rows||!cols||cols%256||!slots)return out;
    // The rows * blocks * parts * slots product is checked at each step.
    constexpr auto limit=std::numeric_limits<std::size_t>::max();
    std::size_t n=rows;
    for(auto count:{std::size_t(cols/256),std::size_t(16),std::size_t(slots)}){
        if(n>limit/count)return {};n*=count;
    }
    std::size_t at=sizeof(Counters)+sizeof(std::uint32_t); // reused slot count
    auto add=[&](std::size_t& offset,std::size_t count,std::size_t stride){
        if(count>(limit-at)/stride)return false;
        offset=at;at+=count*stride;return true;
    };
    if(!add(out.tags,slots,4)||!add(out.mapping,slots,4)||!add(out.reused,slots,4)||
       !add(out.used,slots,4)||!add(out.previous,cols/4,4)||!add(out.delta,cols/4,4)||
       !add(out.mode,cols/4,4)||!add(out.dots,n,sizeof(Dots)))return {};
    out.records=n;out.bytes=at;return out;
}
// 0 = identical pair, 1 = exactly one changed word with signed byte
// difference, 2 = recompute both. Reuse is independent of FP32 scales.
ROOTS_HIER_HD constexpr unsigned pair_mode(unsigned a,unsigned b)noexcept{
    return !a&&!b?0:((a==1&&!b)||(!a&&b==1))?1:2;
}
} // namespace roots::rax2::hierarchical
#undef ROOTS_HIER_HD
