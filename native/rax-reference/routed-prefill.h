#pragma once
#include <cstddef>
#include <limits>

namespace roots::rax2::routed_prefill {
inline constexpr unsigned max_width=32;
// Each logical token may be a view into a wider router tensor (notably
// top-k IDs). Require disjoint, contiguous token payloads, but permit
// padding between them. No copy or host-side routing is needed.
inline bool slices(unsigned count,std::size_t bytes,std::size_t stride,std::size_t extent) noexcept {
    return count>0&&count<=max_width&&bytes>0&&extent>=bytes&&
        (count==1||(stride>=bytes&&stride<=(extent-bytes)/(count-1)));
}
inline std::size_t packet(std::size_t token,std::size_t layer,std::size_t layers,std::size_t words) noexcept {
    return (token*layers+layer)*words;
}
// Leave the logits-producing token (and optional prompt checkpoint
// boundary) on the same single-token route as ordinary decode.
inline unsigned chunk(std::size_t remaining,unsigned width,unsigned tail) noexcept {
    if(remaining<=tail+1||width<2)return 0;
    auto count=remaining-tail;
    return unsigned(count<width?count:width);
}
}
