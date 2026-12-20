#pragma once
#include <cstdint>
namespace roots::rax2::meow {
// Hot integer metadata. No model weights or K/V values are modified.
// Uncertainty is unmeasured in the human-driven first milestone.
struct Index {
    std::uint8_t activation=0,novelty=0,uncertainty=0,relevance=0;
    std::uint8_t persistence=0,priority=0;
    std::uint16_t frequency=0;
};
static_assert(sizeof(Index)==8);
constexpr std::uint8_t sat(unsigned v){return std::uint8_t(v>255?255:v);}
constexpr std::uint8_t activate(unsigned previous,unsigned similarity,unsigned novelty,
                                unsigned decay,unsigned influence,unsigned novelty_weight){
    // Q8 coefficients and 32-bit accumulation; inputs are bounded by caller.
    return sat((previous*decay+similarity*influence+novelty*novelty_weight+128)>>8);
}
constexpr Index user_index(bool novel){
    Index x{};x.activation=255;x.novelty=novel?255:0;x.relevance=255;
    x.priority=sat((4u*x.activation+x.novelty+6u*x.relevance+5)/11);
    x.frequency=1;return x;
}
static_assert(activate(255,255,255,256,256,256)==255);
static_assert(user_index(true).priority==255);
static_assert(user_index(false).priority<255);
}
