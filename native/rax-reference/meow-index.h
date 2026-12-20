#pragma once
#include <cstdint>
#include <array>
#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>
namespace roots::rax2::meow {
// Hot integer metadata. No model weights or K/V values are modified.
// Hot state is integer-only; logit margins are transient inputs.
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

// Request-local logical causal position groups, not physical CUDA pointers.
constexpr unsigned region_width=16;
constexpr unsigned thought_budget(unsigned reserve){return std::min(128u,reserve/5);}
constexpr unsigned console_reserve(unsigned cap,bool think){
    const unsigned user=std::min(512u,cap/4);
    return user+(think?user/4:0);
}
static_assert(console_reserve(8192,true)==640&&thought_budget(640)==128);
inline std::uint8_t uncertainty(const float* logits,unsigned count,unsigned best){
    if(!logits||best>=count||!std::isfinite(logits[best]))return 0;
    float runner=-std::numeric_limits<float>::infinity();
    for(unsigned i=0;i<count;++i)
        if(i!=best&&std::isfinite(logits[i])&&logits[i]>runner)runner=logits[i];
    const float gap=logits[best]-runner;
    return gap<=0.125f?255:gap<=0.5f?224:gap<=1.0f?176:gap<=2.0f?96:gap<=4.0f?32:0;
}
enum class Trigger : std::uint8_t { none, repetition, ambiguity, checkpoint };
inline const char* trigger_name(Trigger t){
    switch(t){
        case Trigger::repetition:return "repetition";
        case Trigger::ambiguity:return "ambiguity";
        case Trigger::checkpoint:return "checkpoint";
        default:return "none";
    }
}
class Controller {
    struct Pattern{
        std::array<std::uint32_t,3> ids{};
        std::uint16_t count=0;
    };
    std::array<Pattern,256> patterns_{};
    std::vector<Index> regions_;
    std::array<std::uint32_t,3> recent_{};
    unsigned recent_count_=0,last_region_=0,next_eligible_=24,last_thought_=0;
    unsigned observed_=0,thoughts_=0;
    std::uint8_t last_uncertainty_=0;
public:
    explicit Controller(unsigned capacity):regions_(std::max(1u,(capacity+region_width-1)/region_width)){}
    unsigned observed()const{return observed_;}
    unsigned region()const{return last_region_;}
    unsigned thoughts()const{return thoughts_;}
    const Index& state()const{return regions_[last_region_];}
    void user(unsigned visible){
        patterns_.fill(Pattern{});recent_count_=0;last_uncertainty_=0;
        next_eligible_=visible+24;last_thought_=visible;
    }
    void observe(unsigned position,std::uint32_t token,std::uint8_t ambiguity,bool sampled){
        const auto region=position/region_width;
        if(region>=regions_.size())return;
        last_region_=region;++observed_;
        if(sampled)last_uncertainty_=ambiguity;
        recent_[0]=recent_[1];recent_[1]=recent_[2];recent_[2]=token;
        if(recent_count_<3)++recent_count_;
        unsigned occurrences=1;
        if(recent_count_==3){
            const auto key=(recent_[0]*0x9e3779b1u)^(recent_[1]*0x85ebca6bu)^recent_[2];
            auto& p=patterns_[(key^(key>>16))&255u];
            if(p.count&&p.ids==recent_){
                if(p.count<65535)++p.count;
            }else{p.ids=recent_;p.count=1;}
            occurrences=p.count;
        }
        auto& s=regions_[region];
        s.novelty=occurrences==1?255:0;
        s.uncertainty=last_uncertainty_;
        s.persistence=sat((occurrences-1u)*64u);
        s.activation=activate(s.activation,s.uncertainty,s.novelty,192,64,32);
        s.frequency=std::uint16_t(std::min(65535u,unsigned(s.frequency)+1u));
        s.priority=sat((2u*s.activation+4u*s.uncertainty+4u*s.persistence+5u)/10u);
        // Relevance is unset until there is a real associative index.
    }
    Trigger trigger(unsigned visible,bool boundary)const{
        if(!observed_||visible<next_eligible_||thoughts_>=3)return Trigger::none;
        const auto& s=state();
        if(boundary&&s.persistence>=128)return Trigger::repetition;
        if(boundary&&s.uncertainty>=224&&s.priority>=96)return Trigger::ambiguity;
        if(visible-last_thought_>=96&&boundary)return Trigger::checkpoint;
        return Trigger::none;
    }
    void fired(unsigned visible){++thoughts_;last_thought_=visible;next_eligible_=visible+48;}
};
}
