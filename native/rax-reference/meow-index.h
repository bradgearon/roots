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
// Sparse rank-indexed prediction signature. This is an observation of
// logits conditioned on a causal KV region, NOT a fingerprint of K/V.
struct Signature {
    std::array<std::uint32_t,4> ids{};
    std::uint8_t count=0,ambiguity=0;
};
inline Signature signature(const float* logits,unsigned count,unsigned best){
    Signature s{};
    if(!logits||best>=count||!std::isfinite(logits[best]))return s;
    std::array<float,4> values{};
    for(unsigned i=0;i<count;++i){
        const float v=logits[i];
        if(!std::isfinite(v))continue;
        unsigned at=0;
        while(at<s.count&&(values[at]>v||(values[at]==v&&s.ids[at]<i)))++at;
        if(at>=4)continue;
        const unsigned end=std::min(3u,unsigned(s.count));
        for(unsigned j=end;j>at;--j){values[j]=values[j-1];s.ids[j]=s.ids[j-1];}
        values[at]=v;s.ids[at]=i;
        if(s.count<4)++s.count;
    }
    if(s.count>1){
        const float gap=logits[best]-(s.ids[0]==best?values[1]:values[0]);
        s.ambiguity=gap<=0.125f?255:gap<=0.5f?224:gap<=1.0f?176:gap<=2.0f?96:gap<=4.0f?32:0;
    }
    return s;
}
inline std::uint8_t affinity(const Signature& a,const Signature& b){
    constexpr unsigned rank[4]={128,64,40,23};
    unsigned score=0,matches=0;
    for(unsigned i=0;i<a.count;++i)for(unsigned j=0;j<b.count;++j)
        if(a.ids[i]==b.ids[j]){score+=std::min(rank[i],rank[j]);++matches;break;}
    return matches>=2?sat(score):0;
}
enum class Trigger : std::uint8_t { none, repetition, ambiguity, checkpoint, association };
inline const char* trigger_name(Trigger t){
    switch(t){
        case Trigger::repetition:return "repetition";
        case Trigger::ambiguity:return "ambiguity";
        case Trigger::checkpoint:return "checkpoint";
        case Trigger::association:return "association";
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
    std::uint8_t last_uncertainty_=0,last_relevance_=0;
    struct Sketch{Signature value{};unsigned region=0;};
    std::array<Sketch,32> sketches_{};
    unsigned cursor_=0,related_=UINT32_MAX,associations_=0;
public:
    explicit Controller(unsigned capacity):regions_(std::max(1u,(capacity+region_width-1)/region_width)){}
    unsigned observed()const{return observed_;}
    unsigned region()const{return last_region_;}
    unsigned thoughts()const{return thoughts_;}
    unsigned associations()const{return associations_;}
    unsigned related_region()const{return related_;}
    const Index& state()const{return regions_[last_region_];}
    void user(unsigned visible){
        patterns_.fill(Pattern{});recent_count_=0;last_uncertainty_=0;
        sketches_.fill(Sketch{});cursor_=0;last_relevance_=0;related_=UINT32_MAX;
        next_eligible_=visible+24;last_thought_=visible;
    }
    void observe(unsigned position,std::uint32_t token,std::uint8_t ambiguity,bool sampled,const Signature* sig=nullptr){
        const auto region=position/region_width;
        if(region>=regions_.size())return;
        last_region_=region;++observed_;
        if(sampled){
            last_uncertainty_=ambiguity;last_relevance_=0;related_=UINT32_MAX;
            if(sig&&sig->count>=2){
                for(const auto& prev:sketches_){
                    if(!prev.value.count||region<=prev.region+1)continue;
                    const auto score=affinity(*sig,prev.value);
                    if(score>last_relevance_){last_relevance_=score;related_=prev.region;}
                }
                if(related_!=UINT32_MAX&&last_relevance_>=160){
                    ++associations_;
                    auto& prior=regions_[related_];
                    prior.relevance=std::max(prior.relevance,last_relevance_);
                    prior.activation=activate(prior.activation,last_relevance_,0,192,64,0);
                }
                sketches_[cursor_++%sketches_.size()]={*sig,region};
            }
        }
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
        // Relevance is sampled prediction affinity, not semantic truth.
        s.relevance=last_relevance_;
    }
    Trigger trigger(unsigned visible,bool boundary)const{
        if(!observed_||visible<next_eligible_||thoughts_>=3)return Trigger::none;
        const auto& s=state();
        if(boundary&&s.persistence>=128)return Trigger::repetition;
        if(boundary&&s.relevance>=160&&s.uncertainty>=176)return Trigger::association;
        if(boundary&&s.uncertainty>=224&&s.priority>=96)return Trigger::ambiguity;
        if(visible-last_thought_>=96&&boundary)return Trigger::checkpoint;
        return Trigger::none;
    }
    void fired(unsigned visible){++thoughts_;last_thought_=visible;next_eligible_=visible+48;}
};
}
