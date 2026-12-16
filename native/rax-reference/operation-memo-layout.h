#pragma once
#include <cstdint>
#include <cstddef>
namespace roots::rax2::operation_memo {
#if defined(__CUDACC__)
#define ROOTS_MEMO_HD __host__ __device__
#else
#define ROOTS_MEMO_HD
#endif
inline constexpr std::uint32_t valid_word=0x4d454d31u;
inline constexpr unsigned max_records=UINT32_MAX; // representable device index, not a cache policy
inline constexpr unsigned max_ways=4;
// A record is [nonzero fingerprint][exact input bits][ordered IDs][output bits].
// A hash is only a bounded lookup hint; every key word must match.
ROOTS_MEMO_HD inline std::uint32_t mix(std::uint32_t value,unsigned index){
    value^=(index+1u)*0x9e3779b9u;
    value^=value>>16;value*=0x7feb352du;value^=value>>15;value*=0x846ca68bu;
    return value^(value>>16);
}
ROOTS_MEMO_HD inline std::uint32_t key_word(const std::uint32_t* x,unsigned nx,
        const std::uint32_t* ids,unsigned i){return i<nx?x[i]:ids[i-nx];}
ROOTS_MEMO_HD inline bool equal_word(const std::uint32_t* record,const std::uint32_t* x,
        unsigned nx,const std::uint32_t* ids,unsigned i){return record[1+i]==key_word(x,nx,ids,i);}
// Four-way buckets, including a partial final bucket for arbitrary budgets.
struct Bucket{unsigned first,width;};
ROOTS_MEMO_HD inline Bucket bucket(std::uint32_t hash,unsigned count){
    if(!count)return {0,0};
    const unsigned sets=1+(count-1)/max_ways;
    const unsigned first=(hash%sets)*max_ways;
    return {first,count-first<max_ways?count-first:max_ways};
}
// A small independent fingerprint avoids full mapped-RAM comparisons
// on ordinary misses. It is NOT sufficient for a hit.
ROOTS_MEMO_HD inline std::uint32_t fingerprint(const std::uint32_t* x,unsigned nx,
        const std::uint32_t* ids,unsigned ni){
    std::uint32_t h=0;
    for(unsigned i=0;i<8&&i<nx;++i){
        const unsigned j=nx<8?i:i*(nx/8);
        h^=mix(x[j],j);
    }
    for(unsigned i=0;i<8&&i<ni;++i)h^=mix(ids[i],nx+i);
    return h?h:valid_word;
}
ROOTS_MEMO_HD inline unsigned victim(std::uint32_t hash,Bucket b){
    return b.first+mix(hash,0x85ebca6bu)%b.width;
}
// Optional device-local reuse scores, independent of persisted record
// geometry. On a full bucket, favor evicting the least reused record.
// Decay on contention so old popularity cannot pin a bucket forever.
ROOTS_MEMO_HD inline unsigned retained_victim(std::uint32_t hash,Bucket b,std::uint32_t* scores){
    unsigned choice=victim(hash,b);
    if(!scores)return choice;
    for(unsigned i=b.first;i<b.first+b.width;++i)
        if(scores[i]<scores[choice])choice=i;
    for(unsigned i=b.first;i<b.first+b.width;++i)if(scores[i])--scores[i];
    return choice;
}
ROOTS_MEMO_HD inline void reward(std::uint32_t* scores,unsigned i){
    if(scores&&scores[i]<15)++scores[i];
}
inline std::size_t record_words(std::size_t input_words,std::size_t id_words,std::size_t output_words){
    // Canonical plans are much smaller. Bound the calculation even
    // for an untrusted standalone caller; zero means invalid.
    // Kernel lengths are unsigned and every key/output index must
    // remain representable. Also check host byte extent.
    if(!input_words||!id_words||!output_words||input_words>=UINT32_MAX||
        id_words>UINT32_MAX-input_words-1||
        output_words>UINT32_MAX-input_words-id_words-1)return 0;
    const auto words=1+input_words+id_words+output_words;
    return words<=SIZE_MAX/4?words:0;
}
inline unsigned slots_for(std::uint64_t budget,std::size_t layers,std::size_t words){
    // A projection count is not a cache policy. Divide first to
    // avoid overflow and let the owner's byte budget bound capacity.
    if(!layers||!words||words>UINT64_MAX/4)return 0;
    const auto n=budget/(std::uint64_t(words)*4)/layers;
    return unsigned(n>max_records?max_records:n);
}
// Keep a replayable prefix instead of allowing an arbitrarily long
// completion to evict every record before the next request. Half the
// table leaves space for collisions and more than one useful prefix.
inline unsigned replay_window(unsigned records){
    if(!records)return 0;
    const auto half=records/2;
    return half? (half<128?half:128):1;
}
// Bound lookup/store traffic by attempted tokens, not elapsed tokens.
// A quiet stretch is not proof of no future reuse. Sample again after
// a cooldown and at the prefill/decode boundary, retaining live records.
class RequestProbe {
    unsigned quiet_=0,used_=0,cooldown_=0;
    bool full_=false;
public:
    static constexpr unsigned no_hit_tokens=4,probe_interval=32;
    void reset(bool full=false)noexcept{quiet_=used_=cooldown_=0;full_=full;}
    bool enabled(unsigned window)const noexcept{
        return used_<window&&(full_||!cooldown_);
    }
    void observe(bool hit)noexcept{
        if(used_!=UINT32_MAX)++used_;
        if(hit)quiet_=0;
        else if(!full_&&++quiet_>=no_hit_tokens){
            quiet_=0;cooldown_=probe_interval;
        }
    }
    void skipped()noexcept{if(cooldown_)--cooldown_;}
    // Reopen the probe at the answer-producing token, without
    // resetting the total request budget or evicting any records.
    void answer_boundary()noexcept{quiet_=cooldown_=0;}
};
#undef ROOTS_MEMO_HD
} // namespace roots::rax2::operation_memo
