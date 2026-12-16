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
// Scan-resistant admission: every operation is looked up. Prefer
// early executed positions (the proven replayable working set) and
// reward actually repeated keys. Later one-off keys can use empty
// slots, but cannot evict a better candidate merely by arriving later.
inline constexpr std::uint32_t repeat_bit=0x80000000u;
inline constexpr std::uint32_t observed_bit=0x40000000u;
inline constexpr std::uint32_t priority_mask=0x3fffffffu;
ROOTS_MEMO_HD inline std::uint32_t prefix_priority(std::uint64_t position){
    return priority_mask-std::uint32_t(position<priority_mask-1?position:priority_mask-1);
}
// Keep proven reuse protected through the next request, but do not
// allow a table to become permanently locked by historical hits.
inline std::uint32_t retire_priority(std::uint32_t score)noexcept{
    return (score&priority_mask)|((score&observed_bit)?repeat_bit:0u);
}
ROOTS_MEMO_HD inline unsigned admission_slot(std::uint32_t hash,Bucket b,
        const std::uint32_t* scores,std::uint32_t priority,unsigned count){
    unsigned choice=victim(hash,b);
    for(unsigned j=0;j<b.width;++j){
        const auto at=b.first+j;if(scores[at]<scores[choice])choice=at;
    }
    return priority>scores[choice]?choice:count;
}
ROOTS_MEMO_HD inline void priority_reward(std::uint32_t* scores,unsigned index,std::uint32_t priority){
    if(!scores)return;
    const auto old=scores[index]&priority_mask;
    scores[index]=repeat_bit|observed_bit|(old>priority?old:priority);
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
// Budget planning is independent of lookup admission. The table always
// participates in every routed operation, including long responses.
// Prefer enough entries for an entire context and a second context of
// collision/previous-request slack if physical memory permits. Capacity
// classes grow by powers of two to avoid tiny free-memory variations
// selecting a different persistent archive on every launch.
struct CapacityPlan {
    unsigned slots=0,target_slots=0;
    bool pressure_limited=false;
};
inline CapacityPlan context_capacity(std::uint64_t requested,std::uint64_t available,
        std::size_t projections,std::size_t words,unsigned context,bool fixed=false)noexcept{
    const auto minimum=slots_for(requested,projections,words);
    const auto maximum=slots_for(available,projections,words);
    if(!minimum)return {};
    if(fixed)return {minimum,minimum,false};
    const auto target=std::uint64_t(context)*2;
    const auto desired=unsigned(target>max_records?max_records:target);
    CapacityPlan result{minimum,minimum>desired?minimum:desired,false};
    if(maximum<minimum){result.pressure_limited=true;return result;}
    while(result.slots<result.target_slots){
        const auto next=std::uint64_t(result.slots)*2;
        const auto step=unsigned(next>result.target_slots?result.target_slots:next);
        if(step>maximum)break;
        result.slots=step;
    }
    result.pressure_limited=result.slots<result.target_slots;
    return result;
}
// Rehash a checksum-verified operation when an otherwise identical
// model/ABI changes capacity. Never overwrite a record already in the
// destination table; the old archive is retained for other capacities.
inline bool import_record(std::uint32_t* table,unsigned count,std::size_t stride,
        const std::uint32_t* record,unsigned nx,unsigned ni,unsigned& inserted)noexcept{
    if(!table||!record||!count||!nx||!ni||stride<=std::size_t(nx)+ni||!record[0])return false;
    const auto* x=record+1;const auto* ids=x+nx;
    if(record[0]!=fingerprint(x,nx,ids,ni))return false;
    std::uint32_t hash=0;
    for(unsigned j=0;j<nx+ni;++j)hash^=mix(key_word(x,nx,ids,j),j);
    const auto b=bucket(hash,count);
    unsigned free=count;
    for(unsigned j=0;j<b.width;++j){
        const auto at=b.first+j;auto* dst=table+std::size_t(at)*stride;
        if(!dst[0]){if(free==count)free=at;continue;}
        if(dst[0]!=record[0])continue;
        bool equal=true;
        for(unsigned k=0;k<nx+ni;++k)if(!equal_word(dst,x,nx,ids,k)){equal=false;break;}
        if(equal)return false;
    }
    if(free==count)return false;
    auto* dst=table+std::size_t(free)*stride;
    for(std::size_t j=0;j<stride;++j)dst[j]=record[j];
    inserted=free;return true;
}
inline bool use_exact_memo(bool allocated,bool request_active,bool qualification_enabled)noexcept{
    return allocated&&(request_active||qualification_enabled);
}
#undef ROOTS_MEMO_HD
} // namespace roots::rax2::operation_memo
